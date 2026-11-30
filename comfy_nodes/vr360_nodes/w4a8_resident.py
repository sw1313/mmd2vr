"""Run the built-in LTX W4A8 sampler with full DiT residency."""
from contextlib import ExitStack
import gc
import json
from unittest.mock import patch

import torch
import comfy.model_management as manager
import comfy.sampler_helpers as samplers
from comfy.ldm.lightricks import av_model, model as ltx_model
from comfy.ldm.modules.attention import optimized_attention
import latent_preview
from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced


def chunk_tokens(forward):
    """Split the position-wise FFN so its intermediate projections fit on the GPU."""
    def run(x):
        if x.shape[1] <= 2048:
            return forward(x)
        output = torch.empty_like(x)
        offset = 0
        for sample in x.chunk(4, dim=1):
            size = sample.shape[1]
            output[:, offset:offset + size].copy_(forward(sample))
            offset += size
        return output
    return run


def prepare_indexed_video_timesteps(net):
    """Reuse AdaLN projections at tokens with identical diffusion timesteps."""
    original = net._prepare_timestep
    compressed_timestep = av_model.CompressedTimestep

    def prepare(timestep, batch_size, hidden_dtype, **kwargs):
        shape = kwargs.get("orig_shape")
        per_frame = not kwargs.get("has_spatial_mask") and shape is not None and len(shape) == 5
        if (batch_size != 1 or timestep.numel() <= 2048
                or (per_frame and timestep.numel() % (shape[3] * shape[4]) == 0)):
            return original(timestep, batch_size, hidden_dtype, **kwargs)

        token_indices = {}

        class IndexedTimestep(compressed_timestep):
            def __init__(self, tensor, patches_per_frame, per_frame=False):
                self.indices = token_indices.pop(tensor.data_ptr(), None)
                if self.indices is None:
                    super().__init__(tensor, patches_per_frame, per_frame)
                else:
                    super().__init__(tensor, None)

            def expand(self):
                if self.indices is None:
                    return super().expand()
                return self.data.index_select(1, self.indices)

            def expand_for_computation(self, scale_shift_table, batch_size, indices=slice(None)):
                values = super().expand_for_computation(scale_shift_table, batch_size, indices)
                if self.indices is None:
                    return values
                return tuple(value.index_select(1, self.indices) for value in values)

        def project_unique(forward, include_embedding):
            def project(times, *args, **kwargs):
                if times.numel() <= 2048:
                    return forward(times, *args, **kwargs)
                unique, inverse = torch.unique(times, return_inverse=True)
                if unique.numel() * 2 >= times.numel():
                    return forward(times, *args, **kwargs)
                outputs = forward(unique, *args, **kwargs)
                values = outputs if include_embedding else outputs[:1]
                for value in values:
                    token_indices[value.data_ptr()] = inverse
                return outputs

            return project

        # Only video projections are wrapped. Audio and the prompt retain their original inputs.
        with ExitStack() as stack:
            stack.enter_context(patch.object(av_model, "CompressedTimestep", IndexedTimestep))
            for module in (net.adaln_single, net.av_ca_video_scale_shift_adaln_single,
                           net.av_ca_a2v_gate_adaln_single):
                project = project_unique(module.forward, module is net.adaln_single)
                stack.enter_context(patch.object(module, "forward", project))
            return original(timestep, batch_size, hidden_dtype, **kwargs)

    return prepare


def snapshot(label, device):
    amount = 2**20
    avail,total = torch.cuda.mem_get_info(device)
    info = {
        "phase": label,
        "device_used_MiB": round((total - avail)/amount, 1),
        "torch_allocated_MiB": round(torch.cuda.memory_allocated(device)/amount, 1),
        "torch_reserved_MiB": round(torch.cuda.memory_reserved(device)/amount, 1),
        "comfy_models_MiB": {m.model.model.__class__.__name__: round(m.model.loaded_size()/amount, 1)
                             for m in manager.current_loaded_models if m.model is not None},
    }
    print("\nMMD_DIT_PHASE "+json.dumps(info), flush=True)


class MMDW4A8ResidentSampler(SamplerCustomAdvanced):
    @classmethod
    def define_schema(cls):
        schema = SamplerCustomAdvanced.define_schema()
        schema.node_id = cls.__name__
        return schema

    @classmethod
    def execute(cls, noise, guider, sampler, sigmas, latent_image):
        prepare = latent_preview.prepare_callback
        prepare_models = samplers.prepare_sampling
        patcher = guider.model_patcher
        device = patcher.load_device
        million = 2**20
        peak_memory = []

        def traced(active, steps, output):
            callback = prepare(active, steps, output)

            def capture(step, x0, noise_image, total):
                callback(step, x0, noise_image, total)
                available, capacity = torch.cuda.mem_get_info(device)
                peak_memory.append({
                    "step": int(step)+1,
                    "loaded_MiB": round(active.loaded_size()/million, 1),
                    "model_MiB": round(active.model_size()/million, 1),
                    "cuda_device_used_MiB": round((capacity-available)/million, 1),
                    "torch_peak_allocated_MiB": round(torch.cuda.max_memory_allocated(device)/million, 1),
                })
            return capture

        snapshot("before_release",device)
        for unit in list(manager.current_loaded_models):
            if unit.model is not None and unit.model.model is not patcher.model:
                if unit.model_unload():
                    manager.current_loaded_models.remove(unit)
        gc.collect()
        torch.cuda.empty_cache()
        snapshot("after_release",device)

        def load_for_sampling(model, *args, **kwargs):
            if model.model is patcher.model:
                kwargs["force_full_load"] = True
            result = prepare_models(model, *args, **kwargs)
            snapshot("actual_sampling_model_loaded",device)
            torch.cuda.reset_peak_memory_stats(device)
            return result

        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(samplers,"prepare_sampling",load_for_sampling))
                stack.enter_context(patch.object(ltx_model,"GuideAttentionMask",CompactGuideAttentionMask))
                stack.enter_context(patch.object(ltx_model,"_attention_with_guide_mask",compact_attention))
                net = patcher.get_model_object("diffusion_model")
                stack.enter_context(patch.object(net, "_prepare_timestep", prepare_indexed_video_timesteps(net)))
                for block in net.transformer_blocks:
                    stack.enter_context(patch.object(block.ff, "forward", chunk_tokens(block.ff.forward)))
                stack.enter_context(patch.object(latent_preview,"prepare_callback",traced))
                return SamplerCustomAdvanced.execute(noise,guider,sampler,sigmas,latent_image)
        finally:
            print("\nMMD_DIT_VRAM "+json.dumps(peak_memory), flush=True)
            for unit in list(manager.current_loaded_models):
                if unit.model is not None and unit.model.model is patcher.model and unit.model_unload():
                    manager.current_loaded_models.remove(unit)
            torch.cuda.empty_cache()
            snapshot("before_vae_decode",device)


class CompactGuideAttentionMask:
    """Materialize the same guide mask in row blocks during attention."""
    def __init__(self, total_tokens, guide_start, tracked_count, tracked_weights):
        dtype = tracked_weights.dtype
        minimum = torch.finfo(dtype)
        positive = tracked_weights > 0
        logs = torch.full_like(tracked_weights, minimum.min)
        logs[positive] = torch.log(tracked_weights[positive].clamp(min=minimum.tiny))
        self.guide_start = guide_start
        self.tracked_count = tracked_count
        self.total_tokens = total_tokens
        self.logs = logs.reshape(-1)
        self.noisy_mask = self.logs.new_zeros((1, 1, 1, total_tokens))
        self.noisy_mask[..., guide_start:guide_start+tracked_count] = self.logs.view(1,1,1,-1)

    def tracked_rows(self, start, stop):
        mask = self.logs.new_zeros((1,1,stop-start,self.total_tokens))
        mask[..., :self.guide_start] = self.logs[start:stop].view(1,1,-1,1)
        return mask


def compact_attention(q, k, v, heads, guide_mask, attn_precision, transformer_options, preferred_attention=None):
    first = guide_mask.guide_start
    end = first + guide_mask.tracked_count
    result = torch.empty_like(q)
    carry = ltx_model.AttentionTensorContainer
    shared = {"attn_precision":attn_precision, "transformer_options":transformer_options}
    if first:
        result[:, :first, :] = optimized_attention(
            carry(q[:, :first, :]),carry(k),carry(v),heads,mask=guide_mask.noisy_mask,
            preferred_attention=preferred_attention,low_precision_attention=False,**shared,
        )
    for offset in range(0,guide_mask.tracked_count,1024):
        stop=min(offset+1024,guide_mask.tracked_count)
        dest=slice(first+offset,first+stop)
        result[:,dest,:]=optimized_attention(
            carry(q[:,dest,:]),carry(k),carry(v),heads,mask=guide_mask.tracked_rows(offset,stop),
            low_precision_attention=False,**shared,
        )
    if end<q.shape[1]:
        result[:,end:,:]=optimized_attention(
            carry(q[:,end:,:]),carry(k),carry(v),heads,preferred_attention=preferred_attention,**shared,
        )
    return result
