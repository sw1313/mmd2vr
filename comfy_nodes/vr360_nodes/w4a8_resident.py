"""Run the built-in LTX W4A8 sampler with full DiT residency."""
from contextlib import ExitStack
import gc
import json
import os
import subprocess
from pathlib import Path
import time
from unittest.mock import patch

import torch
import comfy.model_management as manager
import comfy.sampler_helpers as samplers
from comfy.ldm.lightricks import av_model, model as ltx_model
from comfy.ldm.modules.attention import optimized_attention
import latent_preview
import folder_paths
from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced


def desktop_budget(device, free, loaded):
    """CUDA can report process-local free memory on WDDM. Also check the physical card."""
    mib = 2**20
    budget = free - 6400 * mib
    try:
        card = torch.cuda.get_device_properties(device).uuid
        available = subprocess.check_output(
            ["nvidia-smi", "-i", f"GPU-{card}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=3, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        physical = int(available.strip()) * mib
        print("WDDM GPU free MiB", physical // mib, flush=True)
        budget = min(budget, physical - 5120 * mib)
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        pass
    return loaded + budget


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


def snapshot(label, device, **timing):
    amount = 2**20
    avail,total = torch.cuda.mem_get_info(device)
    info = {
        "phase": label,
        "device_used_MiB": round((total - avail)/amount, 1),
        "torch_allocated_MiB": round(torch.cuda.memory_allocated(device)/amount, 1),
        "torch_reserved_MiB": round(torch.cuda.memory_reserved(device)/amount, 1),
        "comfy_models_MiB": {m.model.model.__class__.__name__: round(m.model.loaded_size()/amount, 1)
                             for m in manager.current_loaded_models if m.model is not None},
        **timing,
    }
    print("\nMMD_DIT_PHASE "+json.dumps(info), flush=True)


class MMDW4A8ResidentSampler(SamplerCustomAdvanced):
    release_after_sample = True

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
        drift = None
        early_calls = None
        completed = False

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
        gate = Path(folder_paths.get_input_directory()) / "mmd-encoder.pending"

        def wait_for_encoder():
            if not gate.exists():
                return
            tick = time.perf_counter()
            while gate.exists():
                if time.perf_counter() - tick > 3600:
                    raise RuntimeError("Timed out waiting for NVENC memory")
                time.sleep(0.05)
            snapshot("nvenc_handoff", device, blocked_s=round(time.perf_counter() - tick, 3))

        def load_for_sampling(model, *args, **kwargs):
            if model.model is not patcher.model:
                return prepare_models(model, *args, **kwargs)
            kwargs["force_full_load"] = True
            loaded_before = model.loaded_size()
            if gate.exists():
                # Large temporary buffers are only needed once denoising starts.
                # Leave space for weight patching while the previous segment drains.
                free, _ = torch.cuda.mem_get_info(device)
                if free < model.model_size() - loaded_before + 2048 * million:
                    wait_for_encoder()
            began = time.perf_counter()
            patch_cache_mib = int(os.environ.get("MMD_W4A8_PATCH_CACHE_MIB", "0"))
            load_barrier_group = int(os.environ.get("MMD_W4A8_LOAD_BARRIER_GROUP", "0"))
            with ExitStack() as load_scope:
                if patch_cache_mib > 0:
                    from .patch_reuse import reuse

                    load_scope.enter_context(reuse(model, patch_cache_mib))
                if load_barrier_group > 1:
                    from .load_barrier import batched_barriers

                    load_scope.enter_context(batched_barriers(device, load_barrier_group))
                if os.name == "nt":
                    # WDDM shares the card with the desktop. Include the temporary
                    # LoRA patch buffers and attention workspace in the load budget.
                    free, _ = torch.cuda.mem_get_info(device)
                    budget = desktop_budget(device, free, loaded_before)
                    if budget < model.model_size():
                        original_load = manager.LoadedModel.model_load

                        def load_to_budget(unit, lowvram_model_memory=0, force_patch_weights=False):
                            if unit.model.model is patcher.model:
                                lowvram_model_memory = max(1, budget - unit.model.loaded_size())
                            return original_load(unit, lowvram_model_memory, force_patch_weights)

                        print("WDDM sampling budget MiB", max(0, budget // million), flush=True)
                        load_scope.enter_context(patch.object(manager.LoadedModel, "model_load", load_to_budget))
                result = prepare_models(model, *args, **kwargs)
            snapshot("actual_sampling_model_loaded", device,
                     preparation_s=round(time.perf_counter() - began, 3),
                     weights_already_loaded_MiB=round(loaded_before / million, 1))
            wait_for_encoder()
            torch.cuda.reset_peak_memory_stats(device)
            return result

        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(samplers,"prepare_sampling",load_for_sampling))
                stack.enter_context(patch.object(ltx_model,"GuideAttentionMask",CompactGuideAttentionMask))
                split = os.environ.get("MMD_W4A8_GUIDE_SDPA_SPLIT") == "1"
                guide_attention = split_guide_attention if split else compact_attention
                stack.enter_context(patch.object(ltx_model,"_attention_with_guide_mask",guide_attention))
                net = patcher.get_model_object("diffusion_model")
                stack.enter_context(patch.object(net, "_prepare_timestep", prepare_indexed_video_timesteps(net)))
                if os.environ.get("MMD_W4A8_PRUNE_ZERO_DEPTH") == "1":
                    from .guide_prune import prune_depth_guide

                    stack.enter_context(patch.object(net, "_process_input", prune_depth_guide(net)))
                samples = latent_image["samples"]
                if os.environ.get("MMD_W4A8_DENOISE_DRIFT") == "1" and samples.is_nested:
                    from .denoise_drift import monitor

                    probe, drift = monitor(guider, samples.unbind()[0].shape)
                    stack.enter_context(patch.object(guider, "predict_noise", probe))
                early_count = int(os.environ.get("MMD_W4A8_REPLAY_EARLY", "0"))
                if early_count:
                    from .early_replay import replay_early

                    replay, early_calls = replay_early(guider, sampler, sigmas, early_count)
                    stack.enter_context(patch.object(guider, "predict_noise", replay))
                for block in net.transformer_blocks:
                    stack.enter_context(patch.object(block.ff, "forward", chunk_tokens(block.ff.forward)))
                stack.enter_context(patch.object(latent_preview,"prepare_callback",traced))
                from .portable_noise import consistent_noise
                stack.enter_context(consistent_noise())
                result = SamplerCustomAdvanced.execute(noise,guider,sampler,sigmas,latent_image)
                completed = True
                return result
        finally:
            print("\nMMD_DIT_VRAM "+json.dumps(peak_memory), flush=True)
            if drift is not None:
                print("MMD_DENOISE_DRIFT " + json.dumps(drift), flush=True)
            if early_calls is not None:
                print("MMD_EARLY_REPLAY " + json.dumps(early_calls), flush=True)
            began = time.perf_counter()
            retained = completed and not cls.release_after_sample
            if not retained:
                for unit in list(manager.current_loaded_models):
                    if unit.model is None or unit.model.model is not patcher.model:
                        continue
                    release = None
                    if completed and gate.with_name("mmd-keep-weights").exists():
                        # Reserve decode + next guide workspace, accounting for other processes.
                        free, _ = torch.cuda.mem_get_info(device)
                        available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
                        release = max(0, 9728 * million - available)
                    if release != 0 and unit.model_unload(release):
                        manager.current_loaded_models.remove(unit)
                torch.cuda.empty_cache()
            snapshot("between_grouped_windows" if retained else "before_vae_decode", device,
                     release_s=round(time.perf_counter() - began, 3))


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
    return guide_attention(q, k, v, heads, guide_mask, attn_precision, transformer_options, preferred_attention, False)


def split_guide_attention(q, k, v, heads, guide_mask, attn_precision, transformer_options, preferred_attention=None):
    return guide_attention(q, k, v, heads, guide_mask, attn_precision, transformer_options, preferred_attention, True)


def guide_attention(q, k, v, heads, guide_mask, attn_precision, transformer_options, preferred_attention, split):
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
    if not split or not split_tracked_rows(result, q, k, v, heads, guide_mask, attn_precision, transformer_options):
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


def split_tracked_rows(result, q, k, v, heads, mask, attn_precision, transformer_options):
    """Apply the same row bias to a partition's softmax normalizer."""
    sdpa = getattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention", None)
    first = mask.guide_start
    if (sdpa is None or not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16)
            or attn_precision not in (None, q.dtype) or not first or not mask.tracked_count
            or transformer_options.get("optimized_attention_override")):
        return False
    q, k, v = (tensor.unflatten(2, (heads, -1)).transpose(1, 2) for tensor in (q, k, v))
    left = k[:, :, :first], v[:, :, :first]
    right = k[:, :, first:], v[:, :, first:]
    block = q[:, :, first:first + min(mask.tracked_count, 1536)]
    cuda = torch.backends.cuda
    if not all(cuda.can_use_cudnn_attention(cuda.SDPAParams(block, a, b, None, 0., False, False))
               for a, b in (left, right)):
        return False
    for start in range(0, mask.tracked_count, 1536):
        stop = min(start + 1536, mask.tracked_count)
        dest = slice(first + start, first + stop)
        query = q[:, :, dest]
        a, lse_a, *_ = sdpa(query, *left, None, True)
        b, lse_b, *_ = sdpa(query, *right, None, True)
        bias = mask.logs[start:stop].float().view(1, 1, -1)
        rows = stop - start
        lse_a = lse_a.reshape(q.shape[0], heads, -1)[..., :rows]
        lse_b = lse_b.reshape(q.shape[0], heads, -1)[..., :rows]
        blend = torch.sigmoid(lse_a + bias - lse_b).unsqueeze(-1)
        merged = b.float().lerp_(a.float(), blend)
        result[:, dest].copy_(merged.transpose(1, 2).flatten(2))
    if not getattr(mask, "split_reported", False):
        print(f"MMD_GUIDE_SDPA_SPLIT query={mask.tracked_count} keys={mask.total_tokens}", flush=True)
        mask.split_reported = True
    return True
