"""Experimentally remove zero-weight depth-guide tokens from the LTX forward pass."""

import json
import math


def prune_depth_guide(model):
    original = model._process_input
    reported = False

    def run(x, keyframe_idxs, denoise_mask, **kwargs):
        nonlocal reported
        entries = kwargs.get("guide_attention_entries")
        if (not entries or len(entries) != 2 or keyframe_idxs is None or denoise_mask is None
                or denoise_mask.ndim != 5 or denoise_mask.shape[0] != 1):
            return original(x, keyframe_idxs, denoise_mask, **kwargs)

        source, depth = entries
        mask = depth.get("pixel_mask")
        latent = depth.get("latent_shape")
        count = depth["pre_filter_count"]
        if (mask is None or mask.ndim != 5 or not latent or count <= 0
                or count != math.prod(latent) or count != source["pre_filter_count"]
                or count * 2 != keyframe_idxs.shape[2] or count * 2 > denoise_mask[0, 0].numel()
                or mask.shape[0] != 1
                or tuple(latent[-2:]) != tuple(denoise_mask.shape[-2:])):
            return original(x, keyframe_idxs, denoise_mask, **kwargs)

        raw_weights = model._downsample_mask_to_latent(mask.to(device=denoise_mask.device), *latent).flatten()
        if raw_weights.numel() != count:
            return original(x, keyframe_idxs, denoise_mask, **kwargs)
        zero = raw_weights == 0
        if not zero.any():
            return original(x, keyframe_idxs, denoise_mask, **kwargs)

        dropped = denoise_mask.contiguous().clone()
        # LTX's unit patchification uses t, h, w order. The depth guide is appended last.
        dropped.flatten(2)[..., -count:].masked_fill_(zero, -1)
        result = original(x, keyframe_idxs, dropped, **kwargs)
        extra = result[2]
        depth_entry = extra["resolved_guide_entries"][-1]
        kept = extra["grid_mask"][-count:]
        video_tokens = result[0][0] if isinstance(result[0], list) else result[0]
        weights = model._downsample_mask_to_latent(
            mask.to(device=video_tokens.device, dtype=video_tokens.dtype), *latent,
        ).flatten()[kept]
        if weights.numel() != depth_entry["surviving_count"]:
            raise ValueError("The retained depth weights no longer align with the retained guide tokens")
        if weights.numel():
            depth_entry.update(pixel_mask=weights.reshape(1, 1, 1, 1, -1), latent_shape=(1, 1, weights.numel()))
        if not reported:
            print("MMD_DEPTH_TOKEN_PRUNE " + json.dumps({
                "depth_tokens": count, "removed": int(zero.sum()), "remaining": weights.numel(),
            }), flush=True)
            reported = True
        return result

    return run
