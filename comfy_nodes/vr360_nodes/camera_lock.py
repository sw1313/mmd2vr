"""Anchor the observed part of an LTX video latent before sampling."""

from pathlib import Path
from time import perf_counter

import folder_paths
import numpy as np
import torch
from torch.nn import functional as F


def extend_camera(camera, known, feather):
    """Make a separate VAE input without changing the original IC-LoRA guide."""
    from scipy.ndimage import distance_transform_edt

    h, w = known.shape
    distance, nearest = distance_transform_edt(~known, return_indices=True)
    indices = torch.from_numpy(np.ravel_multi_index(tuple(nearest), (h, w)).reshape(-1))
    blend = torch.from_numpy(np.clip((distance - 3) / feather, 0, 1).astype("f"))[
        None, :, :, None
    ]
    # Avoid materializing a second full-window copy of all unobserved pixels.
    padded = torch.empty((len(camera), h, w, 3), dtype=torch.float32, device="cpu")
    for start in range(0, len(camera), 12):
        group = padded[start : start + 12]
        src = camera[start : start + 12, :, :, :3].cpu().float()
        torch.index_select(src.flatten(1, 2), 1, indices, out=group.flatten(1, 2))
        low = F.avg_pool2d(group.movedim(-1, 1), 32, 32)
        low = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)
        group.lerp_(low.movedim(1, -1), blend)
    return padded


class VR360CameraLock:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "camera": ("IMAGE",),
                "vae": ("VAE",),
                "name": ("STRING",),
                "strength": ("FLOAT", {"min": 0.0, "max": 1.0}),
                "threshold": ("FLOAT", {"min": 0.1, "max": 0.95}),
                "feather": ("INT", {"min": 4, "max": 128}),
                "tiled": ("BOOLEAN",),
                "tile": ("INT",),
            },
            "optional": {"background": ("STRING", {"default": ""}), "handoff": ("STRING", {"default": ""})},
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "apply"
    CATEGORY = "VR360"

    def apply(
        self,
        latent,
        camera,
        vae,
        name,
        strength,
        threshold,
        feather,
        tiled,
        tile,
        background="",
        handoff="",
    ):
        from comfy_extras.nodes_lt import get_noise_mask

        start = perf_counter()
        if Path(name).name != name or not name.endswith(".npy"):
            raise ValueError("无效的原片覆盖图文件名")
        known = np.load(
            Path(folder_paths.get_input_directory()) / name, allow_pickle=False
        )
        if known.shape != tuple(camera.shape[1:3]) or known.dtype != np.bool_:
            raise ValueError("原片覆盖图与参考画布不一致")
        z = latent["samples"]
        coverage = F.interpolate(
            torch.from_numpy(known)[None, None].float(), size=z.shape[-2:], mode="area"
        )
        confidence = ((coverage - threshold) / (0.99 - threshold)).clamp(0, 1)
        confidence = confidence.square() * (3 - 2 * confidence)
        weight = (confidence * strength).to(z).unsqueeze(2)
        padded = extend_camera(camera, known, feather)
        carry_tokens = 0
        if handoff:
            if background or Path(handoff).name != handoff or not handoff.endswith(".npy"):
                raise ValueError("无效的跨窗口参考")
            prev = np.load(Path(folder_paths.get_input_directory()) / handoff, allow_pickle=False)
            if (prev.ndim != 4 or prev.shape[1:] != padded.shape[1:] or prev.dtype != np.uint8
                    or not 9 <= len(prev) <= len(padded) or (len(prev) - 1) % 8):
                raise ValueError("跨窗口参考尺寸或帧数不匹配")
            overlap = torch.from_numpy(prev[..., ::-1].copy()).float().div_(255)
            outside = torch.from_numpy(~known)
            padded[:len(prev)][:, outside] = overlap[:, outside]
            carry_tokens = 1 + (len(prev) - 1) // 8
            del prev, overlap
        if background:
            if Path(background).name != background or not background.endswith(".npz"):
                raise ValueError("无效的空景文件名")
            bg_path = Path(folder_paths.get_input_directory()) / background
            tick = perf_counter()
            with np.load(bg_path, allow_pickle=False) as b:
                alpha = torch.from_numpy(b["alpha"])
                frames = b["img"]
            if (
                tuple(alpha.shape) != tuple(padded.shape[:3])
                or frames.shape != tuple(padded.shape)
                or alpha[:, torch.from_numpy(known)].any()
            ):
                raise ValueError("空景与原片覆盖区域不匹配")
            from scipy.ndimage import distance_transform_edt

            # Keep D4 colour inside. In the unobserved field use plate colour rather than extruding the nearest actor.
            dist = torch.from_numpy(distance_transform_edt(~known).astype("f"))
            ramp = ((dist - 2) / 14).clamp(0, 1)
            ramp = ramp.square() * (3 - 2 * ramp)
            for i in range(0, len(frames), 12):
                rgb = (
                    torch.from_numpy(frames[i : i + 12, :, :, ::-1].copy()).float()
                    / 255.0
                )
                padded[i : i + 12].lerp_(rgb, ramp[None, :, :, None])
            del frames, rgb
            elapsed = perf_counter() - tick
        encoded = (
            vae.encode_tiled(padded, tile_x=tile, tile_y=tile, overlap=64)
            if tiled
            else vae.encode(padded)
        ).to(z)
        # Node 13 appends the RGB guide after the target video. Leave that guide intact.
        n = encoded.shape[2]
        if z.shape[2] != 2 * n or encoded.shape != z[:, :, :n].shape:
            raise ValueError("原片编码与目标视频潜空间的尺寸不匹配")
        mask = get_noise_mask(latent).expand(z.shape[0], 1, *z.shape[2:]).clone()
        mask[:, :, :n] *= 1 - weight.to(mask)
        result = z.clone()
        result[:, :, :n] = torch.where(weight > 0, encoded, z[:, :, :n])
        if carry_tokens:
            band = weight.to(mask) == 0
            result[:, :, :carry_tokens] = torch.where(band, encoded[:, :, :carry_tokens], result[:, :, :carry_tokens])
            mask[:, :, :carry_tokens].masked_fill_(band, 0)
            print(f"VR360 背向跨窗参考 {handoff} · {carry_tokens} 个时间块", flush=True)
        if background:
            tick = perf_counter()
            area = F.avg_pool2d(alpha[:, None].float() / 255.0, 32, 32)[:, 0]
            groups = area[1:].reshape(n - 1, 8, *area.shape[1:])
            avg = torch.cat([area[:1], groups.mean(1)], 0)
            low = torch.cat([area[:1], groups.amin(1)], 0)
            # Limit temporal leakage of background into limbs passing during one video token.
            amt = ((avg - 0.28) / 0.64).clamp(0, 1)
            amt = amt.square() * (3 - 2 * amt)
            amt = torch.where(
                low >= 0.90, torch.ones_like(amt), amt * (0.22 + 0.76 * low)
            )
            amt = amt[None, None].to(mask) * (weight == 0).to(mask)
            result[:, :, :n] = torch.where(amt > 0, encoded, result[:, :, :n])
            mask[:, :, :n] *= 1 - amt
            print(
                "VR360 空景锁定",
                name,
                "strong",
                int((amt == 1).sum()),
                "partial",
                int(((amt > 0) & (amt < 1)).sum()),
                "sec",
                perf_counter() - tick + elapsed,
                flush=True,
            )
        print(
            f"VR360 D4 {name} strength={strength} fixed={int((weight == 1).sum())} "
            f"soft={int(((weight > 0) & (weight < 1)).sum())} {perf_counter() - start:.2f}s",
            flush=True,
        )
        return ({**latent, "samples": result, "noise_mask": mask},)
