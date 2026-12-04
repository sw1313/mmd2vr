"""Generate camera-aligned disparity with a user-provided Depth Pro 2 Base installation."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction
from itertools import islice
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

MODEL = "depth_pro2_base"
CHECKPOINT = "depthpro2-b-xb7m9egktw.pt"
FOCAL = "depthpro2-fov-ew55zg4kq7.pt"


def available(models):
    root = models / "depth-pro-2"
    return all((root / name).is_file() for name in (
        "enabled", CHECKPOINT, FOCAL, "runtime/depth_pro_2/model.py",
    ))


def scene_frames(clip, rate, nframes):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-i", str(clip), "-map", "0:v:0", "-vf",
         "select='gt(scene,0.32)',showinfo", "-an", "-f", "null", "-"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    cuts = {
        round(float(value) * rate)
        for value in re.findall(r"pts_time:\s*([0-9.]+)", result.stderr)
    }
    return [0, *sorted(i for i in cuts if 0 < i < nframes), nframes]


def prefetch_frames(frames, pool):
    pending = pool.submit(tuple, islice(frames, 12))
    while batch := pending.result():
        pending = pool.submit(tuple, islice(frames, 12))
        yield from batch


def run(clip, rgb_dir, work, rate, models):
    import cv2
    import numpy as np
    import torch

    from iw3_external_depth import numbered_pngs

    sys.path.insert(0, str(models / "depth-pro-2/runtime"))
    from depth_pro_2.model import PRESETS, create_model_and_transforms

    if not torch.cuda.is_available() or not available(models):
        raise RuntimeError("Depth Pro 2 Base 需要 CUDA 和已安装的权重")
    if rgb_dir is None:
        from iw3_rgb_stream import stream_rgb, video_info

        media = video_info(clip, count=True)
        w, h = media["width"], media["height"]
        paths = tuple(Path(f"{index:08d}.png") for index in range(int(media["nb_read_packets"])))
    else:
        paths = numbered_pngs(rgb_dir)
        sample = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
        if sample is None:
            raise ValueError("无法读取归一化后的原片帧")
        h, w = sample.shape[:2]
    scale = min(960 / max(h, w), 540 / min(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    if min(size) < 32:
        raise ValueError("原片宽高比超出 Depth Pro 2 Base 支持范围")
    shape = size[1], size[0]
    cut_points = scene_frames(clip, rate, len(paths))
    depth_dir = work / "estimated-depth"
    depth_dir.mkdir()
    weights = models / "depth-pro-2"
    use_focal = os.getenv("MMD_DP2_SKIP_FOCAL") != "1"
    prefetch_rgb = rgb_dir is None and os.getenv("MMD_DP2_PREFETCH_RGB", "1") == "1"
    png_workers = int(os.getenv("MMD_DP2_PNG_WORKERS", "4" if rgb_dir is None else "1"))
    if not 1 <= png_workers <= 4:
        raise ValueError("Depth Pro 2 PNG 并行数须为 1–4")
    config = replace(PRESETS["depthpro2-b"], checkpoint_uri=weights / CHECKPOINT,
                     fov_checkpoint_uri=weights / FOCAL if use_focal else None)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model, transform = create_model_and_transforms(config, device="cuda")
    assert all(param.is_cuda for param in model.parameters())
    print(f"Depth Pro 2 Base {size[0]}x{size[1]} window=16 overlap=4 shots={len(cut_points)-1} "
          f"fov={use_focal} prefetch_rgb={prefetch_rgb} png_workers={png_workers}", flush=True)

    def read_rgb(path):
        array = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if array is None:
            raise ValueError(f"无法读取原片帧 {path.name}")
        array = cv2.resize(array, size, interpolation=cv2.INTER_AREA)
        return transform(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))

    png_options = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    if (os.getenv("MMD_DP2_PNG_SUB_FILTER", "1") == "1"
            and hasattr(cv2, "IMWRITE_PNG_FILTER") and hasattr(cv2, "IMWRITE_PNG_FILTER_SUB")):
        png_options.extend((cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_SUB))

    def write_depth(path, depth, low, step):
        png = np.round(np.clip((depth.astype(np.float32) - low) / step, 0, 1) * 65535).astype(np.uint16)
        if not cv2.imwrite(str(depth_dir / path.name), png, png_options):
            raise OSError(f"深度 PNG 写入失败 {path.name}")

    with ExitStack() as stack:
        read_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if prefetch_rgb else None
        write_pool = stack.enter_context(ThreadPoolExecutor(max_workers=png_workers)) if png_workers > 1 else None
        source = stack.enter_context(stream_rgb(clip, (w, h))) if rgb_dir is None else None
        images = None
        if source is not None:
            images = (cv2.resize(array, size, interpolation=cv2.INTER_AREA) for array in source)
            if read_pool is not None:
                images = prefetch_frames(images, read_pool)
        writes = deque()
        for first, stop in zip(cut_points, cut_points[1:]):
            if images is None:
                rgb = (read_rgb(path) for path in paths[first:stop])
            else:
                rgb = (transform(array) for array in islice(images, stop-first))
            predictions = model.infer_video(rgb, window=16, overlap=4)
            samples = []
            stride = max(2, (stop - first + 159) // 160)
            with tempfile.TemporaryFile(dir=work) as spool:
                for i, (_, prediction) in enumerate(zip(paths[first:stop], predictions, strict=True)):
                    depth = prediction["inverse_depth"].detach().float().cpu().numpy()
                    if depth.shape != shape or not np.isfinite(depth).all():
                        raise ValueError("Depth Pro 2 输出尺寸无效或含非有限值")
                    packed = np.clip(depth, 0, np.finfo(np.float16).max).astype(np.float16)
                    packed.tofile(spool)
                    if i % stride == 0:
                        samples.append(packed[::4, ::4].copy())
                    if (first + i + 1) % 12 == 0 or first + i + 1 == stop:
                        print(f"Depth Pro 2 Base frame={first+i+1}", flush=True)
                low, high = np.percentile(np.stack(samples).astype(np.float32), [1, 99])
                step = max(1e-6, high - low)
                spool.seek(0)
                for path in paths[first:stop]:
                    depth = np.fromfile(spool, dtype=np.float16, count=shape[0] * shape[1]).reshape(shape)
                    if write_pool is None:
                        write_depth(path, depth, low, step)
                    else:
                        writes.append(write_pool.submit(write_depth, path, depth, low, step))
                        if len(writes) >= 2 * png_workers:
                            writes.popleft().result()
        if images is not None and next(images, None) is not None:
            raise ValueError("原片流包含未参与估深的尾帧")
        for pending in writes:
            pending.result()
    manifest = {
        "type": "video", "fps": str(rate), "depth_dir": depth_dir.name,
        "mapper": "none", "skip_mapper": True,
        "user_data": {"scene_boundary": ",".join(paths[i].stem for i in cut_points[1:-1])},
    }
    (work / "estimated-depth.yml").write_text(json.dumps(manifest), encoding="utf-8")
    free, total = torch.cuda.mem_get_info()
    print(json.dumps({
        "depth_model": MODEL, "frames": len(paths),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
        "device": torch.cuda.get_device_name(),
        "gpu_used_at_finish_mib": round((total-free) / 2**20),
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("clip", type=Path)
    parser.add_argument("rgb_dir", type=Path, nargs="?")
    parser.add_argument("work", type=Path)
    parser.add_argument("rate", type=Fraction)
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    run(args.clip, args.rgb_dir, args.work, args.rate, args.models)
