"""LTX-2.3 VR360 A outpainting, shared by the local and NAS workers."""

import bisect
from concurrent.futures import ThreadPoolExecutor
import contextlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

import cv2 as cv
import numpy as np
import requests
from scipy.ndimage import gaussian_filter1d

import engine
from stage_background import ray_grid
from stage_context import is_cut, projection
import stage_model
import vr360_sheet
import vr360_zoom
import vr360_framing
from vr360_decode import GuideCapture
from vr360_guides import BackgroundExtension, choose
from vr360_rim import OverlapToneRim, SmoothRim
from vr360_order import has_late_reference, opening_order, reverse_guide
from vr360_prompt import PromptError, durations, execute_prompt
from vr360_options import DEFAULT_PROMPT, LTX25_ASSETS, LTX25_AUDIO_VAE, LTX_FRONT_WIDTH, ltx25_available, ltx25_path
from vr360_options import LTX25_MODELS, LTX25_W4A8, LTX25_W4A8_CHECKPOINT
from vr360_options import LTX_DEFAULT_WINDOW_FRAMES, SYFE_UNION, optimization_default, syfe_union_path
from vr360_options import DEFAULT_OUTPAINT_CHECKPOINT, STEP7000_OUTPAINT_CHECKPOINT, outpaint_adapters
from vr360_options import CUSTOM_ASSET_DIRS, custom_model_files, gguf_loader_path, model_file_versions
from vr360_resume import restore_window, store_window
from vr360_finish import ExteriorFinish
from vr360_union import UNION_MODEL, People, add_guide, load_depth, write_depth


def model_dirs():
    local = engine.ROOT / ".runtime/ltx23-ab"
    root = Path(os.environ.get("MMD_VR360_WEIGHTS", engine.MODELS / "vr360-a"))
    if not root.exists() and os.name == "nt":
        root = local / "weights"
    paths = {
        name: root / name for name in ("diffusion_models", "vae", "loras", "embeddings")
    }
    if root == local / "weights":
        paths["embeddings"] = local / "base/models/embeddings"
    paths["text_encoders"] = root / "text_encoders"
    return {key: str(path.resolve()) for key, path in paths.items()}


class Geometry:
    def __init__(self, width, height, angle, curve, keep):
        self.background_extension = None
        self.backdrop = None
        self.size = (width, height)
        self.focal = width / (2 * math.tan(math.radians(angle / 2)))
        self.mx, self.my, self.outer = projection(width, height, angle, curve, keep)
        lon, lat = np.meshgrid(
            ((np.arange(1280) + 0.5) / 1280 - 0.5) * 2 * np.pi,
            ((np.arange(640) + 0.5) / 640 - 0.5) * np.pi,
        )
        z = np.cos(lat) * np.cos(lon)
        den = np.maximum(z, 1e-6) * math.tan(math.radians(angle / 2))
        self.px = (
            ((np.cos(lat) * np.sin(lon) / den + 1) * width / 2 - 0.5)
            .clip(-1e4, 1e4)
            .astype("f")
        )
        self.py = (
            ((np.sin(lat) / den * width / height + 1) * height / 2 - 0.5)
            .clip(-1e4, 1e4)
            .astype("f")
        )
        # Use the same 1/32-pixel interpolation grid for RGB and SyFe on
        # builds where floating-point remap uses different precision.
        self.guide_maps = cv.convertMaps(self.px, self.py, cv.CV_16SC2)
        self.invalid = (
            (z <= 0)
            | (self.px < -0.5)
            | (self.px >= width - 0.5)
            | (self.py < -0.5)
            | (self.py >= height - 0.5)
        )
        u, v, z = ray_grid(640, angle, curve, keep).transpose(2, 0, 1)
        self.sx = ((np.arctan2(u, z) / (2 * np.pi) + 0.5) * 1280 - 0.5).astype("f")
        self.sy = np.clip(
            (np.arctan2(v, np.hypot(u, z)) / np.pi + 0.5) * 640 - 0.5, 0, 639
        ).astype("f")

    def guide(self, frame):
        image = cv.remap(
            frame, *self.guide_maps, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        )
        image[self.invalid] = 0
        return image

    def project(self, frame):
        return cv.remap(
            frame, self.mx, self.my, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        )


@contextlib.contextmanager
def capture(path):
    cap = GuideCapture(path)
    try:
        yield cap
    finally:
        cap.release()


def read(cap):
    ok, frame = cap.read()
    if not ok:
        raise OSError("视频提前结束")
    return frame


@contextlib.contextmanager
def writer(path, width, height, rate, options):
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(rate),
        "-i",
        "pipe:0",
        "-an",
        *options,
        str(path),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"视频编码失败 {path.name}")


LOSSLESS = ["-c:v", "ffv1", "-threads", "3"]


def small_clip(work, split_shots=True):
    clip = work / "clip.mkv"
    stream = engine.video(engine.probe(clip))
    w, h = stream["width"], stream["height"]
    size = tuple(max(2, round(v * 960 / max(w, h))) for v in (w, h))
    path = work / "guide-source.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(clip),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"scale={size[0]}:{size[1]}:flags=area",
            *LOSSLESS,
            str(path),
        ],
        check=True,
    )
    edges = [0]
    previous = None
    with capture(path) as cap:
        i = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            thumb = cv.resize(image, (96, 64), interpolation=cv.INTER_AREA)
            if split_shots and previous is not None and is_cut(previous, thumb):
                edges.append(i)
            previous = thumb
            i += 1
    if not i:
        raise ValueError("视频没有可用帧")
    return path, size, edges + [i]


def source_weights(geom, options):
    coverage = cv.resize((~geom.invalid).astype("f"), (40, 20), interpolation=cv.INTER_AREA)
    inside, outside = options["source_mask_inside"], options["source_mask_outside"]
    weights = outside + (inside - outside) * coverage
    if options.get("front_only"):
        left = (1280 - LTX_FRONT_WIDTH) // (2 * 32)
        weights = weights[:, left:left + LTX_FRONT_WIDTH // 32]
    return weights


def write_source_mask(path, geom, frames, options):
    weights = source_weights(geom, options)
    np.save(path, np.broadcast_to(weights, (frames, *weights.shape)))


def use_camera_lock(options):
    return options.get("camera_lock", False) and options.get("camera_lock_strength", 1.) > 0


def apply_inference_controls(graph, uid, options):
    source = graph["13"]
    masked = options.get("source_mask_enabled", False)
    attention = options.get("source_attention", 1.0)
    if masked or attention != 1.0:
        source["class_type"] = "LTXAddVideoICLoRAGuideAdvanced"
        source["inputs"]["attention_strength"] = attention
    if masked:
        graph["source_weights"] = {"class_type": "VR360DepthMask", "inputs": {"name": uid + "-source.npy"}}
        source["inputs"]["attention_mask"] = ["source_weights", 0]
    if use_camera_lock(options):
        target, slot = ("depth_guide", "latent") if "depth_guide" in graph else ("15", "video_latent")
        inputs = graph[target]["inputs"]
        graph["camera_lock"] = {"class_type": "VR360CameraLock", "inputs": {
            "latent": inputs[slot], "camera": ["11", 0], "vae": ["3", 0], "name": uid + "-camera.npy",
            "strength": options["camera_lock_strength"], "threshold": options["camera_lock_threshold"],
            "feather": options["camera_lock_feather"], "tiled": options["vae_tiled"], "tile": options["vae_tile"],
        }}
        inputs[slot] = ["camera_lock", 0]
    if not options.get("joint_audio", True):
        graph["20"]["inputs"]["latent_image"] = graph["15"]["inputs"]["video_latent"]
        graph["22"]["inputs"]["latent"] = ["20", 0]
        for key in ("4", "14", "15", "21"):
            del graph[key]
    if "png_compression" in options:
        graph["24"]["class_type"] = "VR360SaveFrames"
        graph["24"]["inputs"]["compression"] = options["png_compression"]
    if options.get("front_only"):
        graph["12"]["inputs"]["width"] = LTX_FRONT_WIDTH
        for key in ("source_weights", "depth_mask"):
            if key in graph:
                graph[key]["inputs"]["width"] = LTX_FRONT_WIDTH


CONDITIONING_FILE = "mmd-ltx25-conditioning.safetensors"


def ltx25_text_graph(prompt):
    return {
        "clip": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": LTX25_ASSETS["text_encoders"], "type": "ltxv", "device": "default",
        }},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}},
    }


def prepare_ltx25_conditioning(instance, tmp, prompt, *, profile, destination):
    graph = ltx25_text_graph(prompt)
    graph["save"] = {"class_type": "SaveConditioning", "inputs": {
        "conditioning": ["7", 0], "filename_prefix": "conditioning-cache/ltx25",
    }}
    began = time.perf_counter()
    try:
        _, measured = execute_prompt(instance, graph, requests, profile=profile)
        source, = (tmp / "conditioning-cache").glob("ltx25_*.safetensors")
        size = source.stat().st_size
        if size == 0:
            raise OSError("empty conditioning")
        source.replace(destination)
    except (OSError, ValueError, RuntimeError, requests.RequestException) as error:
        print(f"LTX‑2.5 文本条件缓存准备失败，使用原编码流程：{error}", flush=True)
        return
    print("LTX25_CONDITIONING " + json.dumps({
        "reused": False,
        "seconds": round(time.perf_counter() - began, 3),
        "bytes": size,
        "node_seconds": durations(measured),
    }), flush=True)


def cache_w4a8_conditioning(tmp, directories, opts):
    from vr360_conditioning import PromptCache

    prompts = {CONDITIONING_FILE: opts["prompt"]}
    rear = set(opts.get("_rear_shots", ()))
    if set(opts.get("_sheet_refs", {})) - rear:
        prompts["id.safetensors"] = vr360_sheet.reference_prompt(opts)
    if rear:
        prompts["rear.safetensors"] = vr360_sheet.reference_prompt(opts, True)
    pending = []
    for name, prompt in prompts.items():
        destination = tmp / "embeddings" / name
        shared = None
        if optimization_default("reuse_conditioning") and directories.get("text_encoders"):
            began = time.perf_counter()
            graph = ltx25_text_graph(prompt)
            try:
                shared = PromptCache(engine.STATE / "prompt-cache", graph, directories, stage_model.COMFY)
                if shared.restore(destination):
                    print("LTX25_CONDITIONING " + json.dumps({
                        "reused": True, "seconds": round(time.perf_counter() - began, 3),
                        "bytes": destination.stat().st_size, "node_seconds": {},
                    }), flush=True)
                    continue
            except OSError as error:
                print(f"提示词缓存不可用，重新编码：{error}", flush=True)
        pending.append((prompt, destination, shared))
    if not pending:
        return
    text_work = tmp / "encode-only"
    try:
        text_work.mkdir()
        with stage_model.server(text_work, model_dirs=directories, vr360=True,
                                offload_streams=opts.get("offload_streams"),
                                disable_pinned_memory=True) as text_server:
            for prompt, destination, shared in pending:
                prepare_ltx25_conditioning(text_server, text_work, prompt, profile=True, destination=destination)
                if shared and destination.is_file():
                    try:
                        shared.store(destination)
                    except OSError as error:
                        print(f"未保存跨任务文本条件：{error}", flush=True)
    except (OSError, RuntimeError, requests.RequestException) as error:
        print(f"LTX‑2.5 文本条件预编码服务失败，使用原编码流程：{error}", flush=True)


def configure_ltx25(graph, prompt, *, w4a8=False):
    if w4a8:
        graph["1"] = {"class_type": "UNETLoader", "inputs": {
            "unet_name": LTX25_W4A8_CHECKPOINT, "weight_dtype": "default",
        }}
        graph["20"]["class_type"] = "MMDW4A8ResidentSampler"
    else:
        graph["1"] = {"class_type": "UnetLoaderGGUF",
                      "inputs": {"unet_name": LTX25_ASSETS["diffusion_models"]}}
    graph["3"]["inputs"]["vae_name"] = LTX25_ASSETS["vae"]
    graph["4"]["inputs"]["vae_name"] = LTX25_AUDIO_VAE
    graph["clip"] = {"class_type": "CLIPLoader", "inputs": {
        "clip_name": LTX25_ASSETS["text_encoders"], "type": "ltxv", "device": "default",
    }}
    graph["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}}


def configure_custom_ltx(graph, manifest, prompt):
    assets = manifest["assets"]
    checkpoint = assets["checkpoint"]
    if checkpoint.lower().endswith(".gguf"):
        graph["1"] = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": checkpoint}}
    else:
        graph["1"]["inputs"]["unet_name"] = checkpoint
    graph["2"]["inputs"]["lora_name"] = assets["outpaint_lora"]
    graph["3"]["inputs"]["vae_name"] = assets["video_vae"]
    if "audio_vae" in assets:
        graph["4"]["inputs"]["vae_name"] = assets["audio_vae"]
    if manifest["family"] == "ltx25":
        loader = "CLIPLoader"
        names = {"clip_name": assets["text_encoder"]}
    else:
        loader = "DualCLIPLoader"
        names = {"clip_name1": assets["text_encoder"], "clip_name2": assets["text_projection"]}
    graph["clip"] = {"class_type": loader, "inputs": {**names, "type": "ltxv", "device": "default"}}
    graph["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}}


def infer(instance, tmp, guide, uid, frames, fps, seed, checkpoint, options=None):
    began = time.perf_counter()
    graph = json.loads((engine.ROOT / "vr360_graph.json").read_text())
    graph["2"]["inputs"]["lora_name"] = checkpoint
    graph["10"]["inputs"]["file"] = guide.name
    graph["12"]["inputs"]["length"] = graph["14"]["inputs"]["frames_number"] = frames
    graph["9"]["inputs"]["frame_rate"] = graph["14"]["inputs"]["frame_rate"] = fps
    graph["19"]["inputs"]["noise_seed"] = seed
    graph["24"]["inputs"]["filename_prefix"] = uid + "/image"
    if options and "steps" in options:
        adapters = outpaint_adapters(options, checkpoint)
        loader = graph["2"]["inputs"]
        loader["lora_name"] = adapters[0][0]
        loader["strength_model"] = options["outpaint_weight"]
        if len(adapters) == 2 and options["outpaint_weight"]:
            loader["secondary_lora_name"], loader["secondary_fraction"] = adapters[1]
        graph["13"]["inputs"]["strength"] = options["source_strength"]
        graph["16"]["inputs"]["cfg"] = options["cfg"]
        graph["18"]["inputs"]["sampler_name"] = options["sampler"]
        if options["steps"] != 8:
            schedule = np.fromstring(graph["17"]["inputs"]["sigmas"], sep=",")
            sigmas = np.interp(np.linspace(0,8,options["steps"]+1), np.arange(9), schedule)
            graph["17"]["inputs"]["sigmas"] = ",".join(f"{v:.8g}" for v in sigmas)
        graph["13"]["inputs"].update(use_tiled_encode=options["vae_tiled"],tile_size=options["vae_tile"])
        if options["vae_tiled"]:
            graph["23"]["inputs"]["tile_size"] = options["vae_tile"]
        else:
            graph["23"] = {"class_type":"VAEDecode","inputs":{"samples":["22",2],"vae":["3",0]}}
        if manifest := options.get("custom_model"):
            configure_custom_ltx(graph, manifest, options["prompt"])
        elif options.get("outpaint_model") in LTX25_MODELS:
            configure_ltx25(graph, options["prompt"], w4a8=options["outpaint_model"] == LTX25_W4A8)
        elif options["prompt"] != DEFAULT_PROMPT or not (Path(model_dirs()["embeddings"]) / "vr.safetensors").is_file():
            graph["clip"] = {"class_type":"DualCLIPLoader","inputs":{
                "clip_name1":"gemma_3_12B_it_fp4_mixed.safetensors",
                "clip_name2":"ltx-2.3_text_projection_bf16.safetensors","type":"ltxv","device":"default"}}
            graph["7"] = {"class_type":"CLIPTextEncode","inputs":{"clip":["clip",0],"text":options["prompt"]}}
    if options and options.get("union_enabled"):
        add_guide(graph, uid, options)
    if options:
        apply_inference_controls(graph, uid, options)
        if options.get("background_lock") and "camera_lock" in graph and (tmp / (uid + "-bg.npz")).is_file():
            graph["camera_lock"]["inputs"]["background"] = uid + "-bg.npz"
    handoff = uid + "-handoff.npy"
    if "camera_lock" in graph and (tmp / handoff).is_file():
        graph["camera_lock"]["inputs"]["handoff"] = handoff
    active_id = vr360_sheet.attach(graph, options, uid)
    window_cache = options.get("_window_cache") if options else None
    signature, saved = restore_window(window_cache, graph, uid, frames, tmp)
    if saved is not None:
        return saved
    builtin = options and options.get("outpaint_model") in LTX25_MODELS and not options.get("custom_model")
    profile = builtin and os.getenv("MMD_LTX25_WINDOW_TIMING", "1") == "1"
    cache = tmp / "embeddings" / (vr360_sheet.conditioning_name(options, uid) if active_id else CONDITIONING_FILE)
    cached = builtin and "clip" in graph and cache.is_file()
    if cached:
        text_nodes = {key: graph.pop(key) for key in ("clip", "7")}
        graph["7"] = {"class_type": "ConditioningLoader", "inputs": {"conditioning_name": cache.name}}
    try:
        item, measured = execute_prompt(instance, graph, requests, profile=profile)
    except PromptError as error:
        if not cached or "7" not in error.nodes:
            raise
        print("LTX‑2.5 文本条件读入失败，恢复原编码流程", flush=True)
        cache.unlink(missing_ok=True)
        graph.update(text_nodes)
        cached = False
        item, measured = execute_prompt(instance, graph, requests, profile=profile)
    files = [tmp / f["subfolder"] / f["filename"] for f in item["outputs"]["24"]["images"]]
    if len(files) != frames:
        raise ValueError(f"VR360 输出 {len(files)} 帧，预期 {frames}")
    if signature is not None:
        size = graph["12"]["inputs"]
        store_window(window_cache, uid, signature, files, (size["width"], size["height"]))
    if profile:
        print("LTX25_WINDOW " + json.dumps({
            "window": uid, "frames": frames, "conditioning_file": bool(cached),
            "seconds": round(time.perf_counter() - began, 3), "started_monotonic": round(began, 3),
            "node_seconds": durations(measured, cached=cached),
        }), flush=True)
    return files


def configure_continuity(opts, edges, rate):
    """Align the shared frames to complete LTX temporal tokens, within one shot only."""
    requested = opts.get("window_overlap", 8)
    if not (opts.get("rear_continuity") and use_camera_lock(opts) and requested >= 8):
        return
    overlap = 1 + 8 * (requested // 8)
    limit = opts.get("window_frames", LTX_DEFAULT_WINDOW_FRAMES)
    opening = opts.get("opening_window_frames", limit)
    if overlap >= min(limit, opening):
        return
    fps = opts["generation_fps"]
    for index in opts.get("_rear_shots", ()):
        shot = int(index)
        first, stop = edges[shot:shot + 2]
        if math.ceil((stop - first) * fps / rate) <= opening:
            continue
        opts.setdefault("_carry_overlap", {})[first] = overlap
        schedule = windows(first, stop, rate, fps, opts)
        prev, _, ids = next(schedule)
        for start, _, following in schedule:
            if ids[-overlap:] != following[:overlap]:
                raise ValueError("跨窗口原片帧编号不一致")
            opts.setdefault("_carry_next", {})[f"shot-{shot}-{prev}"] = (start, overlap)
            prev, ids = start, following


def windows(first, stop, rate, fps, opts):
    total = math.ceil((stop - first) * fps / rate)
    start = 0
    while start < total:
        limit = opts.get("window_frames", LTX_DEFAULT_WINDOW_FRAMES)
        if start == 0 and opts.get("outpaint_model") != "h3" and opts.get("split_shots", True):
            limit = opts.get("opening_window_frames", limit)
        end = min(start + limit, total)
        count = max(9, 1 + 8 * math.ceil((end - start - 1) / 8))
        if opts.get("outpaint_model") == "h3":
            count = end - start
        ids = [min(stop - 1, first + round((start + k) * rate / fps)) for k in range(count)]
        yield start, end, ids
        if end == total:
            return
        start = end - opts.get("_carry_overlap", {}).get(first, opts.get("window_overlap", 8))


def source_frames(cap, ids):
    cap.set(cv.CAP_PROP_POS_FRAMES, ids[0])
    index = ids[0] - 1
    for target in ids:
        if index < target:
            while index < target - 1:
                if not cap.grab():
                    raise OSError("无法读取条件帧")
                index += 1
            frame = read(cap)
            index += 1
        yield frame


def prepare_controls(path, tmp, geom, edges, rate, opts, matched_shots=(), portrait=None):
    depth = opts.get("union_enabled") and opts.get("depth_enabled", True)
    extend = opts.get("guide_extension_enabled", False)
    palette = opts.get("palette_enabled")
    detectors = Path(model_dirs()["loras"]).parent / "detectors"
    direction_pose = portrait
    if direction_pose is None and opening_order(opts, 0) == "自动":
        pose_path = detectors / "dwpose.onnx"
        if pose_path.is_file() and (detectors / "person.onnx").is_file():
            from vr360_portrait import Planner
            direction_pose = Planner(pose_path, None, 0, None, rate)
        else:
            print("VR360 自动引导：缺少人物或姿态检测权重，使用正序", flush=True)
    if not (direction_pose or portrait or depth or palette or (extend and len(matched_shots) < len(edges) - 1)):
        return
    detector = People(detectors / "person.onnx", opts.get("detector_cuda", False))
    model = load_depth() if depth else None
    fps = opts["generation_fps"]
    zoom = None
    zoom_enabled = (portrait and opts.get("portrait_enabled") and opts.get("zoom_reference", True)
                    and (detectors / "isnetis.onnx").is_file())
    with capture(path) as cap, contextlib.ExitStack() as cleanup:
        for shot, (first, stop) in enumerate(zip(edges, edges[1:])):
            needs_background = extend and shot not in matched_shots
            previous_boxes = {}
            for start, _, ids in windows(first, stop, rate, fps, opts):
                needs_boxes = depth or needs_background or (palette and start == 0)
                order = opening_order(opts, start)
                detect_order = direction_pose is not None and order == "自动"
                if not (needs_boxes or portrait or detect_order):
                    break
                uid = f"shot-{shot}-{start}"
                frames = list(source_frames(cap,ids))
                boxes = None
                if needs_boxes:
                    boxes = []
                    window_boxes = {}
                    for frame_id, frame in zip(ids, frames, strict=True):
                        if frame_id not in previous_boxes:
                            previous_boxes[frame_id] = detector.boxes(frame, opts["person_threshold"])
                        window_boxes[frame_id] = previous_boxes[frame_id]
                        boxes.append(window_boxes[frame_id])
                    previous_boxes = window_boxes
                reverse = order == "倒序"
                if detect_order:
                    def people_at(i):
                        return boxes[i] if boxes is not None else detector.boxes(frames[i], opts["person_threshold"])

                    try:
                        reverse = has_late_reference(
                            frames, ids, people_at,
                            lambda frame_id, frame, box: direction_pose.observe(frame_id, frame, box, detector),
                        )
                    except Exception as error:
                        print(f"VR360 自动引导不可用，使用正序：{error}", flush=True)
                        direction_pose = None
                    if reverse:
                        (tmp / (uid + "-reverse")).touch()
                # A global single-person sheet must not condition a group.
                if (boxes and str(shot) in opts.get("_sheet_refs", {}) and
                        sum(sum(b[3] >= .32 * frames[0].shape[0] for b in row) > 1
                            for row in boxes) >= 3):
                    opts["_sheet_refs"].pop(str(shot))
                    getattr(geom, "id_local", {}).pop(shot, None)
                    opts["_rear_shots"] = [v for v in opts.get("_rear_shots", ()) if str(v) != str(shot)]
                    for name in list(opts.get("_carry_next", {})):
                        if name.startswith(f"shot-{shot}-"):
                            del opts["_carry_next"][name]
                guide = None
                if portrait:
                    try:
                        guide = portrait.plan(
                            frames, ids, boxes, detector, fps,
                            shot=shot, bounds=(first, stop),
                        )
                    except Exception as error:
                        # An optional pose provider must not interrupt the established expand path.
                        portrait = None
                        print(f"VR360 人物参考不可用，跳过：{error}", flush=True)
                    else:
                        if guide:
                            guide.save(tmp / (uid + "-portrait.npz"))
                if (zoom_enabled and portrait and not guide and len(set(ids)) < 9
                        and shot not in matched_shots and str(shot) not in opts.get("_sheet_refs", {})):
                    try:
                        if zoom is None:
                            zoom = vr360_zoom.ShortZoom(
                                path, edges[-1], detector, portrait, detectors, rate, geom.focal,
                                opts.get("detector_cuda", False),
                            )
                            cleanup.callback(zoom.close)
                        zoom.prepare(tmp, uid, ids, geom)
                    except (OSError, RuntimeError, cv.error) as exc:
                        print(f"VR360 快速变焦参考不可用 {uid}：{exc}", flush=True)
                        zoom_enabled = False
                if needs_background or (palette and start == 0):
                    (tmp / (uid + "-people.json")).write_text(json.dumps(boxes))
                if model is not None:
                    write_depth(tmp, uid, frames, boxes, fps, vr360_sheet.local(geom, shot), model, opts,
                                reverse=reverse, guidance=guide, ids=ids)
                print(f"VR360 外围条件 {uid}", flush=True)
    if model is not None:
        import torch
        del model
        torch.cuda.empty_cache()


def generate_window(instance, tmp, cap, geom, warp, shot, start, ids, opts):
    if opts.get("outpaint_model") == "h3":
        from vr360_h3 import generate
        return generate(instance, tmp, cap, geom, warp, shot, start, ids, opts)
    geom = vr360_sheet.local(geom, shot)
    fps = opts["generation_fps"]
    uid = f"shot-{shot}-{start}"
    guide = tmp / (uid + ".mkv")
    order = opening_order(opts, start)
    reverse = order == "倒序" or (order == "自动" and (tmp / (uid + "-reverse")).is_file())
    if start == 0 and opts.get("split_shots", True) and "generation_order" in opts:
        print(f"VR360 首窗口 {uid} · {'倒序' if reverse else '正序'} · {len(ids)} 帧", flush=True)
    source = []
    width = LTX_FRONT_WIDTH if opts.get("front_only") else 1280
    left = (1280 - width) // 2
    portrait_path = tmp / (uid + "-portrait.npz")
    portrait = None
    painted = 0
    zoom = vr360_zoom.load(tmp, uid)
    if portrait_path.is_file():
        from vr360_multi import Guidance
        portrait = Guidance.load(portrait_path)
        portrait_path.unlink()
    if portrait or zoom:
        weights = source_weights(geom, opts)
        portrait_weights = np.broadcast_to(weights, (len(ids), *weights.shape)).copy()
    extend = opts.get("guide_extension_enabled", False) and warp is None
    if extend:
        if geom.background_extension is None:
            geom.background_extension = BackgroundExtension(geom, opts)
        boxes = json.loads((tmp / (uid + "-people.json")).read_text())
        if len(boxes) != len(ids):
            raise ValueError("背景延续的人物框与引导帧数不匹配")
    handoff = tmp / (uid + "-handoff.npy")
    following = opts.get("_carry_next", {}).get(uid)
    backdrop = geom.backdrop if opts.get("background_lock") and not (following or handoff.is_file()) else None
    capture_from = backdrop.capture_from(shot, start, len(ids)) if backdrop else len(ids)
    guides = []
    with writer(guide, width, 640, fps, LOSSLESS) as enc:
        for i, (frame, target) in enumerate(zip(source_frames(cap,ids),ids,strict=True)):
            image = geom.guide(frame)
            if warp:
                image = warp.apply(image, target)
            elif extend:
                nearby = [box for adjacent in boxes[max(0, i-1):i+2] for box in adjacent]
                geom.background_extension.apply(image, frame, nearby)
            if portrait:
                painted += portrait.apply(image, geom, target, portrait_weights[i])
            elif zoom:
                vr360_zoom.apply(image, zoom, target, portrait_weights[i])
            canvas = image[:, left:left + width]
            enc.write(canvas.tobytes())
            if i >= capture_from:
                guides.append(canvas.copy())
            source.append(geom.project(frame))
    if portrait or zoom:
        np.save(tmp / (uid + "-source.npy"), portrait_weights[::-1] if reverse else portrait_weights)
    elif opts.get("source_mask_enabled"):
        write_source_mask(tmp / (uid + "-source.npy"), geom, len(ids), opts)
    if portrait:
        label = "多人独立参考" if isinstance(portrait, Guidance) else "局部脸参考"
        print(f"VR360 {label} {uid} · {painted} 帧", flush=True)
    if reverse:
        reverse_guide(guide, LOSSLESS)
    camera_path = tmp / (uid + "-camera.npy")
    background = tmp / (uid + "-bg.npz")
    try:
        if use_camera_lock(opts):
            known = ~geom.invalid[:, left:left + width]
            np.save(camera_path, known)
            if backdrop:
                backdrop.prepare(background, guides, known, reverse)
        files = infer(instance, tmp, guide, uid, len(ids), fps, opts["seed"] + (shot if opts.get("seed_per_shot",True) else 0), opts["outpaint_checkpoint"], opts)
    finally:
        if use_camera_lock(opts):
            camera_path.unlink(missing_ok=True)
            background.unlink(missing_ok=True)
            handoff.unlink(missing_ok=True)
    if opts.get("source_mask_enabled"):
        (tmp / (uid + "-source.npy")).unlink()
    guide.unlink()
    if opts.get("union_enabled") and opts.get("depth_enabled", True):
        (tmp / (uid + "-depth.mkv")).unlink()
        (tmp / (uid + "-mask.npy")).unlink()
    if reverse:
        files = files[::-1]
    if following:
        nxt, count = following
        tail = np.stack([cv.imread(str(f), cv.IMREAD_COLOR) for f in files[-count:]])
        np.save(tmp / f"shot-{shot}-{nxt}-handoff.npy", tail)
        print(f"VR360 背向衔接 {uid} → {nxt} · 原片帧 {ids[-count:]}", flush=True)
    elif backdrop:
        backdrop.remember(shot, start, guides, files)
    return files, source


def shot_backdrop(edges, rate, opts):
    if not (opts.get("background_lock") and use_camera_lock(opts) and opts.get("window_overlap", 8)):
        return None
    following = {}
    for shot, (first, stop) in enumerate(zip(edges, edges[1:])):
        previous = None
        for start, _, _ in windows(first, stop, rate, opts["generation_fps"], opts):
            if previous is not None:
                following[shot, previous] = start
            previous = start
    if not following:
        return None
    detectors = Path(model_dirs()["loras"]).parent / "detectors"
    for name in ("isnetis.onnx", "person.onnx"):
        if not (detectors / name).is_file():
            print(f"VR360 同镜头空景锁定跳过，缺少 {detectors / name}", flush=True)
            return None
    from vr360_backdrop import ShotBackdrop
    return ShotBackdrop(detectors, opts.get("detector_cuda", True), following)


# Partial unload leaves extra allocator segments. At 81 frames the 16 GiB
# reference card had 657 MiB left with the encoder running.
REUSE_WINDOW_FRAMES = 81


def prefetch_windows(pool, instance, tmp, cap, geom, warps, edges, rate, opts, *, barriers=None):
    resident = opts.get("outpaint_model") == LTX25_W4A8 and not opts.get("custom_model")
    staged = resident and optimization_default("late_handoff")
    reuse = resident and opts.get("front_only") and optimization_default("partial_residency")

    # Keep exactly one inference in flight while the preceding window is composited.
    def generate(shot, start, ids, next_size):
        try:
            if reuse:
                marker = tmp / "mmd-keep-weights"
                if 0 < next_size <= REUSE_WINDOW_FRAMES:
                    marker.touch()
                else:
                    marker.unlink(missing_ok=True)
            if barriers is None:
                return generate_window(instance, tmp, cap, geom, warps.get(shot), shot, start, ids, opts)
            with barriers.handoff(shot, start, tmp if staged else None):
                result = generate_window(instance, tmp, cap, geom, warps.get(shot), shot, start, ids, opts)
        except BaseException:
            if barriers is not None:
                barriers.fail()
            raise
        barriers.after_generate(shot, start)
        return result

    schedule = ((shot, start, ids) for shot, (first, stop) in enumerate(zip(edges, edges[1:]))
                for start, _, ids in windows(first, stop, rate, opts["generation_fps"], opts))
    current = next(schedule, None)
    pending = None
    while current is not None:
        following = next(schedule, None)
        ready = pending.result() if pending is not None else None
        pending = pool.submit(generate, *current, len(following[2]) if following else 0)
        current = following
        if ready is not None:
            yield ready
    if pending is not None:
        yield pending.result()


def render_shot(
    instance, tmp, cap, out, geom, rim, warp, shot, first, stop, rate, opts, prepared=None, *, temporal=None
):
    geom = vr360_sheet.local(geom, shot)
    fps = opts["generation_fps"]
    total = math.ceil((stop - first) * fps / rate)
    finish = ExteriorFinish(geom, opts) if opts.get("texture_enabled") or opts.get("palette_enabled") else None
    previous = {}
    continuous = first in opts.get("_carry_overlap", {}) and str(shot) in opts.get("_rear_shots", ())
    overlap = opts.get("_carry_overlap", {}).get(first, opts.get("window_overlap", 8))
    next_output = first
    verify_center = opts.get("outpaint_model") == "h3" and os.environ.get("MMD_H3_PROFILE") == "1"
    front_only = opts.get("front_only", False)
    margin = (1280 - LTX_FRONT_WIDTH) // 2
    expected_width = LTX_FRONT_WIDTH if front_only else 1280

    def read_panorama(file):
        image = cv.imread(str(file))
        if image is None or image.shape[:2] != (640, expected_width):
            raise ValueError(f"VR360 输出损坏 {file.name}")
        if front_only:
            image = cv.copyMakeBorder(image, 0, 0, margin, margin, cv.BORDER_CONSTANT)
        return image

    for start, end, ids in windows(first, stop, rate, fps, opts):
        count = len(ids)
        uid = f"shot-{shot}-{start}"
        if prepared is None:
            files, source = generate_window(instance, tmp, cap, geom, warp, shot, start, ids, opts)
        else:
            files, source = next(prepared)
        if opts.get("palette_enabled") and start == 0:
            people = json.loads((tmp / (uid + "-people.json")).read_text())
            picks = list(range(0, end-start, 5))
            originals = source_frames(cap, [ids[i] for i in picks])
            finish.fit_palette((raw, read_panorama(files[i]), people[i]) for i,raw in zip(picks, originals))
        bgs = []
        zoom = vr360_zoom.load(tmp, uid)
        for k, file in enumerate(files):
            image = read_panorama(file)
            if zoom:
                vr360_zoom.apply(image, zoom, ids[k])
            bg = finish.project(image) if finish is not None else cv.remap(
                image, geom.sx, geom.sy, cv.INTER_CUBIC, borderMode=cv.BORDER_WRAP
            )
            if k + start in previous:
                if continuous:
                    bg = previous[k + start]
                else:
                    alpha = (k + 1) / (overlap + 1)
                    bg = cv.addWeighted(previous[k + start], 1 - alpha, bg, alpha, 0)
            bgs.append(bg)
            file.unlink()
        previous = {
            start + k: bgs[k] for k in range(max(0, end - start - overlap), end - start)
        }
        fields = (
            gaussian_filter1d(
                np.stack([rim.field(bg, ref) for bg, ref in zip(bgs, source)]),
                1.05,
                axis=0,
                mode="nearest",
            )
            if rim
            else None
        )
        limit = stop if end == total else min(stop, first + round((end - overlap) * rate / fps))
        cap.set(cv.CAP_PROP_POS_FRAMES, next_output)
        for index in range(next_output, limit):
            hi = min(count - 1, bisect.bisect_right(ids, index))
            lo = max(0, hi - 1)
            t = np.clip((index - ids[lo]) / max(1, ids[hi] - ids[lo]), 0, 1)
            if temporal is None:
                bg = cv.addWeighted(bgs[lo], 1 - t, bgs[hi], t, 0)
            else:
                bg = temporal.between(bgs[lo], bgs[hi], t, (shot, start, lo, hi))
            ref = geom.project(read(cap))
            bg[~geom.outer] = ref[~geom.outer]
            if rim:
                bg = rim.adjust(bg, fields[lo] * (1 - t) + fields[hi] * t)
            if verify_center and not np.array_equal(bg[~geom.outer], ref[~geom.outer]):
                raise RuntimeError(f"H3 原片中心在合成时发生变化：{index}")
            out.write(bg.tobytes())
        next_output = limit
        print(f"VR360 A {uid} frame={limit}", flush=True)
        if end == total:
            break


def render_projection(plan, *, produce):
    from vr360_contour import render

    render(json.loads(plan.read_bytes()), produce=produce)


def resolve_outpaint_weights(opts, folders):
    """Keep the previous single-adapter installation usable with the new preset."""
    opts.setdefault("outpaint_checkpoint", DEFAULT_OUTPAINT_CHECKPOINT)
    adapters = outpaint_adapters(opts)
    if (adapters == ((DEFAULT_OUTPAINT_CHECKPOINT, 0.8), (STEP7000_OUTPAINT_CHECKPOINT, 0.2))
            and not any((Path(folder) / STEP7000_OUTPAINT_CHECKPOINT).is_file()
                        for folder in folders.splitlines())):
        print("缺少 step7000 权重，本次仅使用 step9000。", flush=True)
        opts["outpaint_mix_enabled"] = False
        adapters = outpaint_adapters(opts)
    description = " + ".join(f"{name} {share:.0%}" for name, share in adapters)
    print(f"VR360 A 扩画权重 {description}", flush=True)


def window_cache_weights(opts):
    if opts.get("outpaint_model") == "h3":
        from vr360_h3 import graph

        nodes = graph(opts, "window")
        weights = [("diffusion_models", nodes["8"]["inputs"]["unet_name"]),
                   ("vae", nodes["6"]["inputs"]["vae_name"]),
                   ("text_encoders", nodes["7"]["inputs"]["clip_name"])]
        if opts["h3_union"]:
            weights.append(("model_patches", nodes["15"]["inputs"]["name"]))
        return weights

    nodes = json.loads((engine.ROOT / "vr360_graph.json").read_text())
    weights = [("loras", name) for name, _ in outpaint_adapters(opts)]
    if opts.get("outpaint_model") in LTX25_MODELS:
        configure_ltx25(nodes, opts["prompt"], w4a8=opts["outpaint_model"] == LTX25_W4A8)
        weights.append(("text_encoders", nodes["clip"]["inputs"]["clip_name"]))
    elif opts.get("prompt", DEFAULT_PROMPT) == DEFAULT_PROMPT:
        weights.append(("embeddings", nodes["7"]["inputs"]["conditioning_name"]))
    else:
        weights.extend(("text_encoders", name) for name in (
            "gemma_3_12B_it_fp4_mixed.safetensors", "ltx-2.3_text_projection_bf16.safetensors",
        ))
    weights.extend((("diffusion_models", nodes["1"]["inputs"]["unet_name"]),
                    ("vae", nodes["3"]["inputs"]["vae_name"])))
    if opts.get("joint_audio", True):
        weights.append(("vae", nodes["4"]["inputs"]["vae_name"]))
    if opts.get("union_enabled"):
        weights.append(("loras", SYFE_UNION if opts.get("union_variant") == "syfe" else UNION_MODEL))
    if opts.get("character_sheet") and (Path(model_dirs()["loras"]) / vr360_sheet.WEIGHT).is_file():
        weights.append(("loras", vr360_sheet.WEIGHT))
    return weights


def render(work, key, eye, angle, rate, projection=None, *, live_projection=None):
    from vr360_stereo import finish, prepare_observations_while_sampling, stream_layers

    with engine.db() as db:
        spec = json.loads(
            db.execute("SELECT spec FROM jobs WHERE id=?", (key,)).fetchone()[0]
        )
    opts = spec["vr360"]
    # Jobs submitted before checkpoint selection used step 7000.
    h3 = opts.get("outpaint_model") == "h3"
    backend = opts.get("outpaint_model")
    ltx25 = backend in LTX25_MODELS
    w4a8 = backend == LTX25_W4A8
    directories = model_dirs()
    gguf_nodes = None
    manifest = opts.get("custom_model")
    if h3:
        import vr360_h3
        opts = dict(opts, window_frames=opts["h3_window"], window_overlap=opts["h3_overlap"])
        directories = vr360_h3.model_dirs()
        if opts["h3_union"] and not stage_model.h3_union_table().is_file():
            raise FileNotFoundError("缺少 H3 Union 时间表。请按 docs/models.md 提取 fl-union-table.npy。")
        print(f"H3 FL2VA {opts['h3_size']} px · Union 2.0 {opts['h3_union']}", flush=True)
    else:
        if opts.get("union_enabled") and opts.get("union_variant") == "syfe":
            syfe_weights = syfe_union_path()
            if syfe_weights is None:
                raise RuntimeError("本服务缺少 SyFe Union 权重")
            directories["loras"] += "\n" + str(syfe_weights.parent)
            print("SyFe Union · 1.0× 参考分辨率", flush=True)
        if ltx25 and not manifest:
            if not ltx25_available(backend):
                label = "W4A8" if w4a8 else "Q4_K_M"
                raise RuntimeError(f"LTX-2.5 {label} 权重或配套文件未安装")
            home = ltx25_path()
            for kind in LTX25_ASSETS:
                directories[kind] = str(home / "models" / kind)
            if w4a8:
                print("LTX-2.5 W4A8 · 采样全驻", flush=True)
            else:
                gguf_nodes = home / "gguf_nodes"
                print("LTX-2.5 Distilled Q4_K_M", flush=True)
        if not manifest:
            resolve_outpaint_weights(opts, directories["loras"])
        if w4a8 and opts.get("union_enabled") and opts.get("union_variant", "official") == "official":
            print("官方 Union · 0.5× 参考分辨率", flush=True)
        if opts.get("front_only"):
            margin = (LTX_FRONT_WIDTH - 640) * 180 / 1280
            print(f"LTX 前半球推理 {LTX_FRONT_WIDTH}×640（左右各留 {margin:g}°）", flush=True)
    if manifest:
        custom_paths = custom_model_files(manifest["id"], manifest["assets"])
        if model_file_versions(custom_paths) != manifest["versions"]:
            raise ValueError("自定义模型权重已在入队后变更，请重新提交任务")
        custom_dirs = {CUSTOM_ASSET_DIRS[role]: str(path.parent) for role, path in custom_paths.items()}
        if opts.get("union_enabled"):
            custom_dirs["loras"] += "\n" + directories["loras"]
        directories.update(custom_dirs)
        if custom_paths["checkpoint"].suffix.lower() == ".gguf":
            loader = gguf_loader_path()
            if not loader.is_file():
                raise FileNotFoundError("自定义 LTX 模型缺少 GGUF 加载器")
            gguf_nodes = loader.parent
        print(f"自定义扩画模型 {manifest['label']}", flush=True)
    if not h3 and opts.get("natural_framing", True):
        # Reuse the same text condition for every ordinary window. Keep the
        # bundled embedding when no matching text encoder is available.
        encoders = ("gemma_3_12B_it_fp4_mixed.safetensors", "ltx-2.3_text_projection_bf16.safetensors")
        if manifest or ltx25 or opts["prompt"] != DEFAULT_PROMPT or all(
            (Path(directories["text_encoders"]) / name).is_file() for name in encoders
        ):
            opts["prompt"] = vr360_framing.prompt(opts["prompt"])
        print("VR360 保持人物比例，允许自然出框", flush=True)
    if not manifest and optimization_default("window_resume"):
        from vr360_resume import WindowCache, job_directory, runtime_signature

        try:
            identity = runtime_signature(engine.ROOT, stage_model.COMFY, stage_model.python_for_model(h3),
                                         directories, window_cache_weights(opts), h3=h3, gguf_nodes=gguf_nodes)
            opts["_window_cache"] = WindowCache(job_directory(engine.STATE, key), identity)
        except (OSError, ValueError) as error:
            print(f"VR360 窗口检查点不可用：{error}", flush=True)
    cv.setNumThreads(2)
    profile = h3 and os.environ.get("MMD_H3_PROFILE") == "1"
    began = time.perf_counter()
    path, size, edges = small_clip(work, opts.get("split_shots", True))
    geom = Geometry(
        *size, angle, spec.get("curvature", 0), spec.get("keep_center", False)
    )
    geom.natural_framing = not h3 and opts.get("natural_framing", True)
    geom.backdrop = shot_backdrop(edges, rate, opts)
    temporal = None
    if opts.get("rife_enabled") and ltx25:
        from vr360_rife import RifeExteriorTemporal
        temporal = RifeExteriorTemporal(geom.outer)
        print("RIFE 4.9 · 画外运动区域补帧", flush=True)
    if h3:
        geom.fisheye = vr360_h3.Fisheye(geom, angle, opts["h3_size"])
    warps = (
        choose(path, edges, angle, size[0] / size[1], float(rate))
        if opts["match_stage"]
        else {}
    )
    preserve_contrast = optimization_default("seam_preserve_contrast")
    rim = None
    if opts["seam_luma"]:
        brightness = opts.get("seam_strength", 1.0)
        if "seam_contrast" in opts:
            if brightness or opts["seam_contrast"]:
                rim = OverlapToneRim(geom.outer, brightness, opts["seam_contrast"], preserve_contrast)
        else:
            # Jobs already in the queue keep their saved correction.
            rim = SmoothRim(geom.outer, preserve_contrast=preserve_contrast, strength=brightness)
    mono = work / "vr360-mono.mkv"
    observation_cache = None
    live = None
    early_observations = w4a8 and opts["observed_edges"] and os.getenv("MMD_STEREO_OBSERVATIONS_EARLY") == "1"
    native_live = False
    if (live_projection is None and projection is not None
            and not early_observations and optimization_default("guarded_projection")):
        from functools import partial
        from vr360_live_projection import guarded_projection, parallel_window_limit

        limit = parallel_window_limit(geom, edges, rate, opts, windows, resident=w4a8)
        if limit is None:
            print("本任务的窗口负载超出并行范围，使用串行流式投影", flush=True)
        else:
            native_live = True
            live_projection = partial(guarded_projection, windows=windows, limit=limit)
    with tempfile.TemporaryDirectory(dir=work) as temp:
        tmp = Path(temp)
        portrait = None
        if not h3 and opts.get("character_sheet"):
            vr360_sheet.prepare(tmp, engine.source(spec["rel"]), Path(model_dirs()["loras"]).parent,
                                geom, edges, rate, spec, angle, warps)
            configure_continuity(opts, edges, rate)
        if (not h3 and (opts.get("portrait_enabled") or opts.get("multi_reference")) and opts.get("source_mask_enabled")
                and opts.get("split_shots", True)):
            from vr360_multi import Planner
            model = Path(model_dirs()["loras"]).parent / "detectors/dwpose.onnx"
            if model.is_file():
                portrait = Planner(
                    model, engine.source(spec["rel"]), spec["start"], size, rate,
                    single_enabled=opts.get("portrait_enabled", False),
                    multi_enabled=opts.get("multi_reference", False),
                    options=opts,
                )
            else:
                print("VR360 人物参考：未安装 detectors/dwpose.onnx，跳过", flush=True)
        if portrait:
            prepare_controls(path, tmp, geom, edges, rate, opts, warps, portrait)
        else:
            prepare_controls(path, tmp, geom, edges, rate, opts, warps)
        del portrait
        controls_ready = time.perf_counter()
        cache_conditioning = ltx25 and not manifest and (
            w4a8 or os.getenv("MMD_LTX25_CONDITIONING_CACHE", "0") == "1"
        )
        if cache_conditioning:
            embeddings = tmp / "embeddings"
            embeddings.mkdir()
            directories["embeddings"] = str(embeddings) + "\n" + directories["embeddings"]
            if w4a8:
                cache_w4a8_conditioning(tmp, directories, opts)
        conditions_ready = time.perf_counter()
        reserve = os.getenv("MMD_LTX25_RESERVE_VRAM") if ltx25 and not manifest else None
        disable_pinned = w4a8 or (ltx25 and not manifest and os.getenv("MMD_LTX25_DISABLE_PINNED_MEMORY") == "1")

        with (
            (prepare_observations_while_sampling(work, edges, rate, opts) if early_observations
             else contextlib.nullcontext()) as resolve_observations,
            stage_model.server(tmp, model_dirs=directories, vr360=True, offload_streams=opts.get("offload_streams"),
                               h3=h3, gguf_nodes=gguf_nodes, w4a8_resident=w4a8,
                               disable_pinned_memory=disable_pinned, overlap_projection=native_live,
                               gguf_reserve_vram=float(reserve) if reserve is not None else 3.0) as instance,
            capture(path) as cap,
            capture(path) as guide_cap,
            ThreadPoolExecutor(max_workers=1) as pool,
            writer(mono, 640, 640, rate, LOSSLESS) as out,
            (live_projection(out, work, mono, geom, edges, rate, opts, projection)
             if live_projection is not None and projection is not None and not early_observations
             else contextlib.nullcontext()) as live,
        ):
            if cache_conditioning and not w4a8:
                prepare_ltx25_conditioning(instance, tmp, opts["prompt"],
                                           profile=os.getenv("MMD_LTX25_WINDOW_TIMING", "1") == "1",
                                           destination=tmp / "embeddings" / CONDITIONING_FILE)
            prepared = prefetch_windows(pool, instance, tmp, guide_cap, geom, warps, edges, rate, opts,
                                        barriers=getattr(live, "window_barriers", None) if native_live else None)
            for shot, (first, stop) in enumerate(zip(edges, edges[1:])):
                render_shot(
                    instance,
                    tmp,
                    cap,
                    live if live is not None else out,
                    geom,
                    rim,
                    warps.get(shot),
                    shot,
                    first,
                    stop,
                    rate,
                    opts,
                    prepared, temporal=temporal,
                )
            if resolve_observations is not None:
                observation_cache = resolve_observations()
    mono_ready = time.perf_counter()
    with observation_cache.open("rb") if observation_cache else contextlib.nullcontext() as observations:
        if projection is not None and (live is None or not live.completed):
            engine.set_stage(key, "双眼合成、VR180 投影与封装", 4, edges[-1])
            try:
                def produce(writer):
                    stream_layers(writer, work, mono, geom, edges, rate, opts, prepared=observations)

                render_projection(projection, produce=produce)
            except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
                print(f"流式 VR180 投影不可用，使用中间文件重做合成：{error}", flush=True)
                if observations is not None:
                    observations.seek(0)
                projection = None
        if projection is None:
            engine.set_stage(key, "双眼补边与细节合成", 4, edges[-1])

            def report(frame):
                print(f"VR180 双眼合成 frame={frame}", flush=True)

            finish(work, mono, geom, edges, rate, opts, prepared=observations, progress=report)
    if profile:
        print("H3_STAGE " + json.dumps(dict(
            guides=controls_ready-began, inference_and_mono=mono_ready-controls_ready,
            stereo_and_detail=time.perf_counter()-mono_ready, shot_edges=edges,
        )), flush=True)
    elif ltx25 and os.getenv("MMD_LTX25_WINDOW_TIMING", "1") == "1":
        print("LTX25_STAGE " + json.dumps(dict(
            guides=round(controls_ready-began, 3), conditioning=round(conditions_ready-controls_ready, 3),
            inference_and_mono=round(mono_ready-conditions_ready, 3), streamed_projection=projection is not None,
            stereo_and_detail=round(time.perf_counter()-mono_ready, 3), shot_edges=edges,
        )), flush=True)


if __name__ == "__main__":
    render(
        Path(sys.argv[1]),
        sys.argv[2],
        int(sys.argv[3]),
        int(sys.argv[4]),
        Fraction(sys.argv[5]),
        Path(sys.argv[6]) if len(sys.argv) > 6 else None,
    )
