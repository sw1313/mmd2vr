"""Opening-shot identity reference. Keep the native projection outside selected shots."""

import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np


def stereographic(core, angle, curve, keep, radius=278.0):

    g = copy.copy(core)
    g.background_extension = None
    w, h = core.size
    focal = 0.5 * w / np.tan(np.deg2rad(0.5 * angle))
    y, x = np.ogrid[:640, :1280]
    a = (x + 0.5 - 640) / radius
    b = (y + 0.5 - 320) / radius
    sq = a * a + b * b
    rays = np.stack([2 * a / (1 + sq), 2 * b / (1 + sq), (1 - sq) / (1 + sq)], axis=-1)
    g.id_rays = rays.astype("f")
    lon = np.arctan2(rays[:, :, 0], rays[:, :, 2])
    lat = np.arcsin(rays[:, :, 1])
    g.px = (w * 0.5 - 0.5 + lon * focal).astype("f")
    g.py = np.clip(h * 0.5 - 0.5 + np.tan(lat) * focal, -10000, 10000).astype("f")
    g.guide_maps = cv.convertMaps(g.px, g.py, cv.CV_16SC2)
    g.invalid = (
        (g.px < -0.5)
        | (g.py < -0.5)
        | (g.px >= w - 0.5)
        | (g.py >= h - 0.5)
        | (sq >= 1)
    )
    t = (np.arange(640) + 0.5 - 320) * np.pi / 640
    az, el = np.meshgrid(t, t)
    rx = np.cos(el) * np.sin(az)
    ry = np.sin(el)
    rz = np.cos(el) * np.cos(az)
    g.sx = (639.5 + radius * rx / (1 + rz)).astype("f")
    g.sy = (319.5 + radius * ry / (1 + rz)).astype("f")
    valid = ~core.outer
    diff = [
        np.hypot(cv.remap(z, g.sx, g.sy, cv.INTER_LINEAR) - q, 0)[valid]
        for z, q in [(g.px, core.mx), (g.py, core.my)]
    ]
    print(
        "AUTO_ARC_MAP",
        w,
        h,
        "radius",
        radius,
        "ray roundtrip error px",
        [(float(np.quantile(d, 0.99)), float(d.max())) for d in diff],
        flush=True,
    )
    if any(d.max() >= 0.5 for d in diff):
        return core
    return g


def local(g, shot):
    return getattr(g, "id_local", {}).get(shot, g)


WEIGHT = "Best_FaceID_CharacterSheet_v1.0_LoRA.safetensors"


def reference_prompt(opts, rear=False):
    if opts.get("natural_framing", True):
        view = "viewed from behind, facing away from the viewer" if rear else "in the original pose"
        return (
            f"ref_t2v: A 3D animated dancer {view} continues the same movement. "
            "Use the reference for identity, hairstyle and clothing only where visible. "
            + opts["prompt"]
        )
    if rear:
        return (
            "ref_t2v: A single animated dancer viewed from behind, facing away from the viewer. The back of the head, hair, shoulders and outfit match the rear views in the reference. The dancer continues the original movement. "
            + opts["prompt"]
        )
    return (
        "ref_t2v: A 3D animated dancer continues dancing in the same costume on the same stage. Preserve the dancer's anime facial features, hair and costume from the reference. "
        + opts["prompt"]
    )


def prepare(tmp, src, root, geom, edges, rate, spec, angle, warps):
    opts = spec["vr360"]
    if not opts.get("character_sheet") or not opts.get("split_shots", True):
        return
    detectors = root / "detectors"
    needed = [root / "loras" / WEIGHT] + [
        detectors / f for f in ("person.onnx", "dwpose.onnx", "isnetis.onnx")
    ]
    for path in needed:
        if not path.is_file():
            print("CharacterSheet 缺少组件，跳过", path.name, flush=True)
            return
    # Probe only the first ten seconds of the clip. Never split generation windows.
    stop = min(round(rate * 10), int(edges[-1]))
    cuts = [int(x) for x in edges if x < stop] + [stop]
    if not set(range(len(cuts) - 1)) - set(warps):
        return
    start = time.perf_counter()
    try:
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("vr360_sheet_picker.py")),
                str(tmp),
                str(src),
                json.dumps(cuts),
                str(float(rate)),
                str(spec.get("start", 0)),
                str(detectors),
                str(int(opts.get("detector_cuda", True))),
                str(int(opts.get("rear_reference", False))),
                str(int(bool(opts.get("body_depth") and opts.get("union_enabled") and opts.get("depth_enabled", True)))),
            ],
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        print("CharacterSheet 筛选未完成，保留普通引导", exc, flush=True)
        return
    finally:
        print("AUTO_FACE_SECONDS", round(time.perf_counter() - start, 3), flush=True)
    import hashlib

    names = {}
    refs = {}
    for f in sorted(tmp.glob("sheet-*.png")):
        shot = int(f.stem.split("-")[1])
        if shot not in warps:
            refs[str(shot)] = names.setdefault(
                hashlib.sha256(f.read_bytes()).digest(), f.name
            )
    if not refs:
        return
    opts["_sheet_refs"] = refs
    opts["_rear_shots"] = [k for k in refs if (tmp / f"rear-{k}").exists()]
    # The analytic camera below assumes the cylindrical, centre-preserving projection.
    if spec.get("keep_center") and spec.get("curvature") == 100:
        g = stereographic(geom, angle, 100, True)
        if g is not geom:
            geom.id_local = {int(k): g for k in refs}
    print("AUTO_ARC_SHOTS", refs, flush=True)


def conditioning_name(opts, uid):
    return (
        "rear.safetensors"
        if uid.split("-")[1] in opts.get("_rear_shots", ())
        else "id.safetensors"
    )


def attach(graph, opts, uid):
    refs = (opts or {}).get("_sheet_refs")
    if not refs:
        return False
    _, shot, start = uid.split("-")
    if start != "0" and shot not in opts.get("_rear_shots", []):
        return False
    ref = refs.get(shot)
    if not ref:
        return False
    if "clip" not in graph:
        graph["clip"] = {
            "class_type": "DualCLIPLoader",
            "inputs": {
                "clip_name1": "gemma_3_12B_it_fp4_mixed.safetensors",
                "clip_name2": "ltx-2.3_text_projection_bf16.safetensors",
                "type": "ltxv",
                "device": "default",
            },
        }
        graph["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0]}}
    graph["7"]["inputs"]["text"] = reference_prompt(
        opts, shot in opts.get("_rear_shots", ())
    )
    g = graph["16"]["inputs"]
    graph["refimg"] = {"class_type": "LoadImage", "inputs": {"image": ref}}
    graph["idref"] = {
        "class_type": "MMDCharacterSheet",
        "inputs": {
            "model": g["model"],
            "vae": ["3", 0],
            "reference_image": ["refimg", 0],
            "lora_name": WEIGHT,
        },
    }
    g["model"] = ["idref", 0]
    print("AUTO_ID_ACTIVE", uid, ref, flush=True)
    return True
