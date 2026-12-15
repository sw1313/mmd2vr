"""One-person torso/neck depth guidance for cross-cut CharacterSheet shots."""

import json
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d

from vr360_multi import Person, proportions, target
from vr360_portrait import Observation


def store_match(folder, shot, d, pl, person, x, y, k, poses, first, fps):
    obs = pl.observe(0, d[1], d[4][0] if d[4] else d[3], person)
    info = dict(
        cut=[x, y, k],
        frame=d[0],
        p=obs.points,
        c=obs.confidence,
        dst=np.array([np.column_stack((o.points, o.confidence)) for t, b, o in poses]),
        box=np.array([b for t, b, o in poses]),
        first=first,
        fps=fps,
        times=np.array([t for t, b, o in poses]),
    )
    np.savez(folder / f"single-{shot}.npz", **info)


def store_body(folder, fid, samples, identities, picks):
    t = perf_counter()
    ref = next(row for row in samples if row[0] == picks["front"])
    rows = []
    for ix in identities:
        f, im, m, p, b = samples[ix]
        if p[[5, 6, 11, 12], 2].min() < 0.32 or p[11:13, 1].mean() <= p[5:7, 1].mean():
            continue
        rows.append(Person(b, Observation(f, im, p[:, :2], p[:, 2])))
    if not rows:
        return
    ratios = proportions(rows)
    # Use only the accepted identity, with both eyes above the shoulder line.
    sizes = []
    for a in rows:
        if a.torso <= 0 or not a.front or a.face < 0.45:
            continue
        dy = (a.shoulder[1] - a.nose[1]) / a.torso
        wide = abs(a.p[5, 0] - a.p[6, 0]) / a.torso
        if 0.16 < dy < 0.70 and 0.28 < wide < 1.15:
            sizes.append([dy, wide])
    p = ref[3]
    sh = p[5:7, :2].mean(0)
    hip = p[11:13, :2].mean(0)
    T = hip[1] - sh[1]
    if T <= 0:
        return
    dim = (
        np.median(sizes, 0)
        if sizes
        else np.array([(sh[1] - p[0, 1]) / T, abs(p[5, 0] - p[6, 0]) / T])
    )
    np.savez(
        folder / f"body-{fid}.npz",
        idx=ref[0],
        image=ref[1],
        mask=ref[2],
        p=p,
        ratios=ratios,
        dim=dim,
        bounds=ref[4],
        count=len(rows),
    )
    print(
        "BODY_PROPORTIONS",
        len(rows),
        len(sizes),
        np.round(ratios, 3).tolist(),
        np.round(dim, 3).tolist(),
        round(perf_counter() - t, 3),
        flush=True,
    )


def registered(entry, body):
    # Map positions to the same 640x360 canvas used to match the clothing.
    x, y, k = entry["cut"]
    p, c = entry["p"], entry["c"]
    sh = p[5:7].mean(0)
    hip = p[11:13].mean(0)
    if c[[5, 6, 11, 12]].min() < 0.25 or not p[0, 1] < sh[1] < hip[1] or y < sh[1]:
        return
    T = float((hip[1] - sh[1]) * k)
    if T < 35:
        return
    ratios = body["ratios"]
    # Recover scale from thigh/shin when the crop still includes a complete leg.
    obs = []
    frame = np.zeros((360, 640, 3), np.uint8)
    for points, box in zip(entry["dst"], entry["box"]):
        a = Person(box, Observation(0, frame, points[:, :2], points[:, 2]))
        u = target(a, ratios)
        if u is not None and 0.6 * T < u[1] < 1.5 * T and u[0][1] < 0:
            obs.append([*u[0], u[1]])
    dy = (sh[1] - y) * k
    if obs:
        s = np.median(obs, axis=0)
        T = 0.65 * s[2] + 0.35 * T
        dy = 0.65 * s[1] + 0.35 * dy
    # Infer seam height from the observed pelvis if shoulders are entirely absent.
    hips = entry["dst"][:, 11:13]
    valid = (
        (hips[:, :, 2].min(1) > 0.24)
        & (hips[:, :, 1].min(1) > 12)
        & (hips[:, :, 1].max(1) < 340)
    )
    if not obs and valid.any():
        visible_hip = hips[valid, :, 1].mean(1)
        candidate = np.median(visible_hip) - T
        if candidate < 0 and abs(candidate - dy) < 0.30 * T:
            dy = 0.75 * dy + 0.25 * candidate
    if dy >= -4:
        return
    return T, dy, obs


def temporal_centers(frames, depth, entry, body, fit, fps):
    n, h, w = depth.shape
    T, dy, obs = fit
    p = entry["p"]
    cx, cy, k = entry["cut"]
    a, b = p[5:7].mean(0), p[11:13].mean(0)
    prior = (np.interp(cy, [a[1], b[1]], [a[0], b[0]]) - cx) * k
    dist = body["dim"][1] * T
    us = (np.arange(w) + 0.5) * 640 / w
    # A near garment is not a torso. Anchor to observed hips/legs, using
    # sparse motion of the shirt to follow translation between reliable samples.
    stamps = np.rint(
        (entry["times"] * entry["fps"] - entry["first"]) * fps / entry["fps"]
    ).clip(0, n - 1)
    anchors = []
    for i, row in enumerate(entry["dst"]):
        x, y, bw, bh = entry["box"][i]
        if obs:
            anchor = float(np.median(obs, axis=0)[0])
        elif row[11:13, 2].min() > 0.22 and np.all(
            (row[11:13, 1] > 8) & (row[11:13, 1] < 352)
        ):
            anchor = float(
                row[11:13, 0].mean()
                + np.clip((a[0] - b[0]) * k, -0.25 * dist, 0.25 * dist)
            )
        else:
            anchor = float(x + bw * 0.5)
        if abs(prior - anchor) < 0.35 * dist:
            anchor = 0.80 * anchor + 0.20 * prior
        anchors.append(float(np.clip(anchor, x, x + bw)))
    drift = [0.0]
    old = None
    for i, frame in enumerate(frames):
        gray = cv.resize(
            cv.cvtColor(frame, cv.COLOR_BGR2GRAY),
            (640, 360),
            interpolation=cv.INTER_AREA,
        )
        if old is not None:
            select = np.zeros_like(gray)
            anchor = np.interp(i, stamps, anchors)
            radius = np.clip(dist * 0.52, 46, 154)
            select[
                4:240, max(0, round(anchor - radius)) : min(640, round(anchor + radius))
            ] = 255
            feat = cv.goodFeaturesToTrack(old, 80, 0.02, 7, mask=select)
            move = 0.0
            if feat is not None and len(feat) > 4:
                pts, ok, err = cv.calcOpticalFlowPyrLK(old, gray, feat, None)
                use = (ok.ravel() > 0) & (err.ravel() < 20)
                if use.sum() >= 4:
                    move = float(
                        np.clip(
                            np.median((pts - feat)[use, 0, 0]),
                            -0.08 * dist,
                            0.08 * dist,
                        )
                    )
            drift.append(drift[-1] + move)
        old = gray
    track = np.asarray(drift) + np.interp(
        np.arange(n), stamps, np.array(anchors) - np.interp(stamps, np.arange(n), drift)
    )
    near = []
    for i, dep in enumerate(depth):
        strip = np.mean(dep[: max(4, h // 12)], 0)
        hi = np.percentile(strip, 95)
        center = track[i]
        fg = strip[np.abs(us - center) < max(12, dist * 0.4)]
        near.append(float(np.percentile(fg, 80)) if fg.size else float(hi))

    return gaussian_filter1d(
        track, max(1, fps * 0.075), mode="nearest"
    ), gaussian_filter1d(near, 1.6, mode="nearest").clip(0.65, 0.98)


def make_guide(tmp, uid, frames, geom, model, depth, opts, fps):
    if not opts.get("body_depth") or not opts.get("_sheet_refs"):
        return
    _, shot, start = uid.split("-")
    ref = tmp / f"single-{shot}.npz"
    bodyfile = tmp / f"bodylink-{shot}.txt"
    if (
        start != "0"
        or shot not in opts.get("_sheet_refs", {})
        or shot in opts.get("_rear_shots", [])
        or not ref.exists()
        or not bodyfile.exists()
        or not hasattr(geom, "id_rays")
    ):
        return
    tick = perf_counter()
    with np.load(ref) as fp:
        entry = dict(fp)
    with np.load(tmp / ("body-" + bodyfile.read_text() + ".npz")) as fp:
        body = dict(fp)
    fit = registered(entry, body)
    if fit is None:
        print("BODY_MISSING", uid, flush=True)
        return
    center, near = temporal_centers(frames, depth, entry, body, fit, fps)
    cache = tmp / f"bodydepth-{int(body['idx'])}.npy"
    if not cache.exists():
        frame = cv.cvtColor(body["image"], cv.COLOR_BGR2RGB)
        z, _ = model.infer_video_depth(
            np.array([frame]),
            target_fps=fps,
            input_size=opts["depth_size"],
            device="cuda",
        )
        np.save(cache, z[0])
    front_depth = np.load(cache)
    return raster(uid, geom, depth, body, entry, fit, center, near, front_depth, tick)


def raster(uid, geom, depth, body, entry, fit, center, near, front_depth, tick):
    T, dy, obs = fit
    p = body["p"][:, :2]
    sh = p[5:7].mean(0)
    hip = p[11:13].mean(0)
    nose = p[0]
    unit = hip[1] - sh[1]
    # Align to the matching torso, then estimate the head drop using the
    # robust face-to-shoulder ratio from independent full-body frames.
    if unit <= 0:
        return None
    scale = T / unit
    desired_neck = np.clip(body["dim"][0], 0.24, 0.60) * T
    stretch = np.clip(desired_neck / max(1, (sh[1] - nose[1]) * scale), 0.88, 1.2)
    mask = body["mask"].astype("f") / 255
    valid = mask > 0.65
    if not valid.any():
        return None
    lo, hi = np.percentile(front_depth[valid], [6, 98])
    depth_rel = np.clip((front_depth - lo) / max(1e-6, hi - lo), 0, 1)
    # Preserve actual relative depth within the head, neck and clothing.
    # Blend the sides into the estimated background to define a silhouette.
    gy, gx = np.ogrid[:360, :640]
    face_center = p[1:3].mean(0) if body["p"][1:3, 2].min() > 0.3 else nose
    head_radius = max(0.22 * unit, nose[1] - body["bounds"][1])
    r2 = ((gx - face_center[0]) / (head_radius * 0.95)) ** 2 + (
        (gy - face_center[1]) / head_radius
    ) ** 2
    relief = np.sqrt(np.maximum(0, 1 - r2))
    u = np.clip((gy - sh[1]) / unit, 0, 1)
    axis_x = sh[0] + u * (hip[0] - sh[0])
    dx = (gx - axis_x) / unit
    halfwidth = np.clip(abs(p[5, 0] - p[6, 0]) / unit * 0.5, 0.19, 0.50)
    torso = np.sqrt(np.maximum(0, 1 - (dx / (halfwidth + 0.10)) ** 2)) * np.clip(
        1 - abs(u - 0.32), 0, 1
    )
    torso *= np.clip(1 + (gy - sh[1]) / (0.16 * unit), 0, 1)
    shading = 0.46 + 0.33 * depth_rel + 0.19 * np.maximum(torso, relief)
    density = (mask * shading).astype("f")
    height, width = depth.shape[1:]
    X, Y = geom.px[:320], geom.py[:320]
    seam = np.argmax(~geom.invalid[:320], axis=0)
    cols = np.flatnonzero((seam > 1) & (seam < 318))[1:-1]
    if not len(cols):
        return None
    sx = (X[seam[cols], cols] + 0.5) * 640 / width
    outside = geom.invalid[:320] & (geom.id_rays[:320, :, 2] > 0) & (Y < -0.5)
    yy, xx = np.mgrid[:320, :1280].astype("f")
    headroom = abs(dy) + (sh[1] - body["bounds"][1]) * scale * stretch
    guide = []
    stats = []
    for i, cx in enumerate(center):
        col = int(cols[np.argmin(abs(sx - cx))])
        edge = int(seam[col])
        sy = (Y[edge + 2, col] - Y[edge - 2, col]) * 360 / (4 * height)
        first = np.argmax(geom.id_rays[:edge, col, 2] > 0)
        # Keep a continuous vertical scale at the seam, cap only to the
        # available front-hemisphere height. Don't compress the head into the collar.
        step = min(1 / max(sy, 0.1), 0.94 * (edge - first) / headroom)
        scale_y = step * scale
        scale_x = min(
            1.12 * scale_y,
            2 * scale / max(0.01, (X[edge, col + 1] - X[edge, col - 1]) * 640 / width),
        )
        shoulder = edge + dy * step
        my = sh[1] + (yy - shoulder) / scale_y / np.where(
            yy < shoulder, stretch, 1.0
        ).astype("f")
        lean = np.clip(
            (entry["p"][5:7, 0].mean() - entry["p"][11:13, 0].mean())
            * entry["cut"][2]
            / T,
            -0.32,
            0.32,
        )
        topline = col + lean * np.minimum(edge - yy, step * T)
        # Remove tilt of the neutral standing reference before applying the
        # measured torso drift. Crown and shoulders move together.
        mx = (
            (xx - topline) / scale_x
            + sh[0]
            + np.clip((my - sh[1]) / unit, 0, 1) * (hip[0] - sh[0])
        )

        def project(z):
            return cv.remap(
                z,
                mx.astype("f"),
                my.astype("f"),
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_CONSTANT,
            )

        matte = project(mask)
        value = project(density) / np.maximum(0.01, matte)
        value = np.clip(value * (0.68 + 0.32 * near[i]), 0, 1)
        matte = cv.GaussianBlur(matte, (0, 0), 1.65)
        # Include neighboring background in the attention band so that SyFe
        # sees the neck cutout and both shoulder edges, not just a filled patch.
        ring = cv.dilate(matte, cv.getStructuringElement(cv.MORPH_ELLIPSE, (53, 53)))
        weight = np.clip((matte - 0.07) * 1.25, 0, 1) * outside
        block = (ring * outside).reshape(10, 32, 40, 32).mean((1, 3))
        attn = np.pad(np.clip(1.65 * block, 0, 1), ((0, 10), (0, 0))).astype("f")
        assert not np.any(weight[~outside]) and np.isfinite(value).all()
        guide.append((value.astype("f"), weight.astype("f"), attn))
        stats.append(
            [
                col,
                edge,
                shoulder,
                shoulder + (nose[1] - sh[1]) * scale_y * stretch,
                edge - headroom * step,
            ]
        )
    print(
        "ANATOMY_SYFE",
        uid,
        json.dumps(
            dict(
                frames=len(guide),
                source=float(entry["frame"]),
                calibration=int(body["idx"]),
                joints=len(obs),
                width_height=body["dim"].tolist(),
                torso=float(T),
                shoulder_y=float(dy),
                column_seam_shoulder_nose_crown=np.round(
                    stats[len(stats) // 2], 2
                ).tolist(),
                cells=int((guide[0][2] > 0.1).sum()),
                seconds=round(perf_counter() - tick, 4),
            )
        ),
        flush=True,
    )
    return guide


def multi_depth(uid, guidance, ids, geom, depth, *, model=None, fps=None, input_size=None):
    """Reproject each upper-body donor's existing depth. Skip ambiguous overlaps."""
    tick = perf_counter()
    donors = {}
    external = {}
    for index, (track_id, source, crop) in guidance.upper_refs.items():
        if isinstance(source, np.ndarray):
            if id(source) not in external:
                rgb = cv.cvtColor(source, cv.COLOR_BGR2RGB)
                pred, _ = model.infer_video_depth(
                    rgb[None], target_fps=fps, input_size=input_size, device="cuda"
                )
                external[id(source)] = pred[0]
            dep = external[id(source)][crop]
        else:
            dep = depth[ids.index(source)][crop]
        alpha = guidance.guides[index][1]
        region = alpha > 0.6
        if not region.any():
            continue
        low, high = np.percentile(dep[region], [6, 98])
        relative = np.clip((dep - low) / max(1e-6, high - low), 0, 1)
        donors[index] = (track_id, (alpha * (0.46 + 0.52 * relative)).astype("f"))
    if not donors:
        return {}
    h, w = geom.invalid.shape
    layers = {}
    counts = {}
    for i, frame_id in enumerate(ids):
        value = np.zeros((h, w), "f")
        weight = np.zeros_like(value)
        conflict = np.zeros_like(weight, dtype=bool)
        owner = np.full((h, w), -1, dtype=np.int32)
        for index, sl, mx, my, opacity in guidance.placements(
            geom, frame_id, upper_only=True
        ):
            if index not in donors:
                continue
            track_id, relief = donors[index]
            matte = cv.remap(guidance.guides[index][1], mx, my, cv.INTER_LINEAR)
            z = cv.remap(relief, mx, my, cv.INTER_LINEAR) / np.maximum(0.01, matte)
            active = (geom.py[sl] < -0.5) & geom.invalid[sl] & (opacity > 0.01)
            conflict[sl] |= active & (weight[sl] > 0.01) & (owner[sl] != track_id)
            take = active & (opacity > weight[sl])
            value[sl][take] = z[take]
            weight[sl][take] = opacity[take]
            owner[sl][take] = track_id
        weight[conflict] = 0
        rows, cols = np.nonzero(weight)
        if not len(rows):
            continue
        for number in np.unique(owner[rows, cols]):
            counts[int(number)] = counts.get(int(number), 0) + 1
        # Keep only the occupied rectangle across the window.
        ys = slice(rows.min(), rows.max() + 1)
        xs = slice(cols.min(), cols.max() + 1)
        band = cv.dilate(weight, cv.getStructuringElement(cv.MORPH_ELLIPSE, (33, 33)))
        band[conflict | ~geom.invalid] = 0
        attn = np.clip(1.65 * band.reshape(h // 32, 32, w // 32, 32).mean((1, 3)), 0, 1)
        layers[i] = (ys, xs, value[ys, xs].copy(), weight[ys, xs].copy(), attn)
    print(
        "MULTI_BODY_DEPTH",
        uid,
        "track_frames",
        json.dumps(counts),
        "seconds",
        round(perf_counter() - tick, 3),
        flush=True,
    )
    return layers


def depth_layers(tmp, uid, frames, geom, model, depth, opts, fps, guidance, ids):
    if not opts.get("body_depth"):
        return {}
    if getattr(guidance, "upper_refs", None):
        return multi_depth(
            uid, guidance, list(ids), geom, depth,
            model=model, fps=fps, input_size=opts["depth_size"],
        )
    layers = make_guide(tmp, uid, frames, geom, model, depth, opts, fps)
    if not layers:
        return {}
    return {
        i: (slice(0, 320), slice(0, 1280), z, w, a)
        for i, (z, w, a) in enumerate(layers)
    }


def apply_depth(image, layer, left, inner):
    ys, xs, z, w, _ = layer
    start = max(xs.start, left)
    stop = min(xs.stop, left + image.shape[1])
    if stop <= start:
        return 0
    src = slice(start - xs.start, stop - xs.start)
    region = image[ys, start - left : stop - left]
    mix = w[:, src]
    active = (mix > 0) & ~inner[ys, start:stop]
    region[active] = (
        np.rint(
            region[active] * (1 - mix[active]) + z[:, src][active] * 255 * mix[active]
        )
        .clip(0, 255)
        .astype("u1")
    )
    return int(active.sum())
