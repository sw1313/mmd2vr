"""Select rear-view references from the same performer without inserting a front face."""

import json
import time

import cv2 as cv
from vr360_decode import GuideCapture
import numpy as np


def orientation(observations):
    votes = []
    for t, box, o in observations:
        p, c = o.points, o.confidence
        for i, weight in ((11, 1.0), (5, 0.45)):
            gap = (p[i, 0] - p[i + 1, 0]) / max(box[2], 1)
            if abs(gap) < 0.09 or c[i : i + 2].min() < 0.16:
                continue
            votes.append(
                (t, -np.sign(gap), weight * min(float(c[i : i + 2].min()), 0.7))
            )
    if len(set(x[0] for x in votes)) < 2:
        return 0.0
    return sum(z * w for t, z, w in votes) / sum(w for t, z, w in votes)


def descriptor(d, pl, det):
    t, im, m, _, boxes = d
    if len(boxes) != 1:
        return
    o = pl.observe(0, im, boxes[0], det)
    p, c = o.points, o.confidence
    f = float(c[23:91].mean())
    if f > 0.50 or np.min(c[[5, 6, 11, 12]]) < 0.19:
        return
    sx, sy = p[5:7].mean(0)
    hx, hy = p[11:13].mean(0)
    h = hy - sy
    if h < 31 or sy - h * 0.50 < 0 or sy > 260:
        return
    if (p[5, 0] - p[6, 0]) > 0.16 * h or (p[11, 0] - p[12, 0]) > 0.16 * h:
        return
    y, x = np.ogrid[:360, :640]
    yy = (y - sy) / h
    center = sx + (hx - sx) * np.clip(yy, 0, 1)
    fg = m > 126

    # Separate hair, upper torso and waist so a similarly colored backdrop cannot win.
    def patch(lo, hi, width):
        b = (yy >= lo) & (yy < hi) & (np.abs(x - center) < width * h) & fg
        if b.sum() < 70:
            return None
        hist = cv.calcHist(
            [cv.cvtColor(im, cv.COLOR_BGR2LAB)],
            [0, 1, 2],
            b.astype("u1"),
            [9, 8, 8],
            [0, 256, 0, 256, 0, 256],
        )
        return np.sqrt(hist / hist.sum())

    parts = [
        patch(-0.78, -0.19, 0.32),
        patch(0.03, 0.55, 0.38),
        patch(0.61, 1.26, 0.48),
    ]
    if any(a is None for a in parts):
        return
    head = im[
        max(0, int(sy - 0.84 * h)) : int(sy),
        max(0, int(sx - 0.39 * h)) : int(sx + 0.39 * h),
    ]
    if not head.size:
        return
    sharp = float(
        cv.Laplacian(
            cv.resize(cv.cvtColor(head, cv.COLOR_BGR2GRAY), (52, 52)), cv.CV_32F
        ).var()
    )
    return dict(
        t=t,
        f=f,
        parts=parts,
        center=float(sx),
        y=float(sy),
        h=float(h),
        sharp=sharp,
        tilt=float((sx - hx) / h),
    )


def similar(a, b):
    z = np.array([(u * v).sum() for u, v in zip(a["parts"], b["parts"])])
    return float(z @ [0.45, 0.27, 0.28]), float(z.min())


def make(folder, shot, src, rate, offset, samples, donor, pl, det, seg, find):
    start = time.perf_counter()
    raw = [v for item in samples if (v := descriptor(item, pl, det)) is not None]
    key = next((v for v in raw if v["t"] == donor[0]), None)
    if key is None:
        return False
    valid = []
    for r in raw:
        score, minimum = similar(r, key)
        if minimum < 0.41 or score < 0.62:
            continue
        support = np.median([similar(r, t)[0] for t in raw])
        r["quality"] = float(
            0.38 * score
            + 0.4 * support
            + 0.14 * min(1, r["sharp"] / 600)
            - 0.16 * r["f"]
            - 0.08 * abs(r["tilt"])
        )
        valid.append(r)
    if len(valid) < 3:
        return False
    chosen = [key]
    for _ in range(min(3, len(valid) - 1)):

        def utility(z):
            div = min(
                abs(z["tilt"] - e["tilt"]) + 0.22 * min(1, abs(z["t"] - e["t"]))
                for e in chosen
            )
            return z["quality"] + 0.16 * min(0.8, div)

        chosen.append(
            max(
                [e for e in valid if all(e["t"] != u["t"] for u in chosen)], key=utility
            )
        )
    if len(chosen) < 4:
        chosen.append(key)
    sheet = np.full((1024, 1536, 3), 255, "u1")
    cap = GuideCapture(src)
    picked = {}
    # Keep the neck and shoulders with the hair, without a synthetic or front-facing face.
    try:
        for a, name, area in zip(
            chosen,
            ["head_and_shoulders", "rear1", "rear2", "rear3"],
            [
                (0, 4, 448, 1020),
                (448, 12, 816, 1012),
                (816, 12, 1152, 1012),
                (1152, 12, 1536, 1012),
            ],
        ):
            frame = round((a["t"] + offset) * rate)
            cap.set(cv.CAP_PROP_POS_FRAMES, frame)
            ok, im = cap.read()
            if not ok:
                return False
            mask, (x, y, w, h) = find(seg, im)
            if name == "head_and_shoulders":
                sx, sy, H = a["center"], a["y"], a["h"]
                rx, ry = im.shape[1] / 640, im.shape[0] / 360
                x = max(0, int((sx - 0.72 * H) * rx))
                y = max(0, int((sy - 1.32 * H) * ry))
                w = int(1.44 * H * rx)
                h = int((sy + 0.57 * H) * ry) - y
            if min(w, h, im.shape[0] - y, im.shape[1] - x) < 12:
                return False
            rgb = im[y : y + h, x : x + w]
            a0 = mask[y : y + h, x : x + w]
            x0, y0, x1, y1 = area
            s = min((x1 - x0) / rgb.shape[1], (y1 - y0) / rgb.shape[0])
            nw, nh = round(s * rgb.shape[1]), round(s * rgb.shape[0])
            rgb = cv.resize(rgb, (nw, nh), interpolation=cv.INTER_LANCZOS4)
            alpha = np.clip((cv.resize(a0.astype("f"), (nw, nh)) - 0.21) / 0.62, 0, 1)[
                ..., None
            ]
            x0 += (x1 - x0 - nw) // 2
            y0 += (y1 - y0 - nh) // 2
            sheet[y0 : y0 + nh, x0 : x0 + nw] = np.rint(
                rgb * alpha + 255 * (1 - alpha)
            ).astype("u1")
            picked[name] = frame
    finally:
        cap.release()
    if not cv.imwrite(str(folder / f"sheet-{shot}.png"), sheet):
        raise RuntimeError("sheet write failed")
    (folder / f"rear-{shot}").touch()
    print(
        "SHEET_FRAMES",
        json.dumps(picked),
        round(time.perf_counter() - start, 3),
        flush=True,
    )
    return True
