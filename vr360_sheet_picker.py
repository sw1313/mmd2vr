"""Find a missing upper body in the opening and build one four-view plate per identity."""

import json
import math
import subprocess as sp
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

import vr360_backdrop as bg
import vr360_rear as rear
from vr360_portrait import Planner
from vr360_union import People
from vr360_decode import GuideCapture


def biggest(m):
    n, labels, stats, _ = cv.connectedComponentsWithStats((m > 0.42).astype("uint8"))
    if n < 2:
        return np.zeros_like(m)
    inds = np.argsort(-stats[1:, 4]) + 1
    a = inds[0]
    return m * (cv.dilate((labels == a).astype("uint8"), np.ones((9, 9), "uint8")) > 0)


def find(seg, im):
    m = seg(im)
    mask = biggest(m)
    x, y, w, h = cv.boundingRect((mask > 0.42).astype("uint8"))
    return mask, (x, y, w, h)


def cues(im):
    # Background-independent normalized gradient and chroma channels
    b, g, r = cv.split(cv.GaussianBlur(im.astype("f"), (3, 3), 0))
    l = 0.299 * r + 0.587 * g + 0.114 * b
    d = l - cv.GaussianBlur(l, (11, 11), 2.1)
    return np.stack(
        [
            np.clip((r - g) / 38, -1, 1),
            np.clip((b - g) / 38, -1, 1),
            np.tanh((l - 100) / 65) * 0.84,
            np.tanh(d / 22) * 0.95,
        ],
        axis=-1,
    ).astype("f")


def corr(a, b):
    return cv.matchTemplate(
        np.ascontiguousarray(a), np.ascontiguousarray(b), cv.TM_CCORR
    )


def match(t, d):
    im, mask = d[1:3]
    x, y, w, h = d[3]
    F = cues(cv.resize(im, (160, 90), interpolation=cv.INTER_AREA))
    m = cv.resize(mask.astype("f") / 255, (160, 90), interpolation=cv.INTER_AREA)
    m = m * (m > 0.48)
    mf = F * m[:, :, None]
    amp = (mf * F).sum(-1)
    best = (-1,)
    for scale in np.geomspace(1.25, 5.8, 17):
        sw, sh = round(160 / scale), round(90 / scale)
        obs = cues(cv.resize(t[1], (sw, sh), interpolation=cv.INTER_AREA))
        weight = np.ones((sh, sw), "f")
        weight[: sh // 3] *= 1.65
        area = corr(m, weight)
        dot = corr(mf, obs * weight[:, :, None])
        mag1 = corr(amp, weight)
        mag2 = corr(m, (obs**2).sum(-1) * weight)
        # penalize matches with a single generic dark patch. Require the salient features of the query too.
        color = np.clip(np.sum(obs[:, :, :2] ** 2, axis=-1), 0, 1)
        lum = np.clip(obs[:, :, 2] - 0.22, 0, 1)
        q = (0.12 + color + lum) * weight
        recall = corr(m, q) / q.sum()
        sat = ((F[:, :, 0] ** 2 + F[:, :, 1] ** 2) > 0.20).astype("f")
        bright = (F[:, :, 2] > 0.6).astype("f")
        hit = corr(m * sat, np.clip(color * weight, 0, 1))
        peak = corr(m * bright, lum * weight)
        f1 = 2 * hit / (corr(m * sat, weight) + np.sum(color * weight) + 0.5)
        f2 = 2 * peak / (corr(m * bright, weight) * 0.6 + np.sum(lum * weight) + 0.5)
        sim = (2 * dot) / (np.maximum(mag1 + mag2, 0) + 0.10 * area + 1.0)
        coverage = area / (sw * sh)
        yy, xx = np.indices(dot.shape)
        along = (4 * yy - y) / h
        mid = (xx + sw * 0.5) * 4
        valid = (
            (along > 0.18)
            & (along < 0.735)
            & (coverage > 0.155)
            & (np.abs(mid - (x + 0.5 * w)) < sw * 1.55 + w * 0.2)
        )
        valid &= (
            corr(m, weight[: max(1, sh // 8)])[: area.shape[0]]
            > sw * max(1, sh // 8) * 0.14
        )
        if h + y >= 352:
            valid &= (along < 0.55) & (sh * 4 > 0.26 * h)
        if t[4][0][1] + t[4][0][3] < 350:
            valid &= abs((yy + sh) * 4 - (y + h)) < sh * 0.85
        # require enough structure in common, and don't lose the top of the character
        obj = (
            0.65 * sim
            + 0.09 * np.minimum(recall, 0.65)
            + 0.13 * f1
            + 0.13 * f2
            - 0.018 * np.abs(mid - (x + 0.5 * w)) / sw
        )
        obj -= 0.026 * np.abs(np.log(scale / 2.25)) + 0.035 * np.abs(along - 0.38)
        obj[~valid] = -2
        _, score, _, (a, b) = cv.minMaxLoc(obj)
        if score > best[0]:
            best = score, float(scale), a * 4, b * 4, float(coverage[b, a])
    return best


def donor(d):
    x, y, w, h = d[3]
    return y >= 5 and h > 150 and w < 540 and w > 55 and len(d[4]) <= 1


def analyze(samples, edges, fps, person, pl, rear_shots, body_folder=None):
    matches = {}
    for shot, (l, r) in enumerate(zip(edges, edges[1:])):
        q = [t for t in samples if l <= t[0] * fps < r]
        crops = [
            t
            for t in q
            if len(t[4]) == 1 and t[4][0][1] < 6 and t[4][0][2] > 180 and not donor(t)
        ]
        if not crops or len(crops) < 0.6 * len(q):
            continue
        targets = [
            crops[i]
            for i in np.unique(
                np.rint(np.linspace(0, len(crops) - 1, min(6, len(crops)))).astype(int)
            )
        ]
        seen = []
        poses = []
        for t in targets:
            o = pl.observe(0, t[1], t[4][0], person)
            poses.append((t[0], t[4][0], o))
            a = o.points[23:91]
            ok = np.all((a >= 0) & (a < [640, 360]), 1)
            seen.append(float(np.mean(o.confidence[23:91] * ok)))
        if max(seen) > 0.38:
            print("XSHOT visible head, skip", shot, round(max(seen), 3), flush=True)
            continue
        donors = [d for d in samples if donor(d) and not l <= d[0] * fps < r]
        if not donors:
            continue
        ranked = []
        for d in donors:
            pairs = []
            for t in targets:
                m = match(t, d)
                if m[0] > 0:
                    pairs.append(
                        (m[0] - 0.022 * math.log1p(abs(t[0] - d[0])), t[0], *m[1:])
                    )
            if len(pairs) < math.ceil(len(targets) * 0.7):
                continue
            score = np.median([p[0] for p in pairs])
            ranked.append((float(score), d[0], pairs))
        if not ranked:
            continue
        score, ts, pairs = max(ranked)
        if score < 0.48:
            print("XSHOT weak, skip", shot, round(score, 3), flush=True)
            continue
        d = next(d for d in donors if d[0] == ts)
        good = [p for p in pairs if p[0] > max(0.445, score - 0.075)]
        # Use one figure and one scale per cut. Stabilize translation near the seam.
        k = float(np.median([p[2] for p in good]))
        centers = np.array([p[3] + 320 / p[2] for p in good])
        y = float(np.median([p[4] for p in good]))
        x = float(np.median(centers) - 320 / k)
        headroom = (y - d[3][1]) * k
        if not (45 < headroom < 780):
            continue
        # Ensure the reference actually intersects the crop at the top edge.
        near = d[2][
            max(0, round(y) - 5) : round(y) + 5, max(0, round(x)) : round(x + 640 / k)
        ]
        if near.size == 0 or np.mean(near > 127) < 0.18:
            continue
        print(
            "XSHOT_MATCH",
            json.dumps(
                dict(
                    shot=shot,
                    interval=[l, r],
                    donor=ts,
                    score=round(score, 4),
                    support=len(good),
                    candidates=len(donors),
                    pose=round(max(seen), 3),
                    scale=round(k, 3),
                    offset=[round(x), round(y)],
                    projected_h=round(headroom),
                )
            ),
            flush=True,
        )
        matches[shot] = d
        if body_folder is not None:
            from vr360_body import store_match
            store_match(body_folder, shot, d, pl, person, x, y, k, poses, l, fps)
        if rear_shots is not None:
            score = rear.orientation(poses)
            print("DIRECTION_VOTE", shot, round(float(score), 3), flush=True)
            if score > 0.64:
                rear_shots.add(shot)
    return matches


def collect(src, end, offset, person):
    vf = "fps=2,select='lt(n,25)+gte(n,25)*not(mod(n,3))',scale=640:360:flags=area"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "4",
        "-ss",
        str(offset),
        "-i",
        str(src),
        "-t",
        str(end),
        "-an",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]
    with sp.Popen(cmd, stdout=sp.PIPE) as proc:
        items = []
        for n in range(10000):
            if n >= 25 and n % 3:
                continue
            raw = proc.stdout.read(640 * 360 * 3)
            if not raw:
                break
            im = np.frombuffer(raw, np.uint8).reshape((360, 640, 3))
            items.append((n * 0.5 + 0.25, im, person.boxes(im, 0.307)))
        if proc.wait():
            raise RuntimeError("opening decode failed")
    return items


def attrs(d, p, det):
    t, im, m, (x, y, w, h), boxes = d
    if len(boxes) != 1:
        return
    o = p.observe(0, im, boxes[0], det)
    a = o.points[23:91]
    conf = o.confidence[23:91]
    ok = np.all((a >= 0) & (a < [640, 360]), 1)
    if np.mean(conf * ok) < 0.2:
        return
    l, r = a[36:42].mean(0), a[42:48].mean(0)
    eye = (l + r) * 0.5
    dist = np.linalg.norm(r - l)
    if dist < 2:
        return
    front = abs(np.linalg.norm(a[30] - l) - np.linalg.norm(a[30] - r)) / dist
    roll = abs(r[1] - l[1]) / dist
    cx, cy = eye
    chin = a[8, 1] - cy
    radius = max(2.25 * dist, 1.5 * chin)
    start = cy - radius * 0.84
    jaw = cy + chin

    def hist(lo, hi):
        mask = (
            (m > 140)
            & (np.arange(360)[:, None] >= lo)
            & (np.arange(360)[:, None] < hi)
            & (abs(np.arange(640)[None, :] - cx) < radius)
        )
        if mask.sum() < 30:
            return
        lab = cv.cvtColor(im, cv.COLOR_BGR2LAB)
        z = cv.calcHist(
            [lab], [0, 1, 2], mask.astype("uint8"), [12, 8, 8], [0, 256, 0, 256, 0, 256]
        )
        return np.sqrt(z / z.sum())

    unit = max(dist, chin * 0.61)
    hair = hist(max(y, cy - 1.62 * unit), cy - 0.27 * unit)
    shirt = hist(jaw + 0.36 * unit, jaw + 3.4 * unit)
    if hair is None or shirt is None:
        return

    def eye_gap(k):
        return float(
            np.linalg.norm(a[k + 1] + a[k + 2] - a[k + 4] - a[k + 5]) / (2 * dist)
        )

    return dict(
        t=t,
        openness=min(eye_gap(36), eye_gap(42)),
        h=hair,
        s=shirt,
        front=float(front),
        roll=float(roll),
        d=float(dist),
        quality=float(np.mean(conf * ok)),
        box=[
            float(cx - radius),
            float(start),
            float(radius * 2),
            float(radius * 2 * 640 / 768),
        ],
    )


def select(ds, matches, fps, src, offset, person, p):
    results = {}
    items = [a for d in ds if (a := attrs(d, p, person)) is not None]
    for shot, matched in matches.items():
        t, donor = matched[:2]

        def likeness(d, donor=donor, matched=matched):
            arrays = []
            for im, m in [(d[1], d[2]), (donor, matched[2])]:
                x, y, w, h = cv.boundingRect((m > 110).astype("uint8"))
                if w * h == 0:
                    return 0.0
                r = cv.resize(
                    (im * (m[..., None] > 110))[y : y + h, x : x + w],
                    (36, 96),
                    interpolation=cv.INTER_AREA,
                ).astype("f")
                arrays.append(r)
            a, c = arrays
            return float(2 * np.sum(a * c) / (np.sum(a * a + c * c) + 1))

        visual = {d[0]: likeness(d) for d in ds if len(d[4]) == 1}
        anchors = [
            i
            for i in items
            if visual[i["t"]] > 0.75
            and i["box"][2] < 0.6 * next(z[3][3] for z in ds if z[0] == t)
        ]
        if not anchors:
            continue
        templ = max(anchors, key=lambda i: i["quality"] + 0.2 * visual[i["t"]])
        print("AUTO_GROUP", shot, t, templ["t"], visual[templ["t"]])
        rows = []
        for a in items:
            hair = float((a["h"] * templ["h"]).sum())
            cloth = float((a["s"] * templ["s"]).sum())
            k = {m: v for m, v in a.items() if m not in ("s", "h")}
            x, y, w, h = k["box"]
            skin = 0.58 * hair + 0.42 * cloth
            score = (
                skin
                + 0.75 * k["openness"]
                + 0.21 * min(1, k["d"] / 30)
                + 0.23 * k["quality"]
                - 0.42 * k["front"]
                - 0.2 * k["roll"]
            )
            info = dict(**k, hair=hair, cloth=cloth, score=score)
            if (
                min(x, y, 640 - x - w, 360 - y - h) >= 0
                and k["front"] < 0.29
                and k["roll"] < 0.33
                and k["d"] > 9
                and min(hair, cloth) > 0.35
                and skin > 0.55
            ):
                rows.append(info)
        if not rows:
            continue
        j = max(rows, key=lambda i: i["score"])
        im = next(d[1] for d in ds if d[0] == j["t"])
        cap = GuideCapture(src)
        n = round((offset + j["t"]) * fps)
        first = max(0, n - 2)
        cap.set(1, first)
        frames = [frame for _ in range(5) if (frame := cap.read()[1]) is not None]
        cap.release()
        if not frames:
            continue
        i = int(
            np.argmin(
                [
                    cv.norm(
                        cv.resize(f, (640, 360), interpolation=cv.INTER_AREA),
                        im,
                        cv.NORM_L1,
                    )
                    for f in frames
                ]
            )
        )
        j["source_frame"] = first + i
        results[shot] = j
    return results


def add_face(im, box, frame, pl, person, faces):
    x, y, w, h = box
    if h < 190 or w < 74:
        return
    o = pl.observe(frame, im, box, person)
    pts = o.points[23:91]
    conf = o.confidence[23:91]
    good = np.all((pts >= 0) & (pts < [640, 360]), 1)
    if (conf * good).mean() < 0.60:
        return
    le, re = pts[36:42].mean(0), pts[42:48].mean(0)
    dist = float(np.linalg.norm(le - re))
    cx, cy = (le + re) * 0.5
    if dist < 11 or dist > 70:
        return
    yaw = abs(np.linalg.norm(pts[30] - le) - np.linalg.norm(pts[30] - re)) / dist
    tilt = abs(le[1] - re[1]) / dist
    if (
        yaw > 0.31
        or tilt > 0.28
        or cy < 1.52 * dist
        or cy + 3 * dist > 360
        or min(cx, 640 - cx) < 2.5 * dist
    ):
        return

    def aperture(j):
        return np.linalg.norm(pts[j + 1] + pts[j + 2] - pts[j + 4] - pts[j + 5]) / max(
            1.0, 2 * np.linalg.norm(pts[j] - pts[j + 3])
        )

    eye = min(aperture(36), aperture(42))
    mouth = np.linalg.norm(pts[62] - pts[66]) / dist
    face = im[
        round(cy - 0.57 * dist) : round(cy + 0.65 * dist),
        round(cx - 1.15 * dist) : round(cx + 1.15 * dist),
    ]
    if not face.size:
        return
    sharp = cv.Laplacian(
        cv.resize(cv.cvtColor(face, cv.COLOR_BGR2GRAY), (48, 24)), cv.CV_32F
    ).var()
    # Clear eyes, small mouth opening, visible crown, front view. Ignore landmark outliers.
    q = (
        1.8 * min(0.46, eye)
        - 0.70 * min(0.36, mouth)
        - 0.62 * yaw
        - 0.42 * tilt
        + 0.32 * min(1.0, dist / 28)
        + 0.13 * min(1.0, sharp / 1450)
        + 0.12 * conf.mean()
        + 0.12 * min(1.0, (cy / dist - 1.5))
    )
    faces.append(
        (
            float(q),
            int(frame),
            im,
            float(cx),
            float(cy),
            dist,
            float(pts[8, 1]),
            float(eye),
            float(mouth),
        )
    )


def scan(src, first, count, stride, fps, person, pl, seg, faces):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-threads",
        "4",
        "-ss",
        str(first / fps),
        "-i",
        str(src),
        "-an",
        "-frames:v",
        str(count),
        "-vf",
        f"select=not(mod(n\\,{stride})),scale=640:360:flags=area",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]
    out = []
    with sp.Popen(cmd, stdout=sp.PIPE) as proc:
        for n in range(count):
            data = proc.stdout.read(640 * 360 * 3)
            if not data:
                break
            im = np.frombuffer(data, "u1").reshape(360, 640, 3)
            boxes = person.boxes(im, 0.306)
            if len(boxes) != 1:
                continue
            x, y, w, h = boxes[0]
            add_face(im, boxes[0], first + n * stride, pl, person, faces)
            if h < 125 or y + h > 358 or y < 1:
                continue
            m, (a, c, sw, sh) = find(seg, im)
            if (
                sh < 140
                or c < 2
                or c + sh >= 359
                or sw >= 500
                or a < 2
                or a + sw >= 639
            ):
                continue
            o = pl.observe(first + n * stride, im, boxes[0], person)
            p = np.column_stack([o.points, o.confidence])
            out.append(
                (
                    int(first + n * stride),
                    im,
                    np.uint8(m * 255),
                    p,
                    np.array([a, c, sw, sh]),
                )
            )
        if proc.wait():
            raise RuntimeError("plate decode failed")
    return out


def hist(im, m):
    lab = cv.cvtColor(im, cv.COLOR_BGR2LAB)
    z = cv.calcHist(
        [lab], [0, 1, 2], m.astype("uint8"), [10, 8, 8], [0, 256, 0, 256, 0, 256]
    )
    return np.sqrt(z / max(1, z.sum()))


def choose(samples, src, shot, seg, faces, body_folder=None):
    t0 = time.perf_counter()
    cap = GuideCapture(src)
    cap.set(1, shot["source_frame"])
    ok, key = cap.read()
    if not ok:
        cap.release()
        return None
    keymini = cv.resize(key, (640, 360), interpolation=cv.INTER_AREA)
    mask, _ = find(seg, keymini)
    l, top, rw, rh = shot["box"]
    d = shot["d"]
    cx = l + 0.5 * rw
    y, x = np.ogrid[:360, :640]
    hair = hist(keymini, (mask > 0.5) & (abs(x - cx) < 2 * d) & (y < top + rh * 0.73))
    cloth = hist(
        keymini,
        (mask > 0.5)
        & (abs(x - cx) < 3.4 * d)
        & (y >= top + rh)
        & (y < top + rh + d * 8),
    )

    def accents(im, keep):
        hsv = cv.cvtColor(im, cv.COLOR_BGR2HSV)
        sel = (hsv[:, :, 1] > 145) & (hsv[:, :, 2] > 104) & keep
        hues = np.bincount(
            ((hsv[:, :, 0][sel].astype(int) + 5) % 180) // 10, minlength=18
        )
        return hues / max(1, keep.sum())

    palette = accents(
        keymini,
        (mask > 0.5)
        & (abs(x - cx) < 3 * d)
        & (y >= top + rh + 1.6 * d)
        & (y < top + rh + 4.1 * d),
    )
    rim = keymini[
        round(top + rh) : round(top + rh + 0.95 * d), round(cx - d) : round(cx + d)
    ]
    neck_dark = (rim.max(2) < 92).mean()
    face_rank = []
    for fs, fid, img, fx, fy, fd, chin, eye_open, mouth_open in sorted(
        faces, key=lambda a: a[0], reverse=True
    )[:30]:
        a = hist(
            img,
            (abs(x - fx) < 1.48 * fd) & (y >= fy - 1.6 * fd) & (y <= fy - 0.23 * fd),
        )
        b = hist(img, (abs(x - fx) < 2.3 * fd) & (y > chin) & (y < chin + 3.4 * fd))
        hair_sim = float((a * hair).sum())
        cloth_sim = float((b * cloth).sum())
        collar = img[
            round(chin) : round(chin + 0.87 * fd), round(fx - fd) : round(fx + fd)
        ]
        if not collar.size:
            continue
        neck_delta = abs(float((collar.max(2) < 92).mean()) - neck_dark)
        garment = accents(
            img,
            (abs(x - fx) < 2.95 * fd) & (y > chin + 1.6 * fd) & (y < chin + 4.1 * fd),
        )
        sim = np.minimum(garment, palette).sum() / max(0.001, palette.sum())
        if (
            hair_sim < 0.46
            or cloth_sim < 0.39
            or neck_delta > 0.35
            or (palette.sum() > 0.04 and sim < 0.44)
        ):
            continue
        q = fs + 0.28 * hair_sim + 0.28 * cloth_sim - 0.24 * neck_delta + 0.12 * sim
        face_rank.append((float(q), fid, fx, fy, fd, eye_open, mouth_open))
    if len(face_rank) > 1:
        # Target an expression supported by several matching frames, rather than an isolated high score.
        med = np.median(np.asarray([row[-2:] for row in face_rank]), axis=0)
        face_rank = [
            (
                row[0] - 0.52 * abs(row[-2] - med[0]) - 0.78 * abs(row[-1] - med[1]),
                *row[1:],
            )
            for row in face_rank
        ]
    groups = {"front": [], "side": [], "back": []}
    identities = []
    for ix, (i, im, m, p, box) in enumerate(samples):
        a, c, w, h = box
        sh = p[5:7, :2].mean(0)
        hip = p[11:13, :2].mean(0)
        feet = p[15:17, :2].mean(0)
        eye = p[0, :2]
        H = feet[1] - eye[1]
        if H < 0.62 * h or p[[5, 6, 11, 12, 15, 16], 2].min() < 0.3:
            continue
        shoulder = (p[5, 0] - p[6, 0]) / H
        pelvis = (p[11, 0] - p[12, 0]) / H
        score = p[23:91, 2].mean()
        soft = m > 110
        hairmatch = (
            hair * hist(im, soft & (y < sh[1]) & (abs(x - eye[0]) < 0.14 * H))
        ).sum()
        clothes = (
            cloth
            * hist(
                im, soft & (y >= sh[1]) & (y < hip[1]) & (abs(x - hip[0]) < 0.20 * H)
            )
        ).sum()
        if hairmatch < 0.32 or clothes < 0.28:
            continue
        identities.append(ix)
        # Penalize foreshortening, cut-offs, occluded body and off-axis poses.
        erect = (
            abs(sh[0] - hip[0]) / H
            + abs(hip[0] - feet[0]) / H
            + abs(p[15, 1] - p[16, 1]) / H
        )
        high = max(0, (sh[1] - min(p[9, 1], p[10, 1])) / H)
        legs = np.ptp(p[15:17, 0]) / H
        quality = (
            0.42 * clothes
            + 0.23 * hairmatch
            + 0.2 * h / 360
            - 0.6 * erect
            - 0.68 * high
            - 0.27 * max(w / h - 0.38, 0)
            - 0.2 * max(0, legs - 0.28)
        )
        quality -= 0.10 * np.log1p(abs(i - shot["source_frame"]) / 300)
        if shoulder > 0.115 and pelvis > 0.08 and score > 0.53:
            garment = accents(
                im,
                soft
                & (abs(x - sh[0]) < 0.6 * shoulder * H)
                & (y > sh[1])
                & (y < sh[1] + 0.48 * (hip[1] - sh[1])),
            )
            same = np.minimum(garment, palette).sum() / max(0.001, palette.sum())
            if palette.sum() > 0.04 and same < 0.45:
                continue
            chin = int(p[31, 1])
            neck = round(0.65 * p[31, 0] + 0.35 * sh[0])
            dw = max(3, round(0.04 * H))
            collar = im[chin : chin + round(1.3 * dw), neck - dw : neck + dw]
            if not collar.size or abs((collar.max(2) < 92).mean() - neck_dark) > 0.28:
                continue
            if min(p[9:11, 2]) < 0.22:
                continue
            close_weight = 1 / (1 + abs(i - shot["source_frame"]) / 900)
            quality += (
                0.48 * close_weight
                + 0.23 * min(p[9:11, 2])
                + 0.28 * same
                - 0.65 * abs(p[13, 1] - p[14, 1]) / H
                - 0.45 * max(0, hip[1] - min(p[9, 1], p[10, 1])) / H
            )
            quality -= 0.40 * abs(p[15, 0] - p[16, 0]) / H
            # Reject foreshortening, side lean and hands occluding the belt.
            foot_gap = abs(p[15, 1] - p[16, 1]) / H
            knee_gap = abs(p[13, 1] - p[14, 1]) / H
            tilt = abs(sh[0] - hip[0]) / H
            reach = abs(p[5, 1] - p[6, 1]) / H
            wrist = p[9:11, :2]
            crossing = (
                (abs(wrist[:, 0] - hip[0]) < 0.6 * shoulder * H)
                & (abs(wrist[:, 1] - hip[1]) < 0.13 * H)
            ).sum()
            quality -= (
                2.15 * foot_gap
                + 1.3 * knee_gap
                + 1.5 * tilt
                + 0.60 * reach
                + 0.15 * crossing
            )
            quality += (
                0.17 * min(1.0, clothes / 0.80) + 0.15 * min(0.22, shoulder) * 4.5
            )
            kind = "front"
            quality += (
                0.31 * score
                - 0.26 * abs(p[5, 1] - p[6, 1]) / H
                - 0.35 * abs(eye[0] - sh[0]) / H
            )
        elif shoulder < -0.09 and pelvis < -0.055 and score < 0.61:
            kind = "back"
            quality += 0.5 * abs(shoulder) - 0.95 * abs(sh[0] - hip[0]) / H
        elif abs(shoulder) < 0.13 and abs(pelvis) < 0.11:
            kind = "side"
            quality -= 0.4 * abs(shoulder) + 0.2 * abs(pelvis)
        else:
            continue
        groups[kind].append(
            (
                round(float(quality), 4),
                ix,
                int(i),
                round(float(hairmatch), 2),
                round(float(clothes), 2),
            )
        )
    if not all(groups.values()):
        cap.release()
        return None
    # Off-white padding is not a target frame. The VAE only receives the white four-panel reference.
    sheet = np.full((1024, 1536, 3), 255, np.uint8)
    picks = {}

    def put(rgb, alpha, region):
        x0, y0, x1, y1 = region
        H, W = rgb.shape[:2]
        s = min((x1 - x0) / W, (y1 - y0) / H)
        cw, ch = round(W * s), round(H * s)
        out = cv.resize(rgb, (cw, ch), interpolation=cv.INTER_LANCZOS4)
        al = np.clip((cv.resize(alpha.astype("f"), (cw, ch)) - 0.21) / 0.62, 0, 1)[
            ..., None
        ]
        y0 += (y1 - y0 - ch) // 2
        x0 += (x1 - x0 - cw) // 2
        sheet[y0 : y0 + ch, x0 : x0 + cw] = np.uint8(np.rint(out * al + 255 * (1 - al)))

    def native(frame):
        cap.set(1, frame)
        ok, im = cap.read()
        if not ok:
            raise RuntimeError("reference frame unavailable")
        m, box = find(seg, im)
        return im, m, box

    face_frame = shot["source_frame"]
    if face_rank:
        _, ff, fx, fy, fd, _, _ = max(face_rank)
        candidate, _, _ = native(ff)
        key = candidate
        face_frame = ff
        cx, d = fx, fd
        top = fy - 1.98 * fd
        rh = 3.8 * fd
    facem, _ = find(seg, key)
    ax, ay = key.shape[1] / 640, key.shape[0] / 360
    xa, xb = [round(v * ax) for v in (max(0, cx - 2.72 * d), min(640, cx + 2.72 * d))]
    ya, yb = (
        round(max(0, top - 0.65 * d) * ay),
        round(min(360, top + rh + 2.8 * d) * ay),
    )
    put(key[ya:yb, xa:xb], facem[ya:yb, xa:xb], (0, 4, 448, 1020))
    picks["face"] = face_frame
    for kind, rect in zip(
        groups, [(448, 12, 816, 1012), (816, 12, 1152, 1012), (1152, 12, 1536, 1012)]
    ):
        for _, idx, frame, *q in sorted(groups[kind], reverse=True):
            im, m, box = native(frame)
            xx, yy, w, h = box
            if h < im.shape[0] * 0.35:
                continue
            put(im[yy : yy + h, xx : xx + w], m[yy : yy + h, xx : xx + w], rect)
            picks[kind] = frame
            break
    cap.release()
    if len(picks) != 4:
        return None
    if body_folder is not None:
        from vr360_body import store_body
        store_body(body_folder, shot["source_frame"], samples, identities, picks)
    print(
        "SHEET_FRAMES",
        json.dumps(picks),
        round(time.perf_counter() - t0, 3),
        flush=True,
    )
    return sheet


def run(folder, src, edges, rate, offset, det, gpu, rear_reference=True, body_depth=False):
    cv.setNumThreads(2)
    person = People(det / "person.onnx", gpu)
    pl = Planner(det / "dwpose.onnx", None, 0, None, rate)
    frames = collect(src, edges[-1] / rate + 8, offset, person)
    # Rule out non-candidates before loading the matte network or running pose.
    if not any(
        t * rate < edges[-1]
        and len(boxes) == 1
        and boxes[0][1] < 6
        and boxes[0][2] > 180
        for t, _, boxes in frames
    ):
        return
    seg = bg.actor_fn(det, gpu)
    samples = []
    for t, image, boxes in frames:
        mask, rect = find(seg, image)
        samples.append((t, image, np.uint8(np.clip(mask * 255, 0, 255)), rect, boxes))
    del frames
    rear_shots = set() if rear_reference else None
    body_folder = folder if body_depth else None
    matches = analyze(samples, edges, rate, person, pl, rear_shots, body_folder)
    if not matches:
        return
    cap = cv.VideoCapture(str(src))
    fps = cap.get(cv.CAP_PROP_FPS) or rate
    length = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    cap.release()
    for shot in sorted(rear_shots or ()):
        donor = matches.pop(shot)
        # A confirmed rear view must never silently fall back to a face plate.
        if not rear.make(
            folder, shot, src, fps, offset, samples, donor, pl, person, seg, find
        ):
            print("背向参考不足，跳过", shot, flush=True)
    if not matches:
        return
    refs = select(samples, matches, fps, src, offset, person, pl)
    if not refs:
        return
    started = time.perf_counter()
    pending = {info["source_frame"]: info for info in refs.values()}
    stride = max(1, round(fps / 3))
    count = max(1, round(60 * fps / stride))
    pool = []
    faces = []
    for first in range(0, max(1, length), count * stride):
        pool.extend(scan(src, first, count, stride, fps, person, pl, seg, faces))
        faces = sorted(faces, key=lambda f: f[0], reverse=True)[:30]
        for fid, info in list(pending.items()):
            sheet = choose(pool, src, info, seg, faces, body_folder)
            if sheet is None:
                continue
            for shot, ref in refs.items():
                if ref["source_frame"] == fid:
                    if body_depth and (folder / f"body-{fid}.npz").exists():
                        (folder / f"bodylink-{shot}.txt").write_text(str(fid))
                    if not cv.imwrite(str(folder / f"sheet-{shot}.png"), sheet):
                        raise OSError("Cannot write character sheet")
            del pending[fid]
        if not pending:
            break
        # Bound candidate memory on long videos while retaining earlier views.
        if len(pool) > 240:
            pool = pool[:120] + pool[-120:]
    print(
        "FULL_SHEET_SECONDS",
        time.perf_counter() - started,
        "unmatched",
        len(pending),
        flush=True,
    )


if __name__ == "__main__":
    _, folder, src, edges, rate, offset, det, gpu, rear_enabled, *extra = sys.argv
    run(
        Path(folder),
        Path(src),
        json.loads(edges),
        float(rate),
        float(offset),
        Path(det),
        bool(int(gpu)),
        bool(int(rear_enabled)),
        bool(extra and int(extra[0])),
    )
