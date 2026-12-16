"""Individually tracked body references for multiple dancers. Never write into the source region."""

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import median_filter, gaussian_filter1d
import json
import time
from pathlib import Path
from vr360_portrait import Planner as Base, Guidance as Single
from vr360_backdrop import actor_fn


class Person:
    def __init__(self, box, obs):
        self.box = np.asarray(box)
        self.t = obs.frame_id
        self.im = obs.image
        self.p = obs.points
        self.c = obs.confidence
        x, y, w, h = box
        self.center = np.array([x + w / 2, y + h / 2])
        hsv = cv.cvtColor(
            obs.image[y : y + h, x + w // 4 : x + w - w // 4], cv.COLOR_BGR2HSV
        )
        color = cv.calcHist(
            [hsv], [0, 1, 2], None, [12, 4, 5], [0, 180, 0, 256, 0, 256]
        )
        self.hist = np.sqrt(color / max(1, color.sum()))
        self.nose = self.p[0]
        self.shoulder = self.p[5:7].mean(0)
        self.hip = self.p[11:13].mean(0)
        self.knee = self.p[13:15].mean(0)
        self.ankle = self.p[15:17].mean(0)
        self.torso = self.hip[1] - self.shoulder[1]
        self.face = float(self.c[23:91].mean())
        self.front = self.p[5, 0] > self.p[6, 0]

    def diff(self, b):
        return 1 - float((self.hist * b.hist).sum())


def track(series, rate):
    tracks = []
    for t, row in series:
        active = [q for q in tracks if t - q[-1].t < rate * 0.31]
        taken = set()
        if row and active:
            costs = np.full((len(active), len(row)), 5.0)
            for i, q in enumerate(active):
                a = q[-1]
                delta = (a.center - q[-2].center) * 0.45 if len(q) > 1 else 0
                for j, b in enumerate(row):
                    scale = np.maximum((a.box[2:] + b.box[2:]) * 0.5, 50)
                    gap = (a.center + delta - b.center) / scale
                    ratio = np.abs(np.log(b.box[2:] / a.box[2:]))
                    if abs(gap[0]) > 0.72 or abs(gap[1]) > 0.62 or max(ratio) > 0.75:
                        continue
                    costs[i, j] = (
                        np.linalg.norm(gap) + 0.23 * ratio.sum() + 0.45 * a.diff(b)
                    )
            for i, j in zip(*linear_sum_assignment(costs)):
                score = costs[i, j]
                other = min(
                    np.delete(costs[i], j).min(initial=5),
                    np.delete(costs[:, j], i).min(initial=5),
                )
                if score > 0.86 or other - score < 0.08:
                    continue
                active[i].append(row[j])
                taken.add(j)
        tracks.extend([[b] for j, b in enumerate(row) if j not in taken])
    return tracks


def head_donor(a):
    x, y, w, h = a.box
    if not (
        a.front
        and a.face > 0.25
        and a.c[0] > 0.25
        and a.c[5:7].min() > 0.21
        and visible(a, 11)
        and a.torso >= 48
        and 0.16 * a.torso < a.shoulder[1] - a.nose[1] < 0.96 * a.torso
        and min(a.nose[0], a.im.shape[1] - a.nose[0]) > 0.27 * a.torso
        and a.nose[1] > 0.48 * a.torso
        and abs(a.nose[0] - a.shoulder[0]) < 0.43 * a.torso
    ):
        return 0
    return a.face + 0.26 * min(a.torso / 155, 1) + 0.13 * min(1, y / 42) + 0.12 * a.c[0]


def visible(a, index):
    h, w = a.im.shape[:2]
    pair = a.p[index : index + 2]
    return (
        a.c[index : index + 2].min() > 0.22
        and pair[:, 1].min() > 0.02 * h
        and pair[:, 1].max() < 0.98 * h
        and pair[:, 0].min() > 0
        and pair[:, 0].max() < w
    )


def span(a, index):
    """Mean projected bone length. Discard cropped endpoints and folded limbs."""
    if not (visible(a, index) and visible(a, index + 2)):
        return None
    bones = a.p[index + 2 : index + 4] - a.p[index : index + 2]
    length = np.linalg.norm(bones, axis=1)
    if np.any(bones[:, 1] < 0.65 * length) or min(length) < 0.075 * a.im.shape[0]:
        return None
    return float(np.mean(length))


def proportions(q):
    ratios = [[], []]
    for a in q:
        lengths = [None, span(a, 11), span(a, 13)]
        # Shoulders and hips are not adjacent in the pose layout.
        lengths[0] = a.torso if visible(a, 5) and visible(a, 11) else None
        for j, (u, v) in enumerate(zip(lengths, lengths[1:])):
            if u and v and 0.68 < u / v < 1.48:
                ratios[j].append(u / v)

    # With a partial track, shrink sparse ratios towards neutral proportions.
    def estimate(rows, prior):
        return (
            prior + min(len(rows) / 4, 1) * (np.median(rows) - prior) if rows else prior
        )

    return estimate(ratios[0], 1.08), estimate(ratios[1], 1.02)


def tilt(a):
    return np.arctan2(a.shoulder[0] - a.hip[0], a.torso)


def target(a, ratio):
    if a.box[1] > 9 or a.face > 0.37 or (a.c[0] > 0.4 and a.nose[1] > 25):
        return
    if visible(a, 5) and visible(a, 11) and a.torso > 60 and a.c[5:7].min() > 0.32:
        if a.front:
            return a.shoulder, a.torso, tilt(a)
        return
    thigh = span(a, 11)
    shin = span(a, 13)
    if thigh is not None:
        hip = a.hip
        # A knee cropped by the bottom edge cannot define the projected torso.
        if shin and 0.7 < thigh / shin < 1.4:
            thigh = 0.75 * thigh + 0.25 * shin * ratio[1]
        lean = np.clip((a.hip[0] - a.knee[0]) / thigh, -0.32, 0.32) * 0.45
    elif shin and a.c[15:17].min() > 0.33:
        thigh = shin * ratio[1]
        lean = np.clip((a.knee[0] - a.ankle[0]) / shin, -0.22, 0.22) * 0.35
        hip = a.knee + np.array([lean, -1]) * thigh
    else:
        return
    unit = thigh * ratio[0]
    if unit < 0.12 * a.im.shape[0]:
        return
    return hip + np.array([lean, -1]) * unit, unit, lean


def upper(q, rate):
    donors = [(score, a) for a in q if (score := head_donor(a))]
    if len(donors) < 2:
        return
    ratio = proportions(q)
    samples = []
    for a in q:
        estimate = target(a, ratio)
        if estimate is None:
            continue
        center, unit, angle = estimate
        if center[1] < 0.63 * unit:
            samples.append([a.t, *center, unit, angle])
    if len(samples) < 3:
        return
    t, _, _, size, angle = np.median(samples, axis=0)

    # Pick a steady, similarly scaled torso. Reorient that same reference over time
    # instead of switching identities or copying the donor's arms into the pose.
    def score(item):
        quality, b = item
        return (
            quality
            - 0.7 * abs(tilt(b) - angle)
            - 0.28 * abs(np.log(size / b.torso))
            - 0.06 * abs(t - b.t) / rate
            - 0.25 * abs(b.nose[0] - b.shoulder[0]) / b.torso
        )

    d = max(donors, key=score)[1]
    samples = [
        [*row[:4], np.clip(row[4] - tilt(d), -0.40, 0.40)]
        for row in samples
        if 0.50 <= row[3] / d.torso <= 2.25 and abs(row[0] - d.t) <= rate * 7
    ]
    if len(samples) > 2:
        return d, samples


def foot(q, rate, k):
    # Align a real leg and shoe from the same uninterrupted track on the knee.
    valid = []
    cut = []
    for a in q:
        height = a.im.shape[0]
        hip, knee, ankle = a.p[[11 + k, 13 + k, 15 + k]]
        v = knee - hip
        size = np.linalg.norm(v)
        if size < 45 or v[1] < 0.64 * size or min(a.c[11 + k], a.c[13 + k]) < 0.26:
            continue
        if (
            a.box[1] + a.box[3] < height - 4
            and a.c[15 + k] > 0.43
            and ankle[1] < height - 35
            and ankle[1] > knee[1] + 0.46 * size
        ):
            valid.append((a, size, v / size))
        elif (
            a.box[1] + a.box[3] >= height - 4
            and height - 1.35 * size < knee[1] < height
            and (a.c[15 + k] < 0.45 or ankle[1] > height - 46)
        ):
            cut.append((a, size, v / size))
    if not valid or len(cut) < 3:
        return
    targets = []
    for d, sz, vec in valid:
        samples = []
        for a, size, v in cut:
            if (
                abs(d.t - a.t) > rate * 2.5
                or not 0.58 < size / sz < 1.95
                or v @ vec < 0.88
                or d.diff(a) > 0.49
            ):
                continue
            if d.front != a.front:
                continue
            samples.append(
                [
                    a.t,
                    *a.p[13 + k],
                    size,
                    np.arctan2(vec[0], vec[1]) - np.arctan2(v[0], v[1]),
                ]
            )
        targets.append((len(samples), float(d.c[k + 15]), d, samples))
    count, _, d, samples = max(targets, key=lambda v: v[:2])
    if count >= 3:
        return d, samples


def build(qs, rate, seg, upper_refs=None, selections=None):
    guides = []
    cache = {}
    for idx, q in enumerate(qs):
        if len(q) < 4:
            continue
        choices = selections.get(idx, []) if selections is not None else [None]
        parts = [(0, choice) for choice in choices] + [(1, None), (2, None)]
        for kind, choice in parts:
            if choice:
                result = choice.donor, choice.rows
            else:
                result = upper(q, rate) if not kind else foot(q, rate, kind - 1)
            if not result:
                continue
            d, raw = result
            samples = np.array(raw, dtype="f")
            x, y, w, h = d.box
            if id(d.im) not in cache:
                cache[id(d.im)] = seg(d.im)
            h0, w0 = d.im.shape[:2]
            gy, gx = np.ogrid[:h0, :w0]
            if not kind:
                anchor = d.shoulder
                unit = d.torso
                X = (gx - anchor[0]) / unit
                Y = (gy - anchor[1]) / unit
                axis = X + np.tan(tilt(d)) * np.clip(Y, 0, 1)
                width = (
                    0.35
                    + 0.19 * np.clip(-Y * 4, 0, 1)
                    + 0.09 * np.exp(-(((Y - 0.05) / 0.23) ** 2))
                )
                region = (np.abs(axis) < width) & (Y < 1.07) & (Y > -1.41)
                strength = 0.80
            else:
                anchor = d.p[12 + kind]
                unit = np.linalg.norm(anchor - d.p[10 + kind])
                toe = d.p[14 + kind]
                ay = np.clip((gy - anchor[1]) / max(1, toe[1] - anchor[1]), 0, 1)
                center = anchor[0] + ay * (toe[0] - anchor[0])
                region = (
                    (np.abs(gx - center) < 0.29 * unit)
                    & (gy >= anchor[1] - 0.18 * unit)
                    & (gy < toe[1] + 0.38 * unit)
                )
                strength = 0.62
            region &= (gx >= x) & (gx < x + w) & (gy >= y) & (gy < y + h)
            alpha = np.clip((cache[id(d.im)] - 0.17) * 1.65, 0, 1) * region
            if alpha.sum() < 0.05 * unit**2:
                continue
            alpha = cv.GaussianBlur(alpha, (0, 0), max(1, unit * 0.034))
            if not kind and alpha[: int(anchor[1])].sum() < 0.09 * unit**2:
                continue
            donor_image = d.im
            if choice and choice.face:
                from vr360_people import local_face
                donor_image, alpha = local_face(choice, alpha)
            for run in np.split(
                samples, np.where(np.diff(samples[:, 0]) > 0.38 * rate)[0] + 1
            ):
                if len(run) < 3:
                    continue
                run[:, 1:] = gaussian_filter1d(
                    median_filter(run[:, 1:], size=(3, 1), mode="nearest"),
                    0.75,
                    axis=0,
                    mode="nearest",
                )
                print(
                    "MULTI_TRACK",
                    json.dumps(
                        dict(
                            id=idx,
                            part=["upper", "leg-L", "leg-R"][kind],
                            frames=[int(q[0].t), int(q[-1].t)],
                            donor=int(d.t),
                            rear=bool(choice and choice.rear),
                            external=bool(choice and choice.external),
                            x=int(d.nose[0]),
                            first=int(run[0, 0]),
                            last=int(run[-1, 0]),
                            support=len(run),
                        )
                    ),
                    flush=True,
                )
                crop = np.s_[y : y + h, x : x + w]
                if not kind and upper_refs is not None:
                    # External donors have no corresponding depth frame in this window.
                    origin = d.im if choice and choice.external else d.t
                    upper_refs[len(guides)] = (idx, origin, crop)
                guides.append(
                    (
                        donor_image[crop].copy(),
                        alpha[crop].astype("f"),
                        anchor - [x, y],
                        unit,
                        run,
                        strength,
                    )
                )
    return guides


class Planner(Base):
    def __init__(self, *args, multi_enabled=True, single_enabled=True, options=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.multi_enabled = multi_enabled
        self.single_enabled = single_enabled
        self.people = None
        if multi_enabled and options and (options.get("character_sheet") or single_enabled):
            from vr360_people import PeopleReferences
            self.people = PeopleReferences(options)

    def plan(self, frames, ids, boxes, detector, fps, *, shot=None, bounds=None):
        if len(set(ids)) < 9:
            return None
        stride = max(1, round(fps / 8))
        if boxes is None and self.multi_enabled:
            boxes = [[] for _ in ids]
            for k in range(0, len(ids), stride):
                boxes[k] = detector.boxes(frames[k], 0.28)
        height = frames[0].shape[0]
        if (
            not self.multi_enabled
            or not boxes
            or sum(sum(b[3] >= 0.32 * height for b in row) > 1 for row in boxes) < 3
        ):
            if not self.single_enabled:
                return None
            return super().plan(frames, ids, boxes, detector, fps)
        if not any(
            (y <= 9 or y + h >= height - 4) and h >= 0.32 * height
            for row in boxes
            for _, y, _, h in row
        ):
            return None
        tick = time.perf_counter()
        series = []
        for k in range(0, len(ids), stride):
            if series and ids[k] == series[-1][0]:
                continue
            row = [
                Person(b, self.observe(ids[k], frames[k], b, detector))
                for b in sorted(boxes[k])
                if b[3] >= 0.32 * frames[k].shape[0]
            ]
            series.append((ids[k], row))
        qs = track(series, self.rate)
        if not (Path(self.model).parent / "isnetis.onnx").is_file():
            print("VR360 多人参考缺少 isnetis.onnx，跳过当前窗口", flush=True)
            return None

        def seg(im):
            if not hasattr(self, "seg"):
                self.seg = actor_fn(
                    Path(self.model).parent,
                    "CUDAExecutionProvider" in detector.session.get_providers(),
                )
            return self.seg(im)

        upper_refs = {}
        selections = None
        if self.people is not None and bounds is not None:
            selections = self.people.plan(self, detector, qs, shot, bounds)
        guides = build(qs, self.rate, seg, upper_refs, selections)
        print(
            "MULTI_PLAN",
            ids[0],
            len(qs),
            len(guides),
            round(time.perf_counter() - tick, 3),
            flush=True,
        )
        return Guidance(guides, self.rate, upper_refs) if guides else None


class Guidance:
    def __init__(self, guides, rate, upper_refs=None):
        self.upper_refs = upper_refs or {}
        self.guides = guides
        self.rate = rate

    def save(self, path):
        fields = {"multi": len(self.guides), "rate": self.rate}
        for i, g in enumerate(self.guides):
            for j, v in enumerate(g):
                fields[f"a{i}_{j}"] = v
        np.savez(path, **fields)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if "multi" in f:
                return cls(
                    [
                        tuple(f[f"a{i}_{j}"] for j in range(6))
                        for i in range(int(f["multi"]))
                    ],
                    float(f["rate"]),
                )
        return Single.load(path)

    def placements(self, geom, frame_id, upper_only=False):
        """Use the same donor, position, rotation and scale for RGB and depth."""
        from vr360_framing import outside_reference, reference_coords

        px, py = reference_coords(geom)
        for index, (_, alpha, anchor, unit, run, strength) in enumerate(self.guides):
            if upper_only and index not in self.upper_refs:
                continue
            if not run[0, 0] <= frame_id <= run[-1, 0]:
                continue
            x, y, size, angle = [
                np.interp(frame_id, run[:, 0], run[:, k]) for k in range(1, 5)
            ]
            if outside_reference(geom, x, y, size):
                continue
            roi = (
                (np.abs(px - x) < size * 1.15)
                & (np.abs(py - y) < 2.0 * size)
                & geom.invalid
            )
            rows, cols = np.where(roi)
            if not len(rows):
                continue
            sl = np.s_[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
            dx = (px[sl] - x) * (unit / size)
            dy = (py[sl] - y) * (unit / size)
            cs, sn = np.cos(angle), np.sin(angle)
            mx = (cs * dx + sn * dy + anchor[0]).astype("f")
            my = (cs * dy - sn * dx + anchor[1]).astype("f")
            fade = min(1.0, 0.38 + (run[-1, 0] - frame_id) / (0.20 * self.rate))
            if run[0, 0] > 0:
                fade = min(fade, 0.38 + (frame_id - run[0, 0]) / (0.20 * self.rate))
            a = (
                cv.remap(alpha, mx, my, cv.INTER_LINEAR) * roi[sl] * strength * fade
            ).astype("f")
            yield index, sl, mx, my, a

    def apply(self, image, geom, frame_id, weights):
        best = np.zeros(image.shape[:2], "f")
        other = np.zeros_like(best)
        fill = np.zeros_like(image)
        for index, sl, mx, my, a in self.placements(geom, frame_id):
            im = self.guides[index][0]
            win = a > best[sl]
            other[sl] = np.maximum(other[sl], np.minimum(best[sl], a))
            fill[sl][win] = cv.remap(im, mx, my, cv.INTER_LINEAR)[win]
            best[sl] = np.maximum(best[sl], a)
        best[other > 0.20] = 0
        update = best > 0.001
        if np.any(update):
            image[update] = np.rint(
                image[update].astype("f")
                + (fill[update].astype("f") - image[update]) * best[update, None]
            ).astype("u1")
            coverage = cv.resize(best, (40, 20), interpolation=cv.INTER_AREA)
            left = (40 - weights.shape[1]) // 2
            np.maximum(
                weights, coverage[:, left : left + weights.shape[1]], out=weights
            )
        return bool(best.max() > 0.05)
