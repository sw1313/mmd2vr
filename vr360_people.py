"""Track-local references. Keep people separate even when their costumes match."""

import json
import time
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from vr360_decode import GuideCapture
from vr360_multi import Person, head_donor, proportions, target, tilt, visible


def facing(a):
    """Use hips when the shoulders are out of frame. Positive means rear."""
    votes = []
    for k in (5, 11):
        if visible(a, k):
            dx = (a.p[k + 1, 0] - a.p[k, 0]) / a.box[2]
            if abs(dx) > 0.09:
                votes.append(int(np.sign(dx)))
    return int(np.sign(sum(votes)))


def directions(q):
    labels = np.array([facing(a) for a in q])
    # Do not continue through a turn or let a lone false pose flip the head.
    votes = np.convolve(np.pad(labels, 2), np.ones(5), mode="valid")
    return np.where(np.abs(votes) >= 3, np.sign(votes), 0).astype(int)


def descriptor(a):
    """Hair, upper clothing, waist and thigh. No background outside the box."""
    if hasattr(a, "_look"):
        return a._look
    out = {}
    if not visible(a, 11):
        return out
    h = a.torso if visible(a, 5) else float(a.knee[1] - a.hip[1])
    if h < 32:
        return out
    x, y, w, height = a.box
    for name, lo, hi, width in (
        ("hair", -1.74, -1.18, 0.38),
        ("top", -0.91, -0.30, 0.22),
        ("waist", -0.25, 0.21, 0.26),
        ("leg", 0.26, 0.65, 0.27),
    ):
        if name == "hair" and not visible(a, 5):
            continue
        center = a.hip[0] + (a.shoulder[0] - a.hip[0]) * np.clip(-(lo + hi) / 2, 0, 1)
        if name == "hair" and a.c[0] > 0.35:
            center = a.nose[0]
        i, j = np.rint(a.hip[1] + h * np.array([lo, hi])).astype(int)
        if i < y - 2 or j > y + height + 2:
            continue
        patch = a.im[
            max(i, y) : min(j, y + height),
            max(x, int(center - width * h)) : min(x + w, int(center + width * h)),
        ]
        if patch.size < 120:
            continue
        hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
        hsv[hsv[:, :, 1] < 38, 0] = 0
        histogram = cv.calcHist(
            [hsv], [0, 1, 2], None, [12, 4, 5], [0, 180, 0, 256, 0, 256]
        )
        out[name] = np.sqrt(histogram / histogram.sum())
    a._look = out
    return out


def similarity(left, right):
    common = left.keys() & right.keys()
    if "top" in common and (left["top"] * right["top"]).sum() < 0.73:
        return 0.0
    if "hair" in common and (left["hair"] * right["hair"]).sum() < 0.73:
        return 0.0
    if len(common) < 2:
        return 0.0
    weights = {"hair": 3.0, "top": 1.5, "waist": 1.0, "leg": 1.0}
    return sum(
        weights[k] * float((left[k] * right[k]).sum()) for k in sorted(common)
    ) / sum(weights[k] for k in common)


def gallery(planner, detector):
    """A bounded, task-local set of full-body observations from the source."""
    cap = GuideCapture(planner.original)
    views = []
    try:
        fps = float(cap.rate)
        frames = cap.stream.frames or int(
            float(cap.stream.duration or 0) * float(cap.stream.time_base) * fps
        )
        if not frames:
            return []
        # Sample the whole movie, including shots outside a preview export.
        cap.stream.codec_context.skip_frame = "NONKEY"
        seen = set()
        for index in np.linspace(0, frames - 1, min(24, frames), dtype=int):
            stream = cap.stream
            origin = stream.start_time or 0
            pts = origin + int(index / fps / float(stream.time_base))
            cap.container.seek(pts, stream=stream, backward=True)
            frame = next(cap.container.decode(stream), None)
            if frame is None or frame.pts is None or frame.pts in seen:
                continue
            seen.add(frame.pts)
            t = round(
                (float((frame.pts - origin) * stream.time_base) - planner.offset)
                * planner.rate
            )
            image = frame.reformat(
                width=planner.size[0],
                height=planner.size[1],
                format="bgr24",
                src_colorspace="ITU601",
            ).to_ndarray()
            boxes = detector.boxes(image, 0.30)
            for box in boxes:
                if box[1] <= 5 or box[3] < 0.30 * image.shape[0]:
                    continue
                a = Person(box, planner.observe(t, image, box, detector))
                if (
                    min(a.torso, a.shoulder[1]) >= 40
                    and visible(a, 5)
                    and visible(a, 11)
                ):
                    views.append(a)
    finally:
        cap.release()
    return views


def match_views(qs, gallery_views):
    """One-to-one, mutual margin test at each donor time, without a fixed cast size."""
    rosters = {}
    for i, q in enumerate(qs):
        candidates = [descriptor(a) for a in q if visible(a, 11)]
        good = [d for d in candidates if "hair" in d]
        candidates = good or candidates
        if candidates:
            rosters[i] = candidates[:: max(1, len(candidates) // 6)][:7]
    matches = {}
    for d in gallery_views:
        look = descriptor(d)
        scores = sorted(
            (
                (max(similarity(v, look) for v in group), i)
                for i, group in rosters.items()
            ),
            reverse=True,
        )
        if not scores:
            continue
        score, i = scores[0]
        margin = score - (scores[1][0] if len(scores) > 1 else 0)
        if score < 0.66 or margin < 0.055:
            continue
        matches.setdefault((i, d.t), []).append((score, d))
    result = {}
    for (i, t), choices in matches.items():
        choices.sort(key=lambda v: v[0], reverse=True)
        if len(choices) > 1 and choices[0][0] - choices[1][0] < 0.05:
            continue
        result.setdefault(i, []).append(choices[0][1])
    return result


def rear_view(a):
    if facing(a) != 1 or not visible(a, 5) or not visible(a, 11) or a.torso < 42:
        return False
    if a.shoulder[1] < 0.66 * a.torso or a.box[1] <= 4:
        return False
    # Both reliable facial features and a torso turned towards camera veto the back.
    return a.face < 0.50 and not a.front and abs(tilt(a)) < 0.60


def bridge(previous, qs, rate):
    """Connect only overlapping source frames from the same shot, never by track order."""
    results = {}
    by_owner = {}
    for i, q in enumerate(qs):
        scores = []
        for uid, tail in previous.items():
            distances = []
            for a in q:
                if a.t < tail[0].t - rate * 0.075 or a.t > tail[-1].t + rate * 0.075:
                    continue
                d = min(tail, key=lambda other: abs(a.t - other.t))
                if abs(a.t - d.t) > rate * 0.075:
                    continue
                distances.append(
                    np.linalg.norm((a.center - d.center) / np.maximum(a.box[2:], 40))
                    + 0.4 * a.diff(d)
                )
            if len(distances) >= 2:
                scores.append((float(np.median(distances)), uid))
        scores.sort()
        if (
            scores
            and scores[0][0] < 0.32
            and (len(scores) == 1 or scores[1][0] - scores[0][0] > 0.15)
        ):
            by_owner.setdefault(scores[0][1], []).append(i)
    for uid, ids in by_owner.items():
        if len(ids) == 1:
            results[ids[0]] = uid
    return results


@dataclass
class Choice:
    donor: Person
    rows: list
    rear: bool
    face: bool
    external: bool
    detail: tuple | None = None


def choose(q, others, previous, rear, face, rate):
    labels = directions(q)
    if not rear and not (labels < 0).any():
        return
    valid = rear_view if rear else head_donor
    local = [
        a for a, side in zip(q, labels) if valid(a) and side == (1 if rear else -1)
    ]
    synced = previous.get(rear)
    pool = local + [v for v in others if valid(v)]
    if synced is not None:
        pool.insert(0, synced)
    if not pool or (len(pool) < 2 and synced is None):
        return
    ratio = proportions(q + others)
    rows = []
    for a, side in zip(q, labels):
        if rear:
            if side != 1 or a.box[1] > 9 or not visible(a, 11):
                continue
            if visible(a, 5) and a.torso > 0.09 * a.im.shape[0]:
                key = (a.shoulder, a.torso, tilt(a))
            else:
                key = target(a, ratio)
        else:
            if side > 0 or (not side and (labels > 0).sum() >= 3):
                continue
            key = target(a, ratio)
        if key is None:
            continue
        center, unit, angle = key
        if center[1] < (0.95 if rear else 0.63) * unit:
            rows.append([a.t, *center, unit, angle])
    if len(rows) < 3:
        return
    t, _, _, size, angle = np.median(rows, axis=0)

    def score(d):
        quality = 0.4 if rear else head_donor(d)
        return (
            quality
            - 0.7 * abs(tilt(d) - angle)
            - 0.28 * abs(np.log(size / d.torso))
            + 0.15 * (d in local)
            + 0.4 * (d is synced)
            - 0.06 * min(abs(t - d.t) / rate, 3.0)
        )

    compatible = [
        d for d in pool if 0.45 < size / d.torso < 2.4 and abs(tilt(d) - angle) < 0.65
    ]
    if not compatible:
        return
    d = max(compatible, key=score)
    rows = [
        [t, x, y, h, np.clip(theta - tilt(d), -0.40, 0.40)]
        for t, x, y, h, theta in rows
        if 0.45 < h / d.torso < 2.4
    ]
    if len(rows) >= 3:
        detail = face_reference(d, others) if face and not rear else None
        return Choice(
            d,
            rows,
            rear,
            face and not rear and (d.face > 0.38 or detail is not None),
            d not in q,
            detail,
        )


def face_reference(d, views):
    """Only a similar pose and a more reliable face may replace the local face cue."""

    def geometry(a):
        if a.c[1:3].min() < 0.26:
            return
        vector = a.p[1] - a.p[2]
        dist = np.linalg.norm(vector)
        if vector[0] <= 0 or not 0.075 * a.torso < dist < 0.42 * a.torso:
            return
        middle = a.p[1:3].mean(0)
        return dist, np.arctan2(vector[1], vector[0]), middle, (a.nose - middle) / dist

    base = geometry(d)
    if base is None:
        return
    distance, roll, center, offset = base
    candidates = []
    for a in views:
        if not head_donor(a) or facing(a) != -1 or a.face < max(0.47, d.face + 0.05):
            continue
        entry = geometry(a)
        if entry is None:
            continue
        width, theta, eye, delta = entry
        gap = np.linalg.norm(delta - offset)
        if gap > 0.25 or abs(theta - roll) > 0.35 or not 0.38 < width / distance < 2:
            continue
        candidates.append(
            (
                a.face - 0.65 * gap + 0.15 * min(1, width / distance),
                a,
                width,
                theta,
                eye,
            )
        )
    if candidates:
        _, a, width, theta, eye = max(candidates, key=lambda v: v[0])
        matrix = cv.getRotationMatrix2D(
            tuple(map(float, eye)),
            float(np.degrees(theta - roll)),
            float(distance / width),
        )
        matrix[:, 2] += center - eye
        return a, matrix


def local_face(choice, alpha):
    """Modify only the pre-generation donor inside a feathered eye-aligned oval."""
    d = choice.donor
    eyes = d.p[1:3]
    dist = np.linalg.norm(eyes[1] - eyes[0])
    if d.c[1:3].min() < 0.26 or not 0.075 * d.torso < dist < 0.42 * d.torso:
        return d.im, alpha
    x, y = eyes.mean(0) * 0.55 + d.nose * 0.45
    yy, xx = np.ogrid[: alpha.shape[0], : alpha.shape[1]]
    r = ((xx - x) / (1.32 * dist)) ** 2 + ((yy - y) / (1.54 * dist)) ** 2
    oval = np.clip(1 - r, 0, 1).astype("f")
    image = d.im
    if choice.detail is not None:
        donor, matrix = choice.detail
        h, w = alpha.shape
        texture = cv.warpAffine(donor.im, matrix, (w, h), flags=cv.INTER_CUBIC)
        blend = (oval * alpha * 0.68)[:, :, None]
        image = np.rint(image * (1 - blend) + texture * blend).astype("u1")
    return image, alpha * (1 + 0.22 * oval)


class PeopleReferences:
    def __init__(self, options):
        self.sheet = options.get("character_sheet", False)
        self.rear = self.sheet and options.get("rear_reference", False)
        self.continuity = self.rear and options.get("rear_continuity", False)
        self.face = options.get("portrait_enabled", False)
        self.views = None
        self.shot = None
        self.tails = {}
        self.saved = {}
        self.serial = 0
        self.last_runs = {}

    def plan(self, planner, detector, qs, shot, bounds):
        if self.shot != shot:
            self.shot = shot
            self.last_runs.clear()
            self.tails.clear()
            self.saved.clear()
        active = {i: q for i, q in enumerate(qs) if len(q) >= 4}
        if not active:
            self.tails.clear()
            self.last_runs.clear()
            self.saved.clear()
            return {}
        links = bridge(self.tails, qs, planner.rate) if self.continuity else {}
        if (
            self.sheet
            and planner.original
            and self.views is None
            and any(sum(a.box[1] <= 9 for a in q) >= 3 for q in active.values())
        ):
            began = time.perf_counter()
            try:
                self.views = gallery(planner, detector)
            except (OSError, ValueError, cv.error) as exc:
                print("多人跨镜头取样失败，继续使用窗口内参考", exc, flush=True)
                self.views = []
            print(
                "MULTI_GALLERY",
                len(self.views),
                round(time.perf_counter() - began, 3),
                flush=True,
            )
        outside = [v for v in self.views or () if not bounds[0] <= v.t < bounds[1]]
        matches = match_views(qs, outside) if outside else {}
        tails, saved, result, runs = {}, {}, {}, {}
        for i, q in active.items():
            uid = links.get(i)
            if uid is None:
                uid = self.serial
                self.serial += 1
            prior = self.saved.get(uid, {})
            extra = matches.get(i, [])
            if not self.rear:
                extra = [a for a in extra if facing(a) < 0]
            choices = []
            for rear in [False, True] if self.rear else [False]:
                item = choose(q, extra, prior, rear, self.face, planner.rate)
                if item:
                    old = self.last_runs.get((uid, rear)) if i in links else None
                    if old is not None and item.donor is prior.get(rear):
                        # Align only overlapping samples of the same performer.
                        # No generated pixels or other tracks enter the reference.
                        for row in item.rows:
                            if old[0, 0] <= row[0] <= old[-1, 0]:
                                row[1:] = [
                                    np.interp(row[0], old[:, 0], old[:, n])
                                    for n in range(1, 5)
                                ]
                    runs[uid, rear] = np.asarray(item.rows)
                    choices.append(item)
            result[i] = choices
            tails[uid] = q[-5:]
            saved[uid] = {item.rear: item.donor for item in choices}
            # A visible back at the end of one window may disappear above the next.
            for side in [False, True] if self.rear else [False]:
                if side not in saved[uid]:
                    pool = [a for a in q if (rear_view(a) if side else head_donor(a))]
                    if len(pool) >= 2:
                        saved[uid][side] = max(pool, key=lambda a: a.torso)
            print(
                "MULTI_ID",
                json.dumps(
                    {
                        "shot": shot,
                        "track": i,
                        "identity": uid,
                        "linked": i in links,
                        "views": [int(v.t) for v in extra],
                        "upper": [
                            {
                                "donor": int(item.donor.t),
                                "rear": item.rear,
                                "face": bool(item.face),
                                "face_ref": int(item.detail[0].t)
                                if item.detail
                                else None,
                                "reused": item.donor is prior.get(item.rear),
                            }
                            for item in choices
                        ],
                    }
                ),
                flush=True,
            )
        self.tails, self.saved, self.last_runs = tails, saved, runs
        return result
