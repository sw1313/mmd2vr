"""Recover out-of-frame heads during short, rapid zooms without merging cuts."""

import json
import time
from functools import lru_cache

import cv2 as cv
import numpy as np


def body_chart(x, y, shape, axis, focal):
    """Continue the visible upper body at the scale of the top rim.
    In the curved screen, a radian along the rim occupies focal pixels,
    while a radian vertically occupies focal * sec(edge)^2 pixels.
    Map the sphere into the local tangent space without fitting a face.
    """
    h, _ = shape
    edge = np.arctan2(h * 0.5, focal)
    a, b = np.sin(edge), np.cos(edge)
    lat = np.arctan2((h - 1) * 0.5 - y, focal)
    lon = (x - axis) / focal

    def log_map(phi):
        u = np.cos(phi) * np.sin(lon)
        v = np.sin(phi) * b - np.cos(phi) * np.cos(lon) * a
        z = np.sin(phi) * a + np.cos(phi) * np.cos(lon) * b
        arc = np.arccos(np.clip(z, -1, 1))
        k = 1 / np.sinc(arc / np.pi)
        return u * k, v * k

    dx, dy = log_map(lat)
    ex, ey = log_map(edge)
    # Preserve the rim exactly and remove its curvature correction toward the pole.
    t = np.clip(np.cos(lat) / b, 0, 1) ** 2
    tx = axis + (dx + t * (b * lon - ex)) * (focal / b)
    ty = -0.5 - (dy - t * ey) * (focal / (b * b))
    return tx, ty


def shoulder_projection(geom, yy, xx, x, y, shape, axis, focal):
    # Invert the actual final-eye horizontal mapping at the sides.
    # Outside the original field, a finite longitude can map arbitrarily
    # far outside the input plane. Use the ray grid instead of clipping x.
    side = (x < -0.5) | (x > shape[1] - 0.5)
    if np.any(side):
        n = len(geom.sx)
        col = np.arange(n)
        step = np.pi / n
        row = n // 4
        grid = geom.sx[row]
        lookup = np.interp(xx[side], grid, col)
        az = (lookup + 0.5 - n / 2) * step
        pitch = np.interp(lookup, col, geom.sy[row])
        mid = (geom.px.shape[0] - 1) / 2
        dlat = np.pi / geom.px.shape[0]
        elevation = np.tan((mid - yy[side]) * dlat)
        factor = np.tan((mid - pitch) * dlat) / np.tan((n / 2 - row - 0.5) * step)
        x[side] = (shape[1] - 1) * 0.5 + focal * az
        y[side] = (shape[0] - 1) * 0.5 - focal * elevation / factor
    # Feather out at the bottom of the side extension.
    good = y < shape[0] * 0.24
    yy, xx, x, y = [a[good] for a in (yy, xx, x, y)]
    rim = np.clip(1.0 - (y + 0.5) / (0.24 * shape[0]), 0, 1)
    a, b = body_chart(x, np.minimum(-0.5, y), shape, axis, focal)
    x, y = a, b + np.maximum(y + 0.5, 0)
    return yy, xx, x, y, rim


def align_collar(near, outer, transform, q, r, below_jaw, uv, yy, xx, rgb):
    """Match the garment in the visible overlap. Fade corrections outside it."""
    h, w = near.shape[:2]
    lines = min(h, max(64, round(h * 0.30)))
    # The first h rows contain the continuation beyond the top of the nearer frame.
    affine = transform[:2].copy()
    affine[1, 2] += h
    full = cv.warpAffine(outer, affine, (w, h + lines), borderMode=cv.BORDER_REPLICATE)
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    offset = flow.calc(
        cv.cvtColor(near[:lines], cv.COLOR_BGR2GRAY),
        cv.cvtColor(full[h:], cv.COLOR_BGR2GRAY),
        None,
    )
    offset = cv.GaussianBlur(offset, (0, 0), 4)
    delta = offset[
        np.clip(r.astype(int), 8, lines - 1), np.clip(q.astype(int), 0, w - 1)
    ].clip(-0.05 * w, 0.05 * w)
    shift = np.clip(1 + r / (0.32 * h), 0, 1)
    uv[yy, xx, 0] = q + delta[:, 0] * shift
    uv[yy, xx, 1] = r + h + delta[:, 1] * shift
    take = np.clip(1 + r / (0.30 * h), 0, 1) * np.clip((below_jaw - 0.20) / 0.16, 0, 1)
    take *= np.clip(np.minimum(q, w - 1 - q) / 28, 0, 1) * np.clip(
        (lines - r) / 16, 0, 1
    )
    aligned = cv.remap(full, uv, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)[
        yy, xx
    ]
    return np.rint(rgb + (aligned.astype("f") - rgb) * take[:, None]).astype("u1")


def register(a, b):
    # map donor to the immediately adjacent, tighter view using foreground matches
    x, dx, actor = a
    y, dy, _ = b
    if min(len(x), len(y)) < 12:
        return
    pairs = cv.BFMatcher().knnMatch(dx, dy, k=2)
    good = [i for i, j in pairs if actor[i.queryIdx] and i.distance < 0.8 * j.distance]
    if len(good) < 12:
        return
    u = x[[m.queryIdx for m in good]]
    v = y[[m.trainIdx for m in good]]
    M, keep = cv.estimateAffinePartial2D(u, v, ransacReprojThreshold=6)
    if M is None:
        return
    ok = keep.ravel().astype(bool)
    span = np.ptp(v[ok], axis=0)
    if ok.sum() < 12 or ok.mean() < 0.19 or span[0] < 120 or span[1] < 22:
        return
    if not (0.87 < M[0, 0] < 1.80) or abs(M[0, 1]) > 0.20 * M[0, 0]:
        return
    # Independent reverse fit rejects motion inconsistent with a single zoom.
    R, _ = cv.estimateAffinePartial2D(v, u, ransacReprojThreshold=5)
    if R is None:
        return
    rev = np.linalg.norm(
        cv.transform(cv.transform(u[ok][None], M), R)[0] - u[ok], axis=1
    )
    if np.median(rev) > 5:
        return
    return np.vstack([M, [0, 0, 1]]), int(ok.sum())


class ShortZoom:
    def __init__(self, path, count, detector, planner, root, rate, focal, cuda):
        self.focal = focal
        self.cuda = cuda
        from vr360_decode import GuideCapture

        self.cap = GuideCapture(path)
        self.count = count
        self.detector = detector
        self.planner = planner
        self.root = root
        self.seg = None
        self.radius = max(3, round(0.2 * rate))
        self.extract = cv.SIFT_create(contrastThreshold=0.016)
        self.raw = lru_cache(maxsize=20)(self.raw)
        self.desc = lru_cache(maxsize=20)(self.desc)
        self.pose = lru_cache(maxsize=20)(self.pose)
        self.step = lru_cache(maxsize=30)(self.step)

    def close(self):
        self.cap.release()
        for fn in (self.raw, self.pose, self.desc, self.step):
            fn.cache_clear()
        self.seg = self.detector = self.planner = None

    def raw(self, k):
        self.cap.set(cv.CAP_PROP_POS_FRAMES, k)
        ok, image = self.cap.read()
        if not ok:
            raise OSError(f"Cannot read guide frame {k}")
        return image

    def pose(self, k):
        f = self.raw(k)
        boxes = self.detector.boxes(f, 0.31)
        if len(boxes) != 1:
            return
        p = self.planner.observe(k, f, boxes[0], self.detector)
        good = (
            p.confidence[[0, 5, 6]].min() > 0.36 and p.points[0, 1] > 0.26 * f.shape[0]
        )
        return p, bool(good), boxes[0]

    def desc(self, k):
        from vr360_backdrop import actor_fn

        if self.seg is None:
            self.seg = actor_fn(self.root, self.cuda)
        f = self.raw(k)
        mask = self.seg(f)
        pts, des = self.extract.detectAndCompute(
            cv.cvtColor(f, cv.COLOR_BGR2GRAY), None
        )
        xy = np.float32([p.pt for p in pts]).reshape(-1, 2)
        actor = mask[np.int32(xy[:, 1]), np.int32(xy[:, 0])] > 0.25
        return xy, des, actor, mask

    def step(self, j, k):
        if not self.pose(j) or not self.pose(k):
            return
        return register(self.desc(j)[:3], self.desc(k)[:3])

    def projection(self, k, direction):
        M = np.eye(3)
        support = []
        for n in range(1, self.radius + 1):
            j = k + direction * n
            if j < 0 or j >= self.count:
                break
            link = self.step(j, j - direction)
            if link is None:
                break
            mat, num = link
            M = M @ mat
            support.append(num)
            pose, ready, _ = self.pose(j)
            if not ready:
                continue
            face = pose.points[0]
            nose = M[:2] @ np.r_[face, 1.0]
            h, w = self.raw(k).shape[:2]
            if not (0.06 * w < nose[0] < 0.94 * w and -2 * h < nose[1] < 0.32 * h):
                return
            # No extrapolation for the visible center. A visible nose constrains the fit.
            q = self.pose(k)[0]
            if q.confidence[0] > 0.4 and np.linalg.norm(nose - q.points[0]) > 0.10 * w:
                return
            return j, M, support, nose

    def plan(self, k, geom):
        cur = self.pose(k)
        if not cur or cur[1] or cur[2][1] > 10:
            return
        candidates = [
            res for s in (1, -1) if (res := self.projection(k, s)) is not None
        ]
        if not candidates:
            return
        j, M, support, nose = min(candidates, key=lambda z: (abs(z[0] - k), -min(z[2])))
        zoom = np.hypot(M[0, 0], M[1, 0])
        R = np.linalg.inv(M).astype("f")
        top = geom.invalid & (geom.py < -0.5) & (np.abs(geom.px) < 9000)
        yy, xx = np.where(top)
        x, y = geom.px[yy, xx], geom.py[yy, xx]
        src = self.raw(j)
        pose = self.pose(j)[0]
        scale = np.linalg.norm(pose.points[5] - pose.points[6])
        neck = pose.points[[5, 6]].mean(axis=0)
        if scale < 0.065 * src.shape[1]:
            return
        center = M[:2] @ np.r_[pose.points[0] - [0, 0.28 * scale], 1.0]
        # When the face is already inside the frame, keep the original
        # projection for the hair and apply the same registration at the rim.
        torso = zoom >= 1.16 and center[1] < 0
        if torso:
            collar = M[:2] @ np.r_[neck, 1.0]
            axis = collar[0]
            yy, xx, x, y, rim = shoulder_projection(
                geom, yy, xx, x, y, src.shape[:2], axis, self.focal
            )
        else:
            rim = np.ones_like(x)
        u = R[0, 0] * x + R[0, 1] * y + R[0, 2]
        v = R[1, 0] * x + R[1, 1] * y + R[1, 2]
        h, w = src.shape[:2]
        valid = (u >= 1) & (u < w - 2) & (v >= 1) & (v < h - 2)
        yy, xx, u, v = yy[valid], xx[valid], u[valid], v[valid]
        if len(u) < 60:
            return
        mask = self.desc(j)[3]
        zone = np.clip((1.47 * scale - abs(u - neck[0])) / (0.4 * scale), 0, 1)
        alpha = np.clip(mask[np.int32(v), np.int32(u)] * 1.2, 0, 1)
        # Feather the background around the head, preserving hair and both shoulders.
        fringe = cv.GaussianBlur(
            cv.dilate((mask > 0.4).astype("f"), np.ones((23, 23), "u1")), (0, 0), 12
        )
        alpha = np.maximum(alpha, fringe[np.int32(v), np.int32(u)] * 0.96)
        alpha *= zone * np.clip(v / 6, 0, 1) * rim[valid]
        active = alpha > 0.03
        if active.sum() < 55:
            return
        yy, xx, u, v, alpha = [z[active] for z in (yy, xx, u, v, alpha)]
        uv = np.zeros((*geom.px.shape, 2), "f")
        uv[yy, xx, 0] = u
        uv[yy, xx, 1] = v
        rgb = cv.remap(src, uv, None, cv.INTER_CUBIC)[yy, xx]
        # Use the nearest frame with real collar/shoulder pixels below the jaw.
        # The face always comes from one actual source, never two blended expressions.
        toward = 1 if j > k else -1
        middle = np.eye(3)
        for i in range(j, k + toward, -toward):
            link = self.step(i, i - toward)[0]
            middle = link @ middle
            q = middle[0, 0] * u + middle[0, 1] * v + middle[0, 2]
            r = middle[1, 0] * u + middle[1, 1] * v + middle[1, 2]
            mid = self.raw(i - toward)
            if torso and i - toward == k + toward:
                rgb = align_collar(
                    mid,
                    self.raw(i),
                    link,
                    q,
                    r,
                    (v - pose.points[0, 1]) / scale,
                    uv,
                    yy,
                    xx,
                    rgb,
                )
            take = np.clip(
                (v - pose.points[0, 1] - 0.27 * scale) / (0.24 * scale), 0, 1
            )
            take *= np.clip(np.minimum.reduce([q, w - 1 - q, r, h - 1 - r]) / 28, 0, 1)
            uv[yy, xx, 0] = q
            uv[yy, xx, 1] = r
            rgb = np.rint(
                rgb
                + (cv.remap(mid, uv, None, cv.INTER_CUBIC)[yy, xx].astype("f") - rgb)
                * take[:, None]
            ).astype("u1")
        print(
            "ZOOM_LOCK",
            json.dumps(
                {
                    "frame": k,
                    "donor": j,
                    "support": support,
                    "nose": nose.round(1).tolist(),
                    "area": len(u),
                }
            ),
            flush=True,
        )
        return yy.astype("i2"), xx.astype("i2"), rgb, alpha.astype("f")

    def prepare(self, tmp, uid, ids, geom):
        t = time.perf_counter()
        data = {}
        for k in sorted(set(ids)):
            ans = self.plan(k, geom)
            if ans:
                for key, a in zip("yxca", ans):
                    data[str(k) + key] = a
        if data:
            np.savez(tmp / (uid + "-zoom.npz"), **data)
        print("ZOOM_TIME", uid, round(time.perf_counter() - t, 3), flush=True)


def load(tmp, uid):
    path = tmp / (uid + "-zoom.npz")
    if not path.is_file():
        return {}
    with np.load(path) as data:
        return dict(data)


def apply(image, ref, k, weights=None):
    if not ref or str(k) + "y" not in ref:
        return
    y, x, color, a = (ref[str(k) + t] for t in "yxca")
    # Only matched exterior samples in the original full ERP coordinate system.
    image[y, x] = (
        np.rint(image[y, x] * (1 - a[:, None]) + color * a[:, None])
        .clip(0, 255)
        .astype("u1")
    )
    if weights is not None:
        coverage = np.zeros(image.shape[:2], "f")
        coverage[y, x] = a
        w = cv.resize(coverage, (40, 20), interpolation=cv.INTER_AREA)
        left = (40 - weights.shape[1]) // 2
        np.maximum(weights, w[:, left : left + weights.shape[1]], out=weights)
