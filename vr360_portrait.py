"""Conservative, single-person portrait guidance for LTX outpainting."""

import subprocess
from dataclasses import dataclass
from math import atan2

import cv2 as cv
import numpy as np

REQUIRED_FACE = np.array([30, 36, 39, 42, 45, 48, 54])
MAX_POSE_AGE = 1.8


@dataclass
class Observation:
    frame_id: int
    image: np.ndarray
    points: np.ndarray
    confidence: np.ndarray


@dataclass
class Portrait:
    geometry: np.ndarray
    eyes: float
    roll: float
    yaw: float
    quality: float


def _body(observation):
    left, right = observation.points[[5, 6]]
    horizontal = left - right
    width = float(np.linalg.norm(horizontal))
    minimum = 0.04 * observation.image.shape[1]
    if observation.confidence[[5, 6]].min() < 0.55 or width < minimum or horizontal[0] < 0.60 * width:
        return None
    along = horizontal / width
    return (left + right) * 0.5, np.stack((along, [-along[1], along[0]])), width


def _portrait(observation, body):
    points = observation.points[23:91]
    confidence = observation.confidence[23:91]
    height, width = observation.image.shape[:2]
    if (
        points.shape != (68, 2)
        or confidence[REQUIRED_FACE].min() < 0.45
        or confidence.mean() < 0.62
        or np.any(points.min(axis=0) < 4)
        or np.any(points.max(axis=0) > [width - 4, height - 4])
    ):
        return None
    left, right = points[36:42].mean(axis=0), points[42:48].mean(axis=0)
    axis = right - left
    eyes = float(np.linalg.norm(axis))
    if eyes < max(10, width * 0.018):
        return None
    center, basis, shoulder = body
    yaw = float(np.dot(points[30] - (left + right) * 0.5, axis) / eyes**2)
    if abs(yaw) > 0.20:
        return None
    angle_axis = axis if np.dot(axis, basis[0]) > 0 else -axis
    relative_roll = atan2(float(angle_axis @ basis[1]), float(angle_axis @ basis[0]))
    if abs(relative_roll) > 0.50:
        return None
    geometry = np.r_[basis @ (points[30] - center) / shoulder, eyes / shoulder, relative_roll]
    return Portrait(geometry, eyes, atan2(axis[1], axis[0]), yaw, float(confidence.mean()))


def _clothing(observation, body):
    center, basis, shoulder = body
    sy, sx = np.meshgrid(np.linspace(0.05, 0.52, 14), np.linspace(-0.25, 0.25, 12), indexing="ij")
    points = (center + shoulder * (sx[..., None] * basis[0] + sy[..., None] * basis[1])).astype("f")
    height, width = observation.image.shape[:2]
    within = (
        (points[..., 0] >= 0)
        & (points[..., 0] < width - 1)
        & (points[..., 1] >= 0)
        & (points[..., 1] < height - 1)
    )
    if np.count_nonzero(within) < 25:
        return None
    pixels = cv.remap(observation.image, points, None, cv.INTER_LINEAR)
    hsv = cv.cvtColor(pixels, cv.COLOR_BGR2HSV)[within]
    light = hsv[:, 2]
    hue = hsv[:, 0] * (2 * np.pi / 180)
    chroma = hsv[:, 1] / 255
    return np.array(
        [
            (light < 70).mean(),
            np.quantile(light, 0.25) / 255,
            0.35 * np.mean(chroma * np.cos(hue)),
            0.35 * np.mean(chroma * np.sin(hue)),
        ]
    )


def _match_donor(candidates, target_clothing, target_yaw):
    matches = []
    for observation, body, portrait in candidates:
        clothing = _clothing(observation, body)
        if clothing is None:
            continue
        delta = float(np.linalg.norm(clothing - target_clothing))
        yaw = abs(portrait.yaw - target_yaw)
        if delta > 0.42 or yaw > 0.20:
            continue
        nose = observation.points[53]
        x, y = np.rint(nose).astype(int)
        r = max(8, round(0.8 * portrait.eyes))
        crop = observation.image[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
        sharp = min(1, cv.Laplacian(gray, cv.CV_32F).var() / 200)
        score = (
            portrait.quality + 0.22 * min(1, portrait.eyes / 45) + 0.06 * sharp - 0.34 * delta - 0.15 * yaw
        )
        matches.append((score, observation, portrait, nose))
    if len(matches) < 2:
        return None
    _, image, portrait, nose = max(matches, key=lambda item: item[0])
    return image, portrait, nose


def _longest_segment(positions, rate):
    groups = []
    for item in positions:
        if not groups or item[0] - groups[-1][-1][0] > 0.251 * rate:
            groups.append([])
        groups[-1].append(item)
    return max(groups, key=len, default=[])


def _head_targets(samples, rate):
    visible = [(obs, body, head) for obs, body, head in samples if head is not None]
    if len(visible) < 3:
        return [], visible
    targets = []
    for obs, body, head in samples:
        if body is None or head is not None:
            continue
        neighbours = [item for item in visible if abs(item[0].frame_id - obs.frame_id) <= MAX_POSE_AGE * rate]
        if len(neighbours) < 3:
            continue
        values = np.stack([head.geometry for _, _, head in neighbours])
        estimate = np.median(values, axis=0)
        disagreement = np.linalg.norm(values[:, :2] - estimate[:2], axis=1)
        yaw = float(np.median([head.yaw for _, _, head in neighbours]))
        if np.quantile(disagreement, 0.85) > 0.22 or not 0.12 < estimate[2] < 0.45 or abs(yaw) > 0.16:
            continue
        center, basis, shoulder = body
        xy = center + shoulder * (estimate[:2] @ basis)
        face_size = float(shoulder * estimate[2])
        if (
            xy[1] >= 0.42 * face_size
            or xy[1] < -0.40 * obs.image.shape[0]
            or np.linalg.norm(obs.points[0] - xy) > max(32, shoulder * 0.48)
        ):
            continue
        # Avoid turning a contradictory landmark into a frontal face.
        if obs.confidence[0] < 0.25:
            continue
        roll = float(estimate[3]) + atan2(basis[0, 1], basis[0, 0])
        targets.append((obs.frame_id, float(xy[0]), float(xy[1]), face_size, roll))
    return _longest_segment(targets, rate), visible


class Planner:
    def __init__(self, model, original, offset, size, rate):
        self.model = model
        self.original = original
        self.offset = offset
        self.size = size
        self.rate = float(rate)
        self.detector = None
        self.session = None
        self.later = None

    def observe(self, frame_id, image, box, detector):
        self._ensure_session(detector)
        return self._pose(frame_id, image, box)

    def _pose(self, frame_id, image, box):
        x, y, w, h = box
        center = np.array((x + w * 0.5, y + h * 0.5), dtype=np.float32)
        scale = min(288 / (1.25 * w), 384 / (1.25 * h))
        shift = np.array([144, 192]) - center * scale
        transform = np.array(((scale, 0, shift[0]), (0, scale, shift[1])), dtype=np.float32)
        sample = cv.warpAffine(image, transform, (288, 384)).astype(np.float32)
        sample -= np.array((123.675, 116.28, 103.53), dtype=np.float32)
        sample /= np.array((58.395, 57.12, 57.375), dtype=np.float32)
        sx, sy = self.session.run(None, {self.input_name: sample.transpose(2, 0, 1)[None]})
        points = np.stack((sx[0].argmax(axis=1), sy[0].argmax(axis=1)), axis=1).astype(np.float32)
        points = ((points * 0.5 - shift) / scale).astype(np.float32)
        confidence = np.minimum(sx[0].max(axis=1), sy[0].max(axis=1))
        return Observation(frame_id, image, points, confidence)

    def _later_observations(self, first):
        if self.later is not None:
            return self.later
        self.later = []
        width, height = self.size
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-ss",
            str(self.offset + first / self.rate + 10),
            "-i",
            str(self.original),
            "-t",
            "28",
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"fps=1/2,scale={width}:{height}:flags=area",
            "-pix_fmt",
            "bgr24",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-",
        ]
        try:
            raw = subprocess.run(cmd, check=True, capture_output=True, timeout=45).stdout
        except (subprocess.SubprocessError, OSError):
            # The in-window observations still provide a valid fallback.
            return self.later
        images = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
        for i, image in enumerate(images):
            boxes = self.detector.boxes(image, 0.28)
            if len(boxes) != 1:
                continue
            obs = self._pose(first + round((10 + i * 2) * self.rate), image, boxes[0])
            body = _body(obs)
            if body and (portrait := _portrait(obs, body)):
                self.later.append((obs, body, portrait))
        return self.later

    def _ensure_session(self, detector):
        if self.session is None:
            import onnxruntime as ort

            config = ort.SessionOptions()
            config.intra_op_num_threads = 4
            config.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.model), sess_options=config, providers=detector.session.get_providers()
            )
            self.input_name = self.session.get_inputs()[0].name

    def plan(self, frames, ids, boxes, detector, fps):
        if len(set(ids)) < 9:
            return None
        stride = max(1, round(fps / 8))
        picked = list(range(0, len(ids), stride))
        picked = [i for i in picked if not i or ids[i] != ids[i - stride]]
        self.detector = detector
        if boxes is None:
            sampled = [detector.boxes(frames[i], 0.28) for i in picked]
        else:
            sampled = [boxes[i] for i in picked]
        # In the tested mode, at least a little of one actor must reach the upper edge.
        if any(len(row) > 1 for row in sampled) or not any(row and row[0][1] < 9 for row in sampled):
            return None
        self._ensure_session(detector)
        samples = []
        for i, row in zip(picked, sampled, strict=True):
            if row:
                obs = self._pose(ids[i], frames[i], row[0])
                body = _body(obs)
                samples.append((obs, body, _portrait(obs, body) if body else None))
        targets, visible = _head_targets(samples, self.rate)
        if len(targets) < 4:
            return None
        anchor_id = targets[len(targets) // 2][0]
        anchor, body, _ = next(item for item in samples if item[0].frame_id == anchor_id)
        outfit = _clothing(anchor, body)
        if outfit is None:
            return None
        yaw = min(visible, key=lambda item: abs(item[0].frame_id - anchor_id))[2].yaw
        local = [
            (obs, body, head)
            for obs, body, head in visible
            if abs(obs.frame_id - anchor_id) <= MAX_POSE_AGE * self.rate
        ]
        local_donor = _match_donor(local, outfit, yaw)
        if local_donor and local_donor[1].eyes >= 40:
            donor = local_donor
        else:
            longer = [item for item in self._later_observations(ids[0]) if item[0].frame_id > anchor_id]
            donor = _match_donor(longer, outfit, yaw) or local_donor
        if donor is None:
            return None
        observation, head, nose = donor
        return Guidance(
            observation.image, np.asarray(targets, dtype="f"), nose, head.eyes, head.roll, self.rate
        )


class Guidance:
    def __init__(self, image, targets, nose, eyes, roll, rate):
        self.image = image
        self.targets = targets
        self.nose = nose
        self.eyes = eyes
        self.roll = roll
        self.release = targets[-1, 0] + 0.175 * rate
        self.release_width = 0.26 * rate
        matte = np.zeros(image.shape[:2], np.uint8)
        cv.ellipse(
            matte,
            tuple(np.rint(nose + [0, -0.12 * eyes]).astype(int)),
            tuple(np.rint(eyes * np.array([1.03, 1.17])).astype(int)),
            np.degrees(roll),
            0,
            360,
            255,
            -1,
        )
        self.matte = cv.GaussianBlur(matte, (0, 0), max(0.6, eyes * 0.075))

    def save(self, path):
        np.savez(
            path,
            image=self.image,
            targets=self.targets,
            nose=self.nose,
            eyes=self.eyes,
            roll=self.roll,
            release=self.release,
            release_width=self.release_width,
            matte=self.matte,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            guide = cls.__new__(cls)
            for key in ("image", "targets", "nose", "eyes", "roll", "release", "release_width", "matte"):
                setattr(guide, key, data[key])
            return guide

    def apply(self, image, geom, frame_id, weights):
        if not self.targets[0, 0] <= frame_id < self.release:
            return False
        x, y, size, angle = [np.interp(frame_id, self.targets[:, 0], self.targets[:, i]) for i in range(1, 5)]
        from vr360_framing import outside_reference, reference_coords

        px, py = reference_coords(geom)
        if outside_reference(geom, x, y, size):
            return False
        active = (abs(px - x) < 2.15 * size) & (abs(py - y) < 2.15 * size) & geom.invalid
        row, col = np.where(active)
        if not row.size:
            return False
        box = np.s_[int(row.min()) : int(row.max()) + 1, int(col.min()) : int(col.max()) + 1]
        proj = cv.getRotationMatrix2D(
            tuple(map(float, self.nose)), np.degrees(self.roll - angle), size / self.eyes
        )
        proj[:, 2] += np.array([x, y]) - self.nose
        inverse = cv.invertAffineTransform(proj).astype("f")
        px, py = px[box], py[box]
        mx = px * inverse[0, 0] + py * inverse[0, 1] + inverse[0, 2]
        my = px * inverse[1, 0] + py * inverse[1, 1] + inverse[1, 2]
        u = min(1, max(0, (self.release - frame_id) / self.release_width))
        alpha = cv.remap(self.matte, mx, my, cv.INTER_LINEAR).astype("f")
        alpha *= active[box] * (0.87 * u * u * (3 - 2 * u) / 255)
        rgb = cv.remap(self.image, mx, my, cv.INTER_LINEAR)
        tile = image[box]
        tile[:] = np.rint(tile + (rgb.astype("f") - tile) * alpha[..., None]).astype(np.uint8)
        coverage = np.zeros(geom.invalid.shape, dtype="f")
        coverage[box] = alpha
        contribution = cv.resize(coverage, (40, 20), interpolation=cv.INTER_AREA)
        left = (40 - weights.shape[1]) // 2
        np.maximum(weights, np.minimum(0.78, contribution[:, left : left + weights.shape[1]]), out=weights)
        return bool(np.any(alpha > 0.05))
