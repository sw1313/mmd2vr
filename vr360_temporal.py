"""Motion-aware temporal compositing restricted to generated exterior pixels."""

import cv2 as cv
import numpy as np


class ExteriorTemporal:
    def __init__(self, exterior, mode):
        if mode not in ("confident", "overlap", "both"):
            raise ValueError(f"Invalid exterior temporal mode {mode!r}")
        self.exterior = np.asarray(exterior, dtype=bool)
        self.height, self.width = self.exterior.shape
        self.low_size = ((self.width + 1) // 2, (self.height + 1) // 2)
        self.low_exterior = cv.resize(self.exterior.astype("uint8"), self.low_size,
                                      interpolation=cv.INTER_NEAREST).astype(bool)
        yy, xx = np.indices(self.exterior.shape, dtype=np.float32)
        self.grid = np.stack((xx, yy), axis=-1)
        yy, xx = np.indices(self.low_exterior.shape, dtype=np.float32)
        self.low_grid = np.stack((xx, yy), axis=-1)
        self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        self.on_interpolation = mode in ("confident", "both")
        self.on_overlap = mode in ("overlap", "both")
        self.kernel = np.ones((3, 3), np.uint8)
        self.key = None
        self.fields = None

    @staticmethod
    def _sample(image, coords, *, border=cv.BORDER_CONSTANT):
        return cv.remap(image, coords, None, cv.INTER_LINEAR, borderMode=border)

    def _gray(self, image):
        small = cv.resize(image, self.low_size, interpolation=cv.INTER_AREA)
        return cv.cvtColor(small, cv.COLOR_BGR2GRAY)

    def _soft_mask(self, mask):
        weights = cv.resize(mask.astype(np.float32), (self.width, self.height),
                            interpolation=cv.INTER_LINEAR)
        weights = cv.GaussianBlur(weights, (5, 5), 0)
        weights[~self.exterior] = 0
        return weights

    def _flow_fields(self, a, b):
        a, b = self._gray(a), self._gray(b)
        change = cv.absdiff(a, b)
        if not np.any((change >= 9) & self.low_exterior):
            return None
        forward = self.flow.calc(a, b, None)
        backward = self.flow.calc(b, a, None)
        magnitude = np.maximum(np.linalg.norm(forward, axis=-1), np.linalg.norm(backward, axis=-1))
        rapid = (magnitude >= 1.25) & (change >= 6) & self.low_exterior
        if not np.any(rapid):
            return None
        rapid = cv.dilate(rapid.astype(np.uint8), self.kernel) > 0
        weight = self._soft_mask(rapid)

        def expand(field, opposite):
            projected = self.low_grid + field
            residual = np.linalg.norm(field + self._sample(opposite, projected), axis=-1)
            dx = projected[..., 0]
            dy = projected[..., 1]
            valid = (dx >= 0) & (dy >= 0) & (dx < self.low_size[0] - 1) & (dy < self.low_size[1] - 1)
            good = (valid & (residual <= .85 + .05 * np.linalg.norm(field, axis=-1))).astype(np.float32)
            dst_size = self.width, self.height
            full = cv.resize(field, dst_size, interpolation=cv.INTER_LINEAR)
            full *= np.array([self.width / self.low_size[0], self.height / self.low_size[1]], dtype=np.float32)
            return full, cv.resize(good, dst_size, interpolation=cv.INTER_LINEAR)

        return expand(forward, backward), expand(backward, forward), weight

    def between(self, a, b, fraction, pair):
        if fraction <= 0:
            return a.copy()
        if fraction >= 1:
            return b.copy()
        original = cv.addWeighted(a, 1 - fraction, b, fraction, 0)
        if not self.on_interpolation:
            return original
        if pair != self.key:
            self.fields = self._flow_fields(a, b)
            self.key = pair
        if self.fields is None:
            return original
        (forward, valid_a), (backward, valid_b), weight = self.fields

        def backward_map(field, amount):
            amount = np.float32(amount)
            guess = self.grid - amount * field
            return self.grid - amount * self._sample(field, guess, border=cv.BORDER_REPLICATE)

        map_a = backward_map(forward, fraction)
        map_b = backward_map(backward, 1 - fraction)
        confident = (self._sample(valid_a, map_a) > .9) & (self._sample(valid_b, map_b) > .9)
        motion = cv.addWeighted(self._sample(a, map_a, border=cv.BORDER_REPLICATE), 1 - fraction,
                                self._sample(b, map_b, border=cv.BORDER_REPLICATE), fraction, 0)
        nearest = a if fraction <= .5 else b
        motion[~confident] = nearest[~confident]
        return self._mix(original, motion, weight)

    @staticmethod
    def _mix(original, candidate, weight):
        # Preserve exact pixels when the exterior motion gate is zero.
        mixed = cv.blendLinear(original, candidate, 1 - weight, weight)
        mixed[weight == 0] = original[weight == 0]
        return mixed

    def overlap(self, previous, current, weight):
        original = cv.addWeighted(previous, 1 - weight, current, weight, 0)
        if not self.on_overlap:
            return original
        different = (cv.absdiff(self._gray(previous), self._gray(current)) >= 18) & self.low_exterior
        if not np.any(different):
            return original
        mask = cv.dilate(different.astype(np.uint8), self.kernel) > 0
        nearer_window = previous if weight <= .5 else current
        return self._mix(original, nearer_window, self._soft_mask(mask))
