"""Record iw3 camera rays at the four source borders and extend them into VR180."""
from pathlib import Path
import struct
import sys

import cv2 as cv
import numpy as np


def border_positions(length, samples):
    # 4 pixels inside the long-side-960 source, in quarter-resolution flow coordinates.
    lo = np.float32(min(4.5 / length, .5)) * samples - .5
    return np.clip([lo, samples - 1 - lo], 0, samples - 1)


def border_indices(width, height):
    w, h = width // 4, height // 4
    scale = 960 / max(width, height)
    cols = np.floor(border_positions(round(width * scale), w)).astype(int)
    rows = np.floor(border_positions(round(height * scale), h)).astype(int)
    # Store the two rows/columns needed for the same bilinear samples as a dense field.
    return np.stack([np.concatenate([
        *(np.arange(w) + min(y + i, h - 1) * w for y in rows),
        *(np.arange(h) * w + min(x + i, w - 1) for x in cols),
    ]) for i in (0, 1)])


def run(output, source, args):
    import torch
    from torch.nn import functional as F
    from iw3 import utils

    original = utils.apply_divergence_nn_LR
    indices = None
    count = 0

    def capture(model, c, *a, **kw):
        nonlocal indices, count
        batch, channels, height, width = c.shape
        ramp = torch.linspace(0, 1, width, device=c.device, dtype=c.dtype)
        ramp = ramp.reshape(1, 1, 1, width).expand(batch, 1, height, width)
        eyes = original(model, torch.cat((c, ramp), dim=1), *a, **kw)
        dims = height // 4, width // 4
        if indices is None:
            indices = torch.as_tensor(border_indices(width, height).flatten(), device=c.device, dtype=torch.long)
            stream.write(struct.pack("<II", *dims))

        def strips(image):
            field = F.interpolate(image, size=dims, mode="bilinear", align_corners=False)
            return field.flatten(2).index_select(2, indices)

        shifts = torch.cat([strips(eye[:, -1:]) for eye in eyes], dim=1) - strips(ramp)
        stream.write(shifts.float().cpu().numpy().tobytes())
        count += batch
        return tuple(eye[:, :channels].contiguous() for eye in eyes)

    with output.open("wb") as stream:
        utils.apply_divergence_nn_LR = capture
        try:
            if source == "-":
                from nunif.utils.video import pyav_init_cuda_primary_context
                from iw3.cli import main
                sys.argv = ["iw3", *args]
                pyav_init_cuda_primary_context()
                main()
            else:
                from iw3_rgb_stream import run_iw3
                run_iw3(Path(source), args)
        finally:
            utils.apply_divergence_nn_LR = original
    print(f"VR180 逐眼边缘视差 {count} 帧", flush=True)


def pack(points):
    return np.pad(points, ((0, -len(points) % 256), (0, 0)), mode="edge").reshape(-1, 256, 2)


class ExteriorDisparity:
    def __init__(self, stream, geom, extent):
        self.stream = stream
        self.width, height = geom.size
        self.outer = geom.outer
        distance = cv.distanceTransform(geom.outer.astype("uint8"), cv.DIST_L2, 5)
        self.y, self.x = y, x = np.where((distance > 0) & (distance < extent))
        self.fade = np.clip((extent - distance[y, x]) / (extent * 4 / 7), 0, 1)
        self.fade *= self.fade * (3 - 2 * self.fade)
        self.mx, my = geom.mx[y, x], geom.my[y, x]
        self.axis = geom.mx[geom.mx.shape[0] // 2]
        self.screen = np.arange(len(self.axis))
        self.history = [None, None]
        h, w = struct.unpack("<II", stream.read(8))
        self.columns = 2 * (w + h)
        left, right = border_positions(self.width, w)
        top, bottom = border_positions(height, h)
        u = (np.clip(self.mx, 4, self.width - 5) + .5) / self.width * w - .5
        v = (np.clip(my, 4, height - 5) + .5) / height * h - .5
        side = (self.mx < -.5) | (self.mx > self.width - .5)
        # Quantize in the original coordinate system before adding strip offsets.
        # Otherwise float32 rounding can change OpenCV's 1/32-pixel interpolation bin.
        qu, qv = [np.rint(t * cv.INTER_TAB_SIZE) / cv.INTER_TAB_SIZE for t in (u, v)]
        col = np.where(side, 2 * w + (self.mx > 0) * h + qv, (my > 0) * w + qu)
        row = np.where(side, qu - np.where(self.mx > 0, np.floor(right), np.floor(left)),
                       qv - np.where(my > 0, np.floor(bottom), np.floor(top)))
        if len(x):
            self.coords = pack(np.stack([col, row], axis=-1).astype("f"))

    def prepare(self, reset):
        record = self.stream.read(4 * 2 * 2 * self.columns)
        if len(record) != 16 * self.columns:
            raise ValueError("逐眼视差帧数不足，请核对原片和双眼视频帧数")
        if not len(self.x):
            return
        fields = np.frombuffer(record, "<f4").reshape(2, 2, self.columns)
        samples = cv.remap(fields.transpose(1, 2, 0), self.coords, None, cv.INTER_LINEAR)
        self.shifts = samples.reshape(-1, 2)[:len(self.x)] * self.width
        if reset:
            self.history = [None, None]

    def apply(self, eye, frame, background):
        if not len(self.x):
            return
        shift = self.shifts[:, eye]
        last = self.history[eye]
        if last is not None:
            shift += np.clip(1 - abs(shift - last) / .85, 0, 1) * .36 * (last - shift)
        self.history[eye] = shift
        sx = np.interp(self.mx + shift * self.fade, self.axis, self.screen).astype("f")
        x0 = np.floor(sx).astype(int).clip(0, len(self.axis) - 2)
        ok = self.outer[self.y, x0] & self.outer[self.y, x0 + 1]
        coords = pack(np.stack((sx, self.y.astype("f")), axis=-1))
        pixels = cv.remap(background, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        frame[self.y[ok], self.x[ok]] = pixels.reshape(-1, 3)[:len(ok)][ok]


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
