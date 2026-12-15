"""Decode model references identically on desktop and the worker."""

import av
import cv2 as cv


class GuideCapture:
    """Frame-indexed access for the CFR guide clip and source reference picks."""

    def __init__(self, path):
        self.container = av.open(str(path))
        self.stream = self.container.streams.video[0]
        self.stream.thread_count = 3
        self.rate = self.stream.average_rate or self.stream.guessed_rate
        self.frames = self.container.decode(self.stream)
        self.position = 0
        self.seek_target = None

    def release(self):
        self.container.close()

    def set(self, prop, index):
        if prop != cv.CAP_PROP_POS_FRAMES:
            raise ValueError(prop)
        index = int(index)
        if self.position <= index <= self.position + 8 or not self.rate:
            if index < self.position:
                self._seek(0)
            while self.position < index:
                if not self.grab():
                    return False
        else:
            self._seek(index)
        return True

    def _seek(self, index):
        start = self.stream.start_time or 0
        pts = start + (int(index / self.rate / self.stream.time_base) if index else 0)
        self.container.seek(pts, stream=self.stream, backward=True)
        self.frames = self.container.decode(self.stream)
        self.position = index
        self.seek_target = index or None

    def _next(self):
        for frame in self.frames:
            if self.seek_target is not None and frame.pts is not None:
                elapsed = (frame.pts - (self.stream.start_time or 0)) * frame.time_base
                if round(elapsed * self.rate) < self.seek_target:
                    continue
            self.seek_target = None
            self.position += 1
            return frame
        return None

    def grab(self):
        return self._next() is not None

    def read(self):
        frame = self._next()
        if frame is None:
            return False, None
        # Match the original desktop VideoCapture conversion even for clips
        # tagged BT.709. Never apply this transform to protected stereo pixels.
        bgr = frame.reformat(format="bgr24", src_colorspace="ITU601")
        return True, bgr.to_ndarray()
