import importlib.util
import tempfile
import unittest
from pathlib import Path

import av
import cv2 as cv
import numpy as np
import torch

from vr360_decode import GuideCapture


class GuideTest(unittest.TestCase):
    def test_tagged_yuv_is_decoded_with_reference_matrix_after_seek(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "guide.mkv"
            expected = []
            with av.open(str(path), "w") as out:
                video = out.add_stream("ffv1", rate=30)
                video.width, video.height, video.pix_fmt = 96, 64, "yuv420p"
                video.codec_context.colorspace = 1  # BT.709
                for i in range(30):
                    yuv = np.full((96, 96), 80 + i * 3, dtype=np.uint8)
                    yuv[64:80], yuv[80:] = 165, 100
                    frame = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
                    expected.append(frame.reformat(format="bgr24", src_colorspace="ITU601").to_ndarray())
                    out.mux(video.encode(frame))
                out.mux(video.encode())
            reader = GuideCapture(path)
            try:
                for i in (0, 1, 9, 26, 15, 15, 0, 29):
                    self.assertTrue(reader.set(cv.CAP_PROP_POS_FRAMES, i))
                    ok, actual = reader.read()
                    self.assertTrue(ok)
                    np.testing.assert_array_equal(actual, expected[i])
                self.assertFalse(reader.grab())
            finally:
                reader.release()


@unittest.skipUnless(torch.cuda.is_available() and hasattr(torch.cuda, "_compile_kernel"), "requires CUDA NVRTC")
class NoiseTest(unittest.TestCase):
    def test_reference_sequence_across_grid_boundaries(self):
        path = Path(__file__).parent / "comfy_nodes/vr360_nodes/portable_noise.py"
        spec = importlib.util.spec_from_file_location("portable_noise", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        x = torch.empty((1, 1, 740608), device="cuda")
        draw = module.reference_draw(x, 726394)
        # Golden samples from the native desktop generator. Cover the first
        # lane, stride boundary, Philox counter increment and final partial group.
        expected = {
            0: [-1.0695771, -1.5071299, 1.1198702, 1.0339301, 0.06529165, -0.08565777],
            1: [0.01013130, 1.1265001, -1.0420163, 0.00991734, -1.1307565, 1.7764826],
            6: [-0.18913761, 1.1273835, 0.67905778, 1.1951637, 0.62225646, -0.58735186],
        }
        for i in range(7):
            noise = draw(None, None)
            if i in expected:
                values = noise.flatten()[[0, 52224, 107519, 107520, 430080, 740607]]
                np.testing.assert_allclose(values.cpu().numpy(), expected[i], atol=1e-6)
