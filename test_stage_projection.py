"""Millisecond Matroska background timestamps must never hold back an SBS frame."""

import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

from stage_vr360 import Geometry
from vr180 import packed_layer_input, projection_args
from vr360_contour import render
from vr360_finish import ExteriorFinish
from vr360_options import CONTROLS


class StageProjectionTests(unittest.TestCase):
    def test_streamed_projection_reports_layer_producer_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            mask = Path(tmp) / "alpha.pgm"
            view = np.zeros((32, 32), dtype=np.uint8)
            view[8:24, 8:24] = 255
            cv.imwrite(str(mask), np.hstack((view, view)))
            drain = [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"]
            plan = {"make_mask": [], "mask": str(mask), "eye": 32, "width": 16,
                    "ten_bit": False, "strength": 1, "project": drain, "encode": drain}

            def produce(writer):
                writer.write(b"test frame")
                raise OSError("test layers failed")

            with self.assertRaisesRegex(OSError, "test layers failed"):
                render(plan, produce=produce)

    def test_packed_detail_keeps_luma_order_and_does_not_rescale_levels(self):
        packed = np.zeros((1280, 1280, 3), dtype=np.uint8)
        packed[640:, :, 0] = 101
        packed[640:, :, 1] = 142
        args, graph = packed_layer_input(Fraction(30000, 1001), "bt709", 0)
        data = subprocess.check_output([
            "ffmpeg", "-v", "error", *args, "-filter_complex", graph + "[pipe_base]nullsink",
            "-map", "[pipe_detail]", "-frames:v", "1", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-",
        ], input=packed.tobytes())
        frame = np.frombuffer(data, dtype=np.uint8)
        y = frame[:1280**2].reshape(1280, 1280)
        np.testing.assert_array_equal(y[:640], 101)
        np.testing.assert_array_equal(y[640:], 142)
        np.testing.assert_array_equal(frame[1280**2:], 128)

    def test_texture_strip_matches_full_panorama_projection(self):
        options = {key: value[1] for key, value in CONTROLS.items()}
        random = np.random.default_rng(283)
        panorama = random.integers(0, 256, (640, 1280, 3), dtype=np.uint8)
        panorama[:320] = cv.GaussianBlur(panorama[:320], (0, 0), 1.5)
        for angle, curve, keep, palette, radius, passes in (
            (75, 0, False, False, 1, 1),
            (100, 50, False, False, 8, 1),
            (110, 100, True, False, 8, 2),
            (110, 100, True, True, 4, 2),
        ):
            with self.subTest(angle=angle, curve=curve, palette=palette):
                geom = Geometry(960, 540, angle, curve, keep)
                finish = ExteriorFinish(geom, {**options, "palette_enabled": palette,
                                               "texture_radius": radius, "texture_passes": passes})
                self.assertEqual(finish.projection_strip is None, palette)
                if palette:
                    offset = np.minimum(np.arange(256) + 8, 255).astype(np.uint8)
                    finish.lut = np.repeat(offset[:, None, None], 3, axis=2)
                expected = cv.remap(finish.apply(panorama), geom.sx, geom.sy,
                                    cv.INTER_CUBIC, borderMode=cv.BORDER_WRAP)
                np.testing.assert_array_equal(finish.project(panorama), expected)

        geom = Geometry(960, 540, 110, 100, True)
        geom.sx -= geom.sx.min() - 0.25
        finish = ExteriorFinish(geom, {**options, "palette_enabled": False})
        self.assertIsNone(finish.projection_strip)
        expected = cv.remap(finish.apply(panorama), geom.sx, geom.sy,
                            cv.INTER_CUBIC, borderMode=cv.BORDER_WRAP)
        np.testing.assert_array_equal(finish.project(panorama), expected)

    def test_cropped_projection_preserves_stereo_yuv_and_full_protection_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for curve, zoom in ((100, 1.0), (0, 1.10)):
                with self.subTest(curve=curve, zoom=zoom):
                    common = [
                        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=384x108:r=24",
                        "-f", "lavfi", "-i", "anullsrc",
                    ]

                    def project(crop):
                        opts = projection_args(
                            192, 108, 110, 192, 24, False, curvature=curve, view_zoom=zoom,
                            keep_center=True, work=work, stage_path="testsrc2=s=384x192:r=24",
                            stereo_stage=True, crop_foreground=crop,
                        )
                        filters = opts[: opts.index("-c:v")]
                        result = subprocess.check_output([
                            *common, "-f", "lavfi", *filters, "-frames:v", "3",
                            "-pix_fmt", "yuv420p", "-f", "rawvideo", "-",
                        ])
                        return result, (work / "curve_alpha.pgm").read_bytes(), (work / "curve_x.pgm").stat().st_size

                    full, mask, size = project(False)
                    cropped, cropped_mask, cropped_size = project(True)
                    self.assertLess(cropped_size, size)
                    self.assertEqual(cropped_mask, mask)
                    self.assertEqual(cropped, full)

    def test_background_keeps_foreground_frame_order(self):
        for rate in (Fraction(30), Fraction(30000, 1001)):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                count = 21
                geometry = (128, 64)
                levels = (32 + np.arange(count) * 9).astype("uint8")
                pixels = np.broadcast_to(
                    levels[:, None, None], (count, *geometry[::-1])
                )
                stereo = work / "master.nut"
                # NUT preserves exact rational frame times. The background uses a millisecond time base.
                cmd = [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-s",
                    "128x64",
                    "-pix_fmt",
                    "gray",
                    "-r",
                    str(rate),
                    "-i",
                    "-",
                    "-c:v",
                    "ffv1",
                    str(stereo),
                ]
                subprocess.run(cmd, input=pixels.tobytes(), check=True)
                stage = work / "stage.mkv"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=white:s=96x96:r={rate}",
                        "-frames:v",
                        str(count),
                        "-c:v",
                        "ffv1",
                        str(stage),
                    ],
                    check=True,
                )
                for curve, zoom in ((0, 1.0), (50, 1.0), (0, 1.10), (100, 1.10)):
                    options = projection_args(
                        64,
                        64,
                        100,
                        96,
                        rate,
                        False,
                        curvature=curve,
                        view_zoom=zoom,
                        keep_center=True,
                        work=work,
                        stage_path=stage,
                    )
                    dest = work / f"projected-{curve}-{zoom}.mp4"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-i",
                            str(stereo),
                            "-f",
                            "lavfi",
                            "-i",
                            "anullsrc",
                            *options[: options.index("-c:v")],
                            "-c:v",
                            "libx264",
                            "-qp",
                            "0",
                            str(dest),
                        ],
                        check=True,
                    )
                    raw = subprocess.check_output(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-i",
                            str(dest),
                            "-pix_fmt",
                            "gray",
                            "-f",
                            "rawvideo",
                            "-",
                        ]
                    )
                    frames = np.frombuffer(raw, np.uint8).reshape(-1, 96, 192)
                    for x in (48, 144):
                        np.testing.assert_allclose(frames[:, 48, x], levels, atol=2)
                    meta = json.loads(
                        subprocess.check_output(
                            [
                                "ffprobe",
                                "-v",
                                "error",
                                "-show_streams",
                                "-of",
                                "json",
                                str(dest),
                            ]
                        )
                    )
                    self.assertEqual(
                        Fraction(meta["streams"][0]["avg_frame_rate"]), rate
                    )


if __name__ == "__main__":
    unittest.main()
