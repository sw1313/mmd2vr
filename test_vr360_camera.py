from io import BytesIO
import json
from pathlib import Path
import struct
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np

import stage_vr360 as stage
from vr360_disparity import ExteriorDisparity, border_indices, pack
from vr360_options import CAMERA_FIELDS, style_options


class CameraLockTests(unittest.TestCase):
    def test_background_only_for_a_continuation_with_d4_and_overlap(self):
        opts = dict(camera_lock=True, background_lock=True, generation_fps=24,
                    opening_window_frames=153, window_frames=121, window_overlap=8)
        self.assertIsNone(stage.shot_backdrop([0, 240, 480], 60, opts))
        for change in (dict(camera_lock=False), dict(camera_lock_strength=0),
                       dict(background_lock=False), dict(window_overlap=0)):
            self.assertIsNone(stage.shot_backdrop([0, 600], 60, {**opts, **change}))
        with TemporaryDirectory() as tmp, patch.object(stage, "model_dirs", return_value={"loras": Path(tmp)/"loras"}):
            models = Path(tmp)/"detectors"
            models.mkdir()
            for name in ("isnetis.onnx", "person.onnx"):
                (models/name).touch()
            plan = stage.shot_backdrop([0, 600, 840], 60, opts)
            self.assertEqual(plan.next_starts, {(0, 0): 145})
            self.assertEqual(plan.capture_from(0, 0, 153), 128)
            self.assertEqual(plan.capture_from(1, 0, 97), 97)

    def test_background_tracks_time_order_and_resets_at_a_cut(self):
        from vr360_backdrop import ShotBackdrop
        with TemporaryDirectory() as tmp, patch("vr360_backdrop.cv.imread", side_effect=lambda path: int(path)):
            plan = ShotBackdrop(Path(tmp), False, {(0, 0): 145})
            plan.remember(0, 0, list(range(128, 153)), list(range(153)))
            self.assertEqual(plan.capture_from(0, 145, 81), 0)
            arr = np.arange(81, dtype=np.uint8)
            out = Path(tmp) / "plate.npz"
            with patch("vr360_backdrop.build", return_value=(arr, arr)) as build:
                plan.prepare(out, list(range(145, 226)), None, True)
                source, _, split, ref, anchors, *_ = build.call_args.args
                self.assertEqual(source, list(range(128, 226)))
                self.assertEqual((split, ref, anchors[0], anchors[24]), (17, 24, 128, 152))
                with np.load(out) as data:
                    np.testing.assert_array_equal(data["alpha"], arr[::-1])
                    np.testing.assert_array_equal(data["img"], arr[::-1])
            plan.remember(0, 0, list(range(128, 153)), list(range(153)))
            self.assertEqual(plan.capture_from(1, 0, 81), 81)
            self.assertIsNone(plan.previous)

    def test_target_before_optional_union_and_audio(self):
        for union in (False, True):
            for audio in (False, True):
                for enabled, strength in ((True, 1.), (True, 0.), (False, 1.)):
                    with self.subTest(union=union, audio=audio, enabled=enabled, strength=strength):
                        graph = json.loads(Path(stage.__file__).with_name("vr360_graph.json").read_bytes())
                        opts = style_options(dict(union_enabled=union, joint_audio=audio, source_mask_enabled=False,
                                                  camera_lock=enabled, camera_lock_strength=strength))
                        if union:
                            stage.add_guide(graph, "shot", opts)
                        stage.apply_inference_controls(graph, "shot", opts)
                        video = (graph["15"]["inputs"]["video_latent"] if audio
                                 else graph["20"]["inputs"]["latent_image"])
                        if union:
                            self.assertEqual(video, ["depth_guide", 2])
                            video = graph["depth_guide"]["inputs"]["latent"]
                        if enabled and strength:
                            self.assertEqual(video, ["camera_lock", 0])
                            lock = graph["camera_lock"]["inputs"]
                            self.assertEqual(lock["name"], "shot-camera.npy")
                            self.assertEqual(lock["latent"], ["13", 2])
                            self.assertEqual(lock["camera"], ["11", 0])
                        else:
                            self.assertNotIn("camera_lock", graph)
                            self.assertEqual(video, ["13", 2])

    def test_h3_uses_only_stereo(self):
        h3 = style_options({"outpaint_model": "h3"})
        self.assertTrue(set(CAMERA_FIELDS).isdisjoint(h3))
        self.assertTrue(h3["stereo_extension"])
        self.assertFalse(stage.use_camera_lock({}))

    def test_strip_sampling_matches_dense_field(self):
        rng = np.random.default_rng(83)
        for width, height in [(2560, 1440), (3840, 2160), (1920, 1080), (1920, 800), (720, 1280), (1024, 1024)]:
            with self.subTest(size=(width, height)):
                w, h = width // 4, height // 4
                a, b = (round(m * 960 / max(width, height)) for m in (width, height))
                geom = stage.Geometry(a, b, 110, 100, True)
                field = rng.random((2, h, w), dtype="f")
                chunk = field.reshape(2, -1)[:, border_indices(width, height)]
                f = ExteriorDisparity(BytesIO(struct.pack("<II", h, w) + chunk.tobytes()), geom, 56)
                f.prepare(True)
                ix = (np.clip(f.mx, 4, a - 5) + .5) / a
                iy = (np.clip(geom.my[f.y, f.x], 4, b - 5) + .5) / b
                coords = pack(np.stack([ix * w - .5, iy * h - .5], -1).astype("f"))
                dense = cv.remap(field.transpose(1, 2, 0), coords, None, cv.INTER_LINEAR)
                # Vertical strips transpose the float32 interpolation order.
                np.testing.assert_allclose(f.shifts, dense.reshape(-1, 2)[:len(ix)] * a, rtol=0, atol=.00025)
                bg = rng.integers(0, 256, (*geom.outer.shape, 3), dtype="uint8")
                for eye in (0, 1):
                    result = bg.copy()
                    f.apply(eye, result, bg)
                    np.testing.assert_array_equal(result[~geom.outer], bg[~geom.outer])
                with self.assertRaises(ValueError):
                    f.prepare(False)
