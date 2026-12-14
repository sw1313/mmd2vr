
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import stage_vr360 as stage
from vr360_options import style_options
from vr360_order import has_late_reference, opening_order


class OpeningOrderTests(unittest.TestCase):
    def test_first_window_only_and_legacy_jobs_remain_forward(self):
        opts = style_options({})
        self.assertEqual(opening_order(opts, 0), "自动")
        self.assertEqual(opening_order(dict(opts, generation_order="倒序"), 145), "正序")
        self.assertEqual(opening_order(dict(opts, split_shots=False), 0), "正序")
        self.assertEqual(opening_order({}, 0), "正序")
        self.assertEqual(opening_order(dict(opts, outpaint_model="h3"), 0), "正序")
        windows = list(stage.windows(0, 750, 60, 24, opts))
        self.assertEqual([(start, end) for start, end, _ in windows], [(0, 153), (145, 266), (258, 300)])
        short, = stage.windows(0, 375, 60, 24, opts)
        self.assertEqual((short[1], len(short[2])), (150, 153))

    def test_auto_requires_opening_crop_and_late_reference(self):
        ids = list(range(25)) + [24] * 4
        frames = [np.zeros((100, 160, 3), np.uint8)] * len(ids)
        points = np.zeros((7, 2), dtype=np.float32)
        points[[0, 5, 6]] = [(40, 25), (20, 45), (60, 45)]

        def observe(*args):
            return SimpleNamespace(points=points, confidence=np.ones(7))

        def people(i):
            return [[10, 0 if i < 5 else 16, 75, 80]]

        self.assertTrue(has_late_reference(frames, ids, people, observe))
        self.assertFalse(has_late_reference(frames, ids, people,
                         lambda *args: SimpleNamespace(points=points, confidence=np.zeros(7))))
        self.assertFalse(has_late_reference(frames, ids, lambda i: [[10, 16, 75, 80]], observe))
        self.assertFalse(has_late_reference(frames, ids, lambda i: [], observe))

    def test_reverse_uses_one_inference_and_rejoins_source_chronologically(self):
        opts = style_options(dict(union_enabled=False, source_mask_enabled=False,
                                  guide_extension_enabled=False, front_only=True))
        opts.update(generation_fps=24, seed=726391)
        ids = [0, 1, 2]
        frames = [np.full((640, 1280, 3), value, dtype=np.uint8) for value in (23, 91, 168)]
        invalid = np.ones((640, 1280), dtype=bool)
        invalid[120:520, 400:880] = False
        geom = SimpleNamespace(guide=lambda frame: frame, project=lambda frame: int(frame[0, 0, 0]), invalid=invalid)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / "shot-0-0-reverse").touch()

            def infer(instance, temp, guide, uid, count, fps, seed, checkpoint, options):
                np.testing.assert_array_equal(np.load(temp / (uid + "-camera.npy")), ~invalid[:, 256:1024])
                with stage.capture(guide) as cap:
                    values = [int(stage.read(cap)[0, 0, 0]) for _ in range(count)]
                self.assertEqual(values, [168, 91, 23])
                return values

            with (patch.object(stage, "source_frames", return_value=iter(frames)),
                  patch.object(stage, "infer", side_effect=infer) as sample):
                result, originals = stage.generate_window(None, tmp, None, geom, None, 0, 0, ids, opts)
                sample.assert_called_once()
            self.assertEqual(result, originals)
            self.assertFalse((tmp / "shot-0-0-camera.npy").exists())
            self.assertEqual(originals, [23, 91, 168])
