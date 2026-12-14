import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import vr360_multi as multi
from vr360_portrait import Observation
from vr360_options import style_options


def person(t, x, torso=100, cropped=False):
    im = np.zeros((540, 960, 3), np.uint8)
    points = np.zeros((133, 2), np.float32)
    conf = np.ones(133, np.float32)
    points[0] = [x, 50]
    for part, y in [(5, 110), (11, 110 + torso), (13, 210 + torso), (15, 310 + torso)]:
        points[part : part + 2] = [[x + 20, y], [x - 20, y]]
    if cropped:
        points[:, 1] -= 110 + torso
        conf[:11] = conf[23:91] = 0
    obs = Observation(t, im, points, conf)
    return multi.Person(
        (x - 60, 0 if cropped else 20, 120, 220 if cropped else 470), obs
    )


class MultiReferenceTest(unittest.TestCase):
    def test_body_ratio_is_per_track_and_ignores_clipped_hips(self):
        for length in (85, 120):
            cut = person(0, 300, length, True)
            q = [cut] + [person(t, 300, length) for t in range(1, 6)]
            ratio = multi.proportions(q)
            self.assertAlmostEqual(ratio[0], length / 100, places=5)
            cut.p[11:13, 1] = 3
            center, unit, angle = multi.target(cut, ratio)
            np.testing.assert_allclose(center, [300, -length], atol=0.001)
            self.assertAlmostEqual(unit, length, places=4)
            self.assertEqual(angle, 0)
            cut.c[15:17] = 0
            self.assertIsNone(multi.target(cut, ratio))

    def test_assignment_and_ambiguous_crossing(self):
        qs = multi.track(
            [
                (0, [person(0, 200), person(0, 300)]),
                (1, [person(1, 290), person(1, 210)]),
                (2, [person(2, 250), person(2, 250)]),
            ],
            10,
        )
        self.assertEqual(
            [[p.center[0] for p in q] for q in qs],
            [[200, 210], [300, 290], [250], [250]],
        )

    def test_pose_choice_rejects_back_and_avoids_tilt(self):
        cut = [person(t, 400, cropped=True) for t in range(4)]
        donor = person(4, 400)
        donor.shoulder[0] += 27
        other = person(5, 400)
        other.front = False
        self.assertIsNone(multi.upper(cut + [donor, other], 10))
        upright = person(6, 400)
        selected, samples = multi.upper(cut + [donor, other, upright], 10)
        self.assertIs(selected, upright)
        self.assertEqual(len(samples), 4)

    def test_projection_conflicts_and_roundtrip(self):
        h, w = 80, 160
        y, x = np.mgrid[:h, :w].astype("f")
        geom = SimpleNamespace(px=x, py=y, invalid=(y < 30))

        def guide(x, channel):
            im = np.zeros((40, 40, 3), "u1")
            im[:, :, channel] = 200
            return (
                im,
                np.ones((40, 40), "f"),
                np.array([20, 20]),
                20,
                np.array([[0, x, 20, 20, 0], [10, x, 20, 20, 0.1]]),
                0.8,
            )

        g = multi.Guidance([guide(48, 0), guide(72, 1)], 10)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "guide.npz"
            g.save(path)
            g = multi.Guidance.load(path)
        im = np.full((h, w, 3), 20, "u1")
        weights = np.full((20, 28), 0.10, "f")
        self.assertFalse(g.apply(im, geom, 11, weights))
        self.assertTrue(g.apply(im, geom, 5, weights))
        self.assertTrue(np.all(im[30:] == 20))
        self.assertTrue(np.all(im[20, 60] == 20))
        self.assertGreater(im[20, 44, 0], 100)
        self.assertGreater(im[20, 76, 1], 100)
        self.assertGreater(weights.max(), 0.5)

    def test_switches_and_single_person_fallback(self):
        self.assertTrue(style_options({})["multi_reference"])
        self.assertFalse(style_options(dict(multi_reference=False))["multi_reference"])
        self.assertNotIn("multi_reference", style_options(dict(outpaint_model="h3")))
        args = (
            [np.zeros((90, 160, 3))] * 12,
            list(range(12)),
            [[(20, 0, 30, 60)]] * 12,
            None,
            24,
        )
        with patch.object(multi.Base, "plan", return_value="single") as base:
            planner = multi.Planner(None, None, 0, None, 24)
            self.assertEqual(planner.plan(*args), "single")
            planner.single_enabled = False
            self.assertIsNone(planner.plan(*args))
            base.assert_called_once()

    def test_no_crop_skips_pose(self):
        planner = multi.Planner(None, None, 0, None, 24)
        frames = [np.zeros((90, 160, 3))] * 12
        boxes = [[(20, 12, 30, 60), (80, 12, 30, 60)]] * 12
        self.assertIsNone(planner.plan(frames, list(range(12)), boxes, None, 24))
