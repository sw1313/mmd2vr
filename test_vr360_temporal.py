import unittest

import cv2 as cv
import numpy as np

from vr360_temporal import ExteriorTemporal


class ExteriorTemporalTests(unittest.TestCase):
    def test_rapid_translation_reduces_interpolation_ghost(self):
        a = np.zeros((144, 160, 3), dtype=np.uint8)
        pattern = np.random.default_rng(12).integers(90, 250, (28, 25, 3), dtype=np.uint8)
        a[42:70, 30:55] = pattern
        b = np.roll(a, 12, axis=1)
        expected = np.roll(a, 6, axis=1)
        mask = np.ones(a.shape[:2], dtype=bool)
        mask[:, 96:] = False
        a[10:20, 110:120] = 120
        temporal = ExteriorTemporal(mask, "confident")
        actual = temporal.between(a, b, np.float64(.5), (0, 1))
        baseline = cv.addWeighted(a, .5, b, .5, 0)
        region = np.s_[40:72, 31:68]
        self.assertLess(cv.absdiff(actual, expected)[region].mean(), cv.absdiff(baseline, expected)[region].mean())
        np.testing.assert_array_equal(actual[~mask], baseline[~mask])
        np.testing.assert_array_equal(temporal.between(a,b,0,(0,1)), a)
        np.testing.assert_array_equal(temporal.between(a,b,1,(0,1)), b)

    def test_overlap_uses_nearer_window_only_where_exterior_differs(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[16:48, 16:48] = True
        original = np.full((64, 64, 3), 80, dtype=np.uint8)
        current = np.full_like(original, 180)
        temporal = ExteriorTemporal(mask, "overlap")
        output = temporal.overlap(original, current, .4)
        baseline = cv.addWeighted(original,.6,current,.4,0)
        np.testing.assert_array_equal(output[~mask], baseline[~mask])
        np.testing.assert_array_equal(output[25:35,25:35], original[25:35,25:35])
        np.testing.assert_array_equal(temporal.between(original,current,.4,(1,2)), baseline)
