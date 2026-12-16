"""Regression checks for short zooms using synthetic points; no model downloads."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from vr360_options import style_options
from vr360_zoom import ShortZoom, apply, body_chart, load, register


class ShortZoomTest(unittest.TestCase):
    def test_switch(self):
        self.assertTrue(style_options({})["zoom_reference"])
        self.assertFalse(style_options({"zoom_reference": False})["zoom_reference"])
        self.assertNotIn("zoom_reference", style_options({"outpaint_model": "h3"}))

    def test_reject_scene_change_and_background_features(self):
        xy = np.float32(
            [(x, y) for x in range(200, 501, 60) for y in range(20, 150, 30)]
        )
        keys = np.eye(len(xy), dtype="f")
        actor = np.ones(len(xy), bool)
        target = (xy * 1.35 + [15, -5]).astype("f")
        dst = (target, keys, actor)
        mat, count = register((xy, keys, actor), dst)
        self.assertEqual(count, len(xy))
        np.testing.assert_allclose(mat[:2, :2], np.eye(2) * 1.35, atol=0.001)
        self.assertIsNone(register((xy, keys, ~actor), dst))
        self.assertIsNone(register((xy, keys, actor), (2.3 * target, keys, actor)))
        self.assertIsNone(register((xy, keys, actor), (target, keys[::-1], actor)))

    def test_rim_and_order_across_top_band(self):
        for h, w, f in [(540, 960, 336), (720, 1280, 640), (720, 720, 440)]:
            axis = 0.56 * w
            lat = np.linspace(np.arctan2(h / 2, f), np.deg2rad(89.5), 160)
            x, pitch = np.meshgrid(axis + f * np.linspace(-1.55, 1.55, 121), lat)
            y = (h - 1) * 0.5 - f * np.tan(pitch)
            u, v = body_chart(x, y, (h, w), axis, f)
            np.testing.assert_allclose(u[0], x[0], atol=0.001)
            np.testing.assert_allclose(v[0], -0.5, atol=0.001)
            self.assertTrue(np.all(np.diff(u, axis=1) > 0))
            self.assertTrue(np.all(np.diff(v, axis=0) < 0))
            # The mapping is orientation-preserving even off axis.
            uy, ux = np.gradient(u)
            vy, vx = np.gradient(v)
            self.assertTrue(np.all(ux * vy - uy * vx < 0))

    def test_close_up_can_leave_most_of_the_head_outside(self):
        h, w, f = 540, 960, 336
        axis = 480
        # Virtual source distance measured from the upper border.
        pitch = np.radians([80, 89.99])
        height = (h - 1) / 2 - f * np.tan(pitch)
        _, v = body_chart(np.full_like(height, axis), height, (h, w), axis, f)
        self.assertLess(v[0], -360)  # shoulders are already visible
        self.assertGreater(v[1], -600)  # the face cannot be squeezed in
        _, v = body_chart(np.array([axis]), np.array([-0.51]), (h, w), axis, f)
        self.assertAlmostEqual(v[0], -0.51, places=5)

    def test_donor_covers_the_side_of_a_close_up(self):
        from stage_vr360 import Geometry
        from vr360_zoom import shoulder_projection

        geom = Geometry(960, 540, 110, 100, True)
        yy, xx = np.where(geom.invalid & (geom.py < -0.5) & (abs(geom.px) < 9000))
        rows, cols, u, v, rim = shoulder_projection(
            geom, yy, xx, geom.px[yy, xx], geom.py[yy, xx], (540, 960), 510, geom.focal
        )
        self.assertTrue(geom.invalid[rows, cols].all())
        self.assertTrue(np.isfinite(u).all() and np.isfinite(v).all())
        self.assertTrue((rim >= 0).all() and (rim <= 1).all())
        upper = rows == 75
        self.assertGreater(np.ptp(cols[upper]), 590)
        self.assertTrue(np.all(np.diff(cols[upper]) == 1))

    def test_collar_match_does_not_copy_over_face(self):
        from vr360_zoom import align_collar

        src = np.full((216, 384, 3), 155, dtype="u1")
        uv = np.zeros((8, 8, 2), "f")
        yy, xx = np.arange(3), np.arange(3)
        rgb = np.zeros((3, 3), dtype="u1")
        new = align_collar(
            src,
            src,
            np.eye(3),
            np.full(3, 190.0),
            np.zeros(3),
            np.array([-0.1, 0.08, 0.65]),
            uv,
            yy,
            xx,
            rgb,
        )
        np.testing.assert_array_equal(new[:2], rgb[:2])
        np.testing.assert_array_equal(new[-1], [155] * 3)

    def test_different_actor_or_visible_head_is_skipped(self):
        zoom = ShortZoom.__new__(ShortZoom)
        zoom.pose = Mock(return_value=None)
        self.assertIsNone(zoom.plan(1, None))
        zoom.pose.return_value = (None, True, (0, 0, 0, 0))
        self.assertIsNone(zoom.plan(2, None))

    def test_padded_frames_are_planned_once_and_only_matched_pixels_change(self):
        zoom = ShortZoom.__new__(ShortZoom)
        zoom.planner = True
        zoom.plan = Mock(
            return_value=(
                np.array([8]),
                np.array([40]),
                np.uint8([[70, 80, 90]]),
                np.ones(1, "f"),
            )
        )
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            self.assertFalse(load(tmp, "none"))
            zoom.prepare(tmp, "w", [3] * 9, None)
            zoom.plan.assert_called_once_with(3, None)
            data = load(tmp, "w")
            image = np.zeros((64, 128, 3), "u1")
            weight = np.zeros((20, 40), "f")
            apply(image, data, 4, weight)
            self.assertFalse(image.any())
            apply(image, data, 3, weight)
            self.assertEqual(np.count_nonzero(image), 3)
            self.assertTrue(weight.max() > 0)
            np.testing.assert_array_equal(image[8, 40], [70, 80, 90])
