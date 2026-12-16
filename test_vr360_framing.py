"""Inputs are synthetic. Check the visible boundary and clipping for each reference."""

import unittest
import numpy as np

from stage_vr360 import Geometry
from vr360_framing import _continue_axis, prompt, reference_coords, vertical_step
from vr360_multi import Guidance
from vr360_options import style_options
from vr360_sheet import stereographic, reference_prompt


class NaturalFramingTests(unittest.TestCase):
    def test_scale_at_all_four_edges(self):
        for n in (540, 960):
            a = np.array([n - 1 - 1e7, -0.51, -0.5, 0, n - 1, n - 0.5, n - 0.49, 1e7])
            b = _continue_axis(a, n, 336)
            np.testing.assert_allclose(a[1:-1], b[1:-1], atol=0.00001)
            self.assertTrue(np.all(np.diff(b) > 0))
            self.assertAlmostEqual(b[0] + b[-1], n - 1)
            self.assertLess(abs(b[0]), 2 * n)

    def test_visible_area_unchanged_and_back_ignored(self):
        g = Geometry(960, 540, 110, 100, True)
        self.assertIs(reference_coords(g)[0], g.px)
        g.natural_framing = True
        px, py = reference_coords(g)
        self.assertIsNot(px, g.px)
        self.assertIs(px, reference_coords(g)[0])
        for orig, ref in ((g.px, px), (g.py, py)):
            np.testing.assert_array_equal(orig[~g.invalid], ref[~g.invalid])
        self.assertTrue(np.all(px[:, :320] < -100000))
        self.assertTrue(np.all(px[:, 960:] < -100000))
        sheet = stereographic(g, 110, 100, True)
        u, v = reference_coords(sheet)
        self.assertIsNot(u, px)
        np.testing.assert_array_equal(u[~sheet.invalid], sheet.px[~sheet.invalid])
        self.assertTrue(np.all(u[sheet.id_rays[..., 2] <= 0] < -100000))

    def test_scale_is_independent_of_headroom(self):
        self.assertEqual(vertical_step(2, 90, 400, True), 0.5)
        self.assertEqual(vertical_step(2, 90, 150, True), 0.5)
        self.assertLess(vertical_step(2, 90, 400, False), 0.25)

    def test_beyond_top_and_bottom_does_not_squeeze_into_frame(self):
        g = Geometry(960, 540, 110, 100, True)
        refs = []
        for y in (-680, 1220):
            track = np.array([[10, 480, y, 100, 0], [20, 480, y, 100, 0]])
            refs.append((None, np.ones((110, 110), "f"), [55, 55], 100, track, 1))
        guides = Guidance(refs, 24)
        self.assertEqual(len(list(guides.placements(g, 15))), 2)
        g.natural_framing = True
        self.assertFalse(list(guides.placements(g, 15)))

    def test_partial_feet_and_faces_are_kept_separate(self):
        g = Geometry(960, 540, 110, 100, True)
        g.natural_framing = True
        items = []
        for i, y in enumerate((-470, 1010)):
            patch = np.zeros((100, 100, 3), "u1")
            patch[..., i] = 200
            track = np.array([[0, 480, y, 100, 0], [12, 480, y, 100, 0]])
            items.append((patch, np.ones((100, 100), "f"), [50, 50], 100, track, 1))
        guides = Guidance(items, 24)
        im = np.zeros((*g.invalid.shape, 3), "u1")
        self.assertTrue(guides.apply(im, g, 6, np.zeros((20, 40), "f")))
        self.assertFalse(im[~g.invalid].any())
        self.assertTrue(im[:320, :, 0].any() and im[320:, :, 1].any())
        self.assertFalse(im[:320, :, 1].any() or im[320:, :, 0].any())

    def test_high_latitudes_do_not_stretch_toward_the_pole(self):
        g = Geometry(960, 540, 110, 100, True)
        g.natural_framing = True
        px, py = reference_coords(g)
        for original, actual in ((g.px, px), (g.py, py)):
            far = np.abs(original - 320) > 1800
            far[:, :320] = far[:, 960:] = False
            np.testing.assert_array_equal(original[far], actual[far])
        self.assertGreater(abs(float(py[1, 640] - py[16, 640])), 1000)

    def test_text_and_switch(self):
        self.assertTrue(style_options({})["natural_framing"])
        self.assertFalse(style_options(dict(natural_framing=False))["natural_framing"])
        text = prompt("custom description")
        self.assertTrue(text.startswith("custom description"))
        for rear in (False, True):
            t = reference_prompt(dict(prompt=text, natural_framing=True), rear)
            self.assertEqual(t.count(text), 1)
            self.assertEqual("from behind" in t, rear)
            self.assertIn("where visible", t)
        self.assertIn(
            "facial features", reference_prompt(dict(prompt="x", natural_framing=False))
        )

    def test_sheet_selection_reaches_sampler_options(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import MagicMock, patch
        import stage_vr360 as pipeline

        opts = dict(style_options({}), outpaint_model="ltx2", prompt="A dancer",
                    character_sheet=True, match_stage=False, union_enabled=False,
                    seam_luma=False, natural_framing=True)
        job = dict(rel="test.mp4", vr360=opts)
        db = MagicMock()
        db.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = [
            json.dumps(job)
        ]

        def choose_sheet(tmp, src, root, geom, edges, rate, spec, angle, warps):
            spec["vr360"]["_sheet_refs"] = {"0": "dancer.png"}

        class Selected(Exception):
            pass

        with (
            TemporaryDirectory() as tmp,
            patch.object(pipeline.engine, "db", db),
            patch.object(pipeline.engine, "source", return_value=Path("test.mp4")),
            patch.object(pipeline, "model_dirs", return_value={"loras": tmp}),
            patch.object(pipeline, "resolve_outpaint_weights"),
            patch.object(pipeline, "optimization_default", return_value=False),
            patch.object(pipeline, "small_clip", return_value=(None, (960, 540), [0, 85])),
            patch.object(pipeline, "shot_backdrop"),
            patch.object(pipeline.vr360_sheet, "prepare", side_effect=choose_sheet),
            patch.object(pipeline, "configure_continuity", side_effect=Selected) as before_sampling,
            self.assertRaises(Selected),
        ):
            pipeline.render(Path(tmp), "example", 960, 110, 30)
        actual = before_sampling.call_args.args[0]
        self.assertEqual(actual["prompt"], prompt("A dancer"))
        self.assertEqual(actual["_sheet_refs"], {"0": "dancer.png"})
