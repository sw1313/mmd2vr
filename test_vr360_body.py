import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vr360_body import apply_depth, depth_layers, make_guide, multi_depth
from vr360_multi import Guidance
from vr360_options import style_options, unsupported_custom_settings


class BodyDepthTest(unittest.TestCase):
    def test_custom_body_depth_requires_union(self):
        self.assertFalse(unsupported_custom_settings({"family": "ltx25", "features": []})["body_depth"])
        self.assertNotIn("body_depth", unsupported_custom_settings({"family": "ltx25", "features": ["union"]}))

    def test_switch_and_no_back_facing_face(self):
        self.assertFalse(style_options({})["body_depth"])
        self.assertTrue(style_options({"body_depth": True})["body_depth"])
        self.assertNotIn("body_depth", style_options({"outpaint_model": "h3"}))
        self.assertEqual(depth_layers(None, "", [], None, None, None, {}, 24, None, []), {})
        opts = dict(body_depth=True, _sheet_refs={"3": "sheet.png"}, _rear_shots=["3"])
        for uid in ("shot-3-0", "shot-3-145", "shot-4-0"):
            self.assertIsNone(make_guide(Path("."), uid, [], None, None, None, opts, 24))

    def test_individual_depth_identity_conflict_and_source_protection(self):
        y, x = np.mgrid[:64, :128].astype("f")
        geom = SimpleNamespace(px=x, py=y - 32, invalid=y < 32)
        refs = {}
        tracks = []
        depth = np.zeros((3, 40, 40), "f")
        for i, center in enumerate((48, 72)):
            refs[i] = i, 10 + i, np.s_[:40, :40]
            # Opposite depths at the same height identify the two donors.
            depth[i] = np.linspace(i, 1 - i, 40)[:, None]
            run = np.array([[10, center, -8, 20, 0], [11, center, -8, 20, 0]])
            tracks.append((None, np.ones((40, 40), "f"), [20, 20], 20, run, 0.8))
        guides = Guidance(tracks, 10, refs)
        layers = multi_depth("shot-0-0", guides, [10, 11, 12], geom, depth)
        self.assertEqual(set(layers), {0, 1})
        img = np.zeros((64, 96), "u1")
        apply_depth(img, layers[0], 16, ~geom.invalid)
        self.assertGreater(img[11, 72 - 16], img[11, 48 - 16])
        self.assertGreater(img[11, 48 - 16], 0)
        self.assertTrue(np.all(img[:, 60 - 16] == 0))
        self.assertTrue(np.all(img[32:] == 0))
        self.assertTrue(layers[0][-1].max() > 0)

    def test_opaque_layer_cannot_write_inside_either_edge(self):
        inner = np.array([[False, True, True, False]])
        layer = (slice(0, 1), slice(0, 4), np.ones((1, 4)), np.ones((1, 4)), None)
        image = np.full((1, 4), 5, dtype=np.uint8)
        self.assertEqual(apply_depth(image, layer, 0, inner), 2)
        np.testing.assert_array_equal(image, [[255, 5, 5, 255]])
