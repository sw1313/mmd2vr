import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import vr360_people as people

from test_vr360_multi import person


def rear(t, x, cropped=False):
    a = person(t, x)
    for k in (5, 11):
        a.p[k : k + 2] = a.p[k : k + 2][::-1]
    a.front = False
    a.face = 0.18
    if cropped:
        a.box[1] = 0
        a.p[:, 1] -= 55
        a.shoulder[1] -= 55
        a.hip[1] -= 55
    return a


class PersonReferenceTest(unittest.TestCase):
    def test_turn_and_back_never_take_a_face(self):
        track = [rear(t, 200) for t in range(5)] + [
            rear(t, 200, True) for t in range(5, 13)
        ]
        self.assertTrue((people.directions(track) == 1).all())
        self.assertIsNone(
            people.choose(
                track, [person(25, 200), person(30, 200)], {}, False, True, 24
            )
        )
        selected = people.choose(track, [], {}, True, True, 24)
        self.assertTrue(selected.rear)
        self.assertFalse(selected.face)
        self.assertIsNone(selected.detail)
        turned = track + [person(t, 200) for t in range(13, 20)]
        self.assertEqual(people.directions(turned)[-1], -1)

    def test_bridge_requires_overlap_unique_person(self):
        last = {
            13: [person(t, 200) for t in range(9, 13)],
            14: [person(t, 650) for t in range(9, 13)],
        }
        now = [[person(t, x) for t in range(10, 15)] for x in [650, 200]]
        self.assertEqual(people.bridge(last, now, 24), {0: 14, 1: 13})
        self.assertEqual(people.bridge(last, [now[0], now[0]], 24), {})
        later = [[person(t, 200) for t in range(18, 28)]]
        self.assertEqual(people.bridge(last, later, 24), {})

    def test_rear_reference_carries_only_in_same_shot(self):
        refs = people.PeopleReferences(
            {"character_sheet": True, "rear_reference": True, "rear_continuity": True}
        )
        planner = SimpleNamespace(rate=24, original=None)
        first = [rear(t, 200, t >= 6) for t in range(12)]
        second = [rear(t, 200, True) for t in range(9, 19)]
        a = refs.plan(planner, None, [first], 0, (0, 24))[0][0]
        b = refs.plan(planner, None, [second], 0, (0, 24))[0][0]
        self.assertIs(a.donor, b.donor)
        self.assertTrue(b.external)
        self.assertEqual(refs.plan(planner, None, [second], 1, (9, 24))[0], [])

    def test_appearance_match_rejects_tied_target_or_donor(self):
        d = person(50, 100)
        track = [person(i, 100) for i in range(3)]
        with patch.object(
            people, "descriptor", return_value={"top": np.ones(1), "hair": np.ones(1)}
        ):
            self.assertEqual(people.match_views([track, track], [d]), {})
            self.assertEqual(people.match_views([track], [d, d]), {})
            self.assertEqual(people.match_views([track], [d]), {0: [d]})

    def test_local_face_support_does_not_change_body(self):
        a = person(0, 200)
        a.p[1:3] = [[210, 45], [190, 45]]
        mask = np.ones(a.im.shape[:2], np.float32)
        src = person(5, 400)
        src.im[:] = 128
        choice = people.Choice(a, [], False, True, False, (src, np.eye(2, 3)))
        image, opacity = people.local_face(choice, mask)
        self.assertTrue(image[50, 200].any())
        np.testing.assert_array_equal(image[100:], a.im[100:])
        np.testing.assert_array_equal(opacity[100:], mask[100:])
        self.assertFalse(a.im.any())

    def test_external_donor_depth_is_shared_only_for_the_same_frame(self):
        from unittest.mock import Mock

        from vr360_body import multi_depth
        from vr360_multi import Guidance

        y, x = np.mgrid[:64, :128].astype("f")
        geom = SimpleNamespace(px=x, py=y - 32, invalid=y < 32)
        im = np.zeros((40, 40, 3), "u1")
        depth = np.repeat(np.linspace(0, 1, 40, dtype="f")[None, :, None], 40, axis=2)
        model = Mock()
        model.infer_video_depth.return_value = (depth, None)
        refs = {i: (i, im, np.s_[:40, :40]) for i in range(2)}
        tracks = [
            (
                None,
                np.ones((40, 40), "f"),
                [20, 20],
                20,
                np.array([[10, x, -8, 20, 0], [11, x, -8, 20, 0]]),
                0.8,
            )
            for x in (30, 90)
        ]
        layers = multi_depth(
            "test",
            Guidance(tracks, 10, refs),
            [10, 11],
            geom,
            None,
            model=model,
            fps=24,
            input_size=392,
        )
        self.assertEqual(model.infer_video_depth.call_count, 1)
        self.assertEqual(len(layers), 2)

    def test_no_cross_shot_or_gallery_when_disabled(self):
        refs = people.PeopleReferences(
            {
                "character_sheet": False,
                "portrait_enabled": True,
                "rear_reference": True,
                "rear_continuity": True,
            }
        )
        planner = SimpleNamespace(rate=24, original="unused")
        track = [rear(t, 100, t >= 5) for t in range(12)]
        with patch.object(people, "gallery") as gallery:
            self.assertEqual(refs.plan(planner, None, [track], 0, (0, 24))[0], [])
            gallery.assert_not_called()
        self.assertFalse(refs.continuity)
