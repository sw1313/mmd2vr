import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import stage_vr360 as stage
import vr360_sheet as sheet
import vr360_sheet_picker as picker
from vr360_resume import WindowCache


class CharacterSheetTests(unittest.TestCase):
    def test_only_first_window_of_matched_shot_gets_reference(self):
        opts = {"_sheet_refs": {"3": "sheet-1.png"}, "prompt": "scene"}
        graph = {
            "16": {"inputs": {"model": ["union", 0]}},
            "clip": {},
            "7": {"inputs": {}},
        }
        for uid in ("shot-1-0", "shot-3-145", "shot-30-0"):
            self.assertFalse(sheet.attach(graph, opts, uid))
            self.assertNotIn("refimg", graph)
        self.assertTrue(sheet.attach(graph, opts, "shot-3-0"))
        self.assertEqual(graph["refimg"]["inputs"]["image"], "sheet-1.png")
        self.assertEqual(graph["idref"]["inputs"]["model"], ["union", 0])
        self.assertEqual(graph["16"]["inputs"]["model"], ["idref", 0])
        self.assertTrue(graph["7"]["inputs"]["text"].endswith(opts["prompt"]))

    def test_disabled_missing_or_no_cut_skips_picker(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(sheet.subprocess, "run") as run,
        ):
            for options in (
                {},
                {"character_sheet": True},
                {"character_sheet": True, "split_shots": False},
            ):
                sheet.prepare(
                    Path(root),
                    None,
                    Path(root),
                    None,
                    [0, 24],
                    24,
                    {"vr360": options},
                    110,
                    {},
                )
                self.assertNotIn("_sheet_refs", options)
            run.assert_not_called()

    def test_multiple_people_and_uncropped_shots_skip_matte_and_scan(self):
        frames = [
            (0.25, None, [(20, 0, 210, 360), (305, 0, 210, 360)]),
            (0.75, None, [(100, 55, 400, 305)]),
        ]
        with (
            patch.object(picker, "People"),
            patch.object(picker, "collect", return_value=frames),
            patch.object(picker.bg, "actor_fn") as matte,
            patch.object(picker, "scan") as scan,
        ):
            picker.run(None, None, [0, 24], 24, 0, Path("."), False)
            matte.assert_not_called()
            scan.assert_not_called()

    def test_two_shots_share_one_plate_and_stop_early(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            frame = Mock(shape=(360, 640, 3))
            ref = {"source_frame": 42}
            with (
                patch.object(picker, "People"),
                patch.object(
                    picker,
                    "collect",
                    return_value=[(0.25, frame, [(100, 0, 300, 360)])],
                ),
                patch.object(picker.bg, "actor_fn"),
                patch.object(picker, "find", return_value=(0, (0, 0, 1, 1))),
                patch.object(picker, "analyze", return_value={1: frame, 3: frame}),
                patch.object(picker, "select", return_value={1: ref, 3: ref}),
                patch.object(picker, "scan", return_value=[]) as scan,
                patch.object(picker.cv, "VideoCapture") as cap,
                patch.object(
                    picker, "choose", return_value=picker.np.zeros((16, 16, 3), "uint8")
                ) as choose,
            ):
                cap.return_value.get.side_effect = [30, 6000]
                picker.run(path, None, [0, 12, 24], 24, 0, path, False)
                scan.assert_called_once()
                choose.assert_called_once()
                self.assertEqual(
                    (path / "sheet-1.png").read_bytes(),
                    (path / "sheet-3.png").read_bytes(),
                )

    def test_changed_plate_invalidates_window(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            cache = WindowCache(path, {})
            graph = {
                "refimg": {
                    "class_type": "LoadImage",
                    "inputs": {"image": "sheet-1.png"},
                }
            }
            plate = path / "sheet-1.png"
            plate.write_bytes(b"one")
            first = cache.signature(graph, path)
            plate.write_bytes(b"two")
            self.assertNotEqual(first, cache.signature(graph, path))

    def test_only_rear_cut_shares_overlap_and_reference(self):
        opts = dict(
            _sheet_refs={"0": "a.png", "1": "b.png"},
            _rear_shots=["0"],
            prompt="scene",
            rear_continuity=True,
            camera_lock=True,
            window_overlap=8,
            generation_fps=24,
            window_frames=121,
            opening_window_frames=153,
        )
        stage.configure_continuity(opts, [0, 246, 492], 30)
        first, second = stage.windows(0, 246, 30, 24, opts)
        self.assertEqual(first[2][-9:], second[2][:9])
        self.assertEqual(opts["_carry_next"], {"shot-0-0": (144, 9)})
        self.assertEqual(
            [t[0] for t in stage.windows(246, 492, 30, 24, opts)], [0, 145]
        )
        for uid, rear in (
            ("shot-0-0", True),
            ("shot-0-144", True),
            ("shot-1-0", False),
        ):
            graph = {"16": {"inputs": {"model": ["union", 0]}}}
            self.assertTrue(sheet.attach(graph, opts, uid))
            self.assertEqual(
                sheet.reference_prompt(opts, rear), graph["7"]["inputs"]["text"]
            )
            self.assertEqual(
                sheet.conditioning_name(opts, uid),
                "rear.safetensors" if rear else "id.safetensors",
            )
        self.assertFalse(sheet.attach({}, opts, "shot-1-145"))

    def test_no_carry_without_usable_overlap_or_lock(self):
        opts = dict(
            _rear_shots=["0"], rear_continuity=True, camera_lock=True, generation_fps=24
        )
        for change in (
            {"camera_lock": False},
            {"rear_continuity": False},
            {"_rear_shots": []},
            {"window_overlap": 0},
            {"window_overlap": 8, "window_frames": 9},
        ):
            case = {**opts, **change}
            stage.configure_continuity(case, [0, 330], 30)
            self.assertNotIn("_carry_next", case)
        stage.configure_continuity(opts, [0, 12], 30)
        self.assertNotIn("_carry_next", opts)

    def test_long_rear_sequence_and_resume_key(self):
        opts = dict(
            _rear_shots=["1"],
            rear_continuity=True,
            camera_lock=True,
            window_overlap=16,
            generation_fps=24,
            window_frames=121,
            opening_window_frames=153,
        )
        stage.configure_continuity(opts, [0, 5, 605], 30)
        self.assertEqual(
            list(opts["_carry_next"].values()),
            [(136, 17), (240, 17), (344, 17), (448, 17)],
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            cache = WindowCache(path, {})
            graph = {
                "camera_lock": {
                    "class_type": "VR360CameraLock",
                    "inputs": {"name": "cam.npy", "handoff": "tail.npy"},
                }
            }
            (path / "cam.npy").write_bytes(b"cam")
            (path / "tail.npy").write_bytes(b"first")
            old = cache.signature(graph, path)
            (path / "tail.npy").write_bytes(b"changed")
            self.assertNotEqual(old, cache.signature(graph, path))
