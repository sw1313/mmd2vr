import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from vr360_resume import WindowCache, discard, job_directory, video_digest


class WindowCheckpointTests(unittest.TestCase):
    def test_camera_uses_the_actual_background_for_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            cache = WindowCache(tmp / "cache", {})
            camera = tmp / "a-camera.npy"
            camera.write_bytes(b"camera")
            props = {"name": camera.name}
            graph = {"lock": {"class_type": "VR360CameraLock", "inputs": props}}
            plain = cache.signature(graph, tmp)
            props["background"] = "a-bg.npz"
            bg = tmp / props["background"]
            bg.write_bytes(b"one")
            first = cache.signature(graph, tmp)
            self.assertNotEqual(plain, first)
            bg.write_bytes(b"two")
            self.assertNotEqual(first, cache.signature(graph, tmp))

    def test_committed_outputs_survive_consumption_and_reject_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            key = "a0" * 8
            root = job_directory(state, key)
            cache = WindowCache(root, {"model": "one"})
            frames = [state / f"image-{index}.png" for index in range(2)]
            for index, path in enumerate(frames):
                Image.new("RGB", (16, 16), (44, 90 * index, 129)).save(path)
            expected = [path.read_bytes() for path in frames]
            self.assertTrue(cache.save("shot-0-0", "sig", frames, (16, 16)))
            resumed = cache.restore("shot-0-0", "sig", 2, state)
            self.assertEqual([path.read_bytes() for path in resumed], expected)
            for path in resumed:
                path.unlink()
            self.assertIsNone(cache.restore("shot-0-0", "changed", 2, state))
            self.assertIsNone(cache.restore("shot-0-0", "sig", 3, state))
            (root / "shot-0-0" / "0001.png").write_bytes(b"broken")
            self.assertIsNone(cache.restore("shot-0-0", "sig", 2, state))
            discard(state, key)
            self.assertFalse(root.exists())

    def test_partial_write_does_not_replace_a_committed_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = WindowCache(root / "cache", {})
            source = root / "frame.png"
            Image.new("RGB", (12, 12)).save(source)
            self.assertTrue(cache.save("shot-0-0", "old", [source], (12, 12)))
            with patch("vr360_resume.link_or_copy", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    cache.save("shot-0-0", "new", [source], (12, 12))
            self.assertIsNotNone(cache.restore("shot-0-0", "old", 1, root))
            self.assertIsNone(cache.restore("shot-0-0", "new", 1, root))

    def test_video_identity_ignores_container_metadata_but_detects_changed_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, color in (("first", "red"), ("second", "red"), ("third", "blue")):
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:size=32x32:r=24",
                                "-frames:v", "3", "-metadata", f"title={name}", "-c:v", "ffv1",
                                str(root / f"{name}.mkv")], check=True)
            first = video_digest(root / "first.mkv")
            self.assertEqual(first, video_digest(root / "second.mkv"))
            self.assertNotEqual(first, video_digest(root / "third.mkv"))
            mask = root / "depth.npy"
            mask.write_bytes(b"mask A")
            graph = {"guide": {"class_type": "LoadVideo", "inputs": {"file": "first.mkv"}},
                     "weights": {"class_type": "VR360DepthMask", "inputs": {"name": "depth.npy"}},
                     "seed": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}}}
            cache = WindowCache(root, {"model": "one"})
            original = cache.signature(graph, root)
            self.assertNotEqual(original, WindowCache(root, {"model": "two"}).signature(graph, root))
            graph["seed"]["inputs"]["noise_seed"] = 43
            self.assertNotEqual(original, cache.signature(graph, root))
            graph["seed"]["inputs"]["noise_seed"] = 42
            mask.write_bytes(b"mask B")
            self.assertNotEqual(original, cache.signature(graph, root))

    def test_h3_arrays_are_checked_across_new_work_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = root / "first"
            b = root / "retry"
            for work in (a, b):
                work.mkdir()
                (work / "projected.npy").write_bytes(b"RGB raster")
                (work / "coverage.npy").write_bytes(b"reference mask")
            graph = {"13": {"class_type": "H3SphereOutpaint", "inputs": {"window": "shot-0-0"}}}
            cache = WindowCache(root / "cache", {"model": "H3 FL2VA"})
            files = ("projected.npy", "coverage.npy")
            sig = cache.signature(graph, root, tuple(a / name for name in files))
            self.assertEqual(sig, cache.signature(graph, root, tuple(b / name for name in files)))
            (b / "coverage.npy").write_bytes(b"changed mask")
            self.assertNotEqual(sig, cache.signature(graph, root, tuple(b / name for name in files)))


if __name__ == "__main__":
    unittest.main()
