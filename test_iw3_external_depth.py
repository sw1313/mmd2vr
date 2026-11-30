import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

import engine
import iw3_external_depth as depth


class ExternalDepthTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp).resolve()
        self.source = self.root / "舞台.mp4"
        self.source.touch()
        self.depth_dir = self.root / "maps"
        self.depth_dir.mkdir()
        for number in (1, 2):
            Image.new("I;16", (16, 9), number).save(self.depth_dir / f"{number:04}.png")
        self.manifest = self.root / "舞台.iw3.yml"
        self.raw = dict(type="video", basename="舞台", fps="30000/1001", depth_dir="maps")
        self.write_manifest()

    def write_manifest(self):
        self.manifest.write_text(json.dumps(self.raw), encoding="utf-8")

    def test_import_uses_source_rgb_and_exact_frame_numbers(self):
        self.raw.update(rgb_dir="ignored", audio_file="ignored", mapper="none+div_6=0.5",
                        user_data={"scene_boundary": "0002"})
        self.write_manifest()
        package = depth.read_package(self.manifest, self.source)
        depth.validate_depth_images(package, (1280, 720))
        rgb = self.root / "rgb"
        rgb.mkdir()
        (rgb / "0001.png").touch()
        with self.assertRaisesRegex(ValueError, "帧序"):
            depth.write_import_manifest(self.root, package, rgb, package.rate)
        (rgb / "0002.png").touch()
        config = depth.write_import_manifest(self.root, package, rgb, package.rate)
        saved = json.loads(config.read_text(encoding="utf-8"))
        self.assertEqual(saved["rgb_dir"], str(rgb))
        self.assertEqual(saved["depth_dir"], str(self.depth_dir))
        self.assertEqual(saved["fps"], "30000/1001")
        self.assertEqual(saved["mapper"], "none+div_6=0.5")
        self.assertEqual(saved["user_data"], {"scene_boundary": "0002"})
        self.assertNotIn("audio_file", saved)

    def test_changed_depth_changes_job_signature(self):
        metadata = {"streams": [{"codec_type": "video", "avg_frame_rate": "30000/1001", "pix_fmt": "yuv420p"}]}
        with patch.multiple(engine, INPUT=self.root, INPUT_DISPLAY=str(self.root)), patch.object(engine, "probe", return_value=metadata):
            first, packed = engine.prepare_job(self.source, model=depth.MODEL)
            spec = json.loads(packed)
            self.assertEqual(spec["external_depth"]["manifest"], self.manifest.name)
            frame = self.depth_dir / "0002.png"
            frame.write_bytes(frame.read_bytes() + b"changed")
            second, _ = engine.prepare_job(self.source, model=depth.MODEL)
            self.assertNotEqual(first, second)
            with self.assertRaisesRegex(ValueError, "完整原片"):
                engine.prepare_job(self.source, model=depth.MODEL, length=1)
            metadata["streams"][0]["pix_fmt"] = "yuv420p10le"
            with self.assertRaisesRegex(ValueError, "8 位 SDR"):
                engine.prepare_job(self.source, model=depth.MODEL)

    def test_rejects_wrong_source_and_non_gray_depth(self):
        package = depth.read_package(self.manifest, self.source)
        Image.new("L", (16, 9), 4).save(self.depth_dir / "0002.png")
        with self.assertRaisesRegex(ValueError, "16 位灰度 PNG"):
            depth.validate_depth_images(package, (1280, 720))
        with self.assertRaisesRegex(ValueError, "basename"):
            depth.read_package(self.manifest, self.root / "different.mp4")
        self.raw["depth_dir"] = ".."
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "子目录"):
            depth.read_package(self.manifest, self.source)
