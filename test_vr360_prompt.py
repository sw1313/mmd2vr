"""Checks for exact LTX prompt cache reuse and fallback."""
import copy
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import stage_vr360 as stage
from vr360_options import style_options
from vr360_prompt import PromptError, durations


class ConditioningCacheTests(unittest.TestCase):
    def test_w4a8_preencode_startup_failure_leaves_no_cache(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as log:
            tmp = Path(folder)
            (tmp / "embeddings").mkdir()
            with (
                patch.object(stage.stage_model, "server", side_effect=TimeoutError("test startup")),
                patch.object(stage, "execute_prompt") as request,
            ):
                stage.cache_w4a8_conditioning(tmp, {}, {"prompt": "test prompt", "offload_streams": 2})
            request.assert_not_called()
            self.assertFalse((tmp / "embeddings" / stage.CONDITIONING_FILE).exists())
            self.assertIn("使用原编码流程", log.getvalue())

    def test_w4a8_save_failure_leaves_no_usable_cache(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as log:
            tmp = Path(folder)
            saved = tmp / "conditioning-cache" / "ltx25_00001_.safetensors"
            saved.parent.mkdir()
            saved.write_bytes(b"encoded conditioning")
            inaccessible = tmp / "missing-parent" / stage.CONDITIONING_FILE
            with patch.object(stage, "execute_prompt", return_value=({}, {})) as request:
                stage.prepare_ltx25_conditioning(
                    None, tmp, "same prompt", profile=True, destination=inaccessible,
                )
            graph = request.call_args.args[1]
            self.assertEqual(graph["save"]["class_type"], "SaveConditioning")
            self.assertEqual(graph["7"]["inputs"]["text"], "same prompt")
            self.assertFalse(inaccessible.is_file())
            self.assertIn("使用原编码流程", log.getvalue())
            self.assertNotIn("LTX25_CONDITIONING", log.getvalue())

    def test_cached_conditioning_failure_only_retries_the_original_text_node(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            (tmp / "embeddings").mkdir()
            blob = tmp / "embeddings" / stage.CONDITIONING_FILE
            blob.write_bytes(b"invalid")
            with patch("vr360_options.ltx25_available", return_value=True):
                opts = style_options({"outpaint_model": "ltx25", "union_enabled": False})
            snapshot = []
            def prompt(instance, graph, http, *, profile):
                snapshot.append(copy.deepcopy(graph))
                if len(snapshot) == 1:
                    raise PromptError("invalid conditioning", ("7",))
                return {"outputs": {"24": {"images": [{"filename":"frame.png", "subfolder":"shot"}]}}}, None
            with patch.object(stage, "execute_prompt", side_effect=prompt), patch.dict(
                "os.environ", {"MMD_LTX25_WINDOW_TIMING": "0"},
            ):
                result = stage.infer(None, tmp, tmp/"input.mkv", "shot", 1, 24, 420, opts["outpaint_checkpoint"], opts)
            self.assertEqual(result, [tmp/"shot/frame.png"])
            self.assertFalse(blob.exists())
            self.assertNotIn("clip", snapshot[0])
            self.assertEqual(snapshot[0]["7"]["class_type"], "ConditioningLoader")
            original = stage.ltx25_text_graph(opts["prompt"])
            self.assertEqual(snapshot[1]["7"], original["7"])
            self.assertEqual(snapshot[1]["clip"], original["clip"])
            for key in snapshot[0].keys() - {"7"}:
                self.assertEqual(snapshot[0][key], snapshot[1][key])

    def test_no_unet_error_retry_and_distinct_metric_for_cached_text(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            (tmp/"embeddings").mkdir()
            blob = tmp/"embeddings"/stage.CONDITIONING_FILE
            blob.touch()
            with patch("vr360_options.ltx25_available", return_value=True):
                opts = style_options({"outpaint_model": "ltx25", "union_enabled": False})
            with patch.object(stage, "execute_prompt", side_effect=PromptError("sample failed", ("20",))) as request:
                with self.assertRaisesRegex(PromptError, "sample failed"):
                    stage.infer(None, tmp, tmp/"input.mkv", "shot", 1, 24, 420, opts["outpaint_checkpoint"], opts)
            self.assertEqual(request.call_count, 1)
            self.assertTrue(blob.is_file())
        report = durations({"7": 1.2, "20": 6.3}, cached=True)
        self.assertEqual(report["conditioning_load"], 1.2)
        self.assertEqual(report["sampling"], 6.3)
        self.assertNotIn("text_encode", report)
        self.assertEqual(durations(None), {})
