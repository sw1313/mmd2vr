import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gradio as gr

import app
import engine as e


class DirectorySubmissionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.src, self.out = base / "in", base / "out"
        self.out.mkdir()
        for name in (
            "集合/a.mp4",
            "集合/子目录/a.MKV",
            "集合/说明.txt",
            "集合/@eaDir/x.mp4",
            "其他/b.mov",
        ):
            file = self.src / name
            file.parent.mkdir(exist_ok=True, parents=True)
            file.touch()
        self.enterContext(
            patch.multiple(
                e,
                INPUT=self.src,
                OUTPUT=self.out,
                STATE=base,
                INPUT_DISPLAY=str(self.src),
                OUTPUT_DISPLAY=str(self.out),
            )
        )
        e.initialize()



    def test_public_depth_default_stays_metric_l_with_optional_model_installed(self):
        with patch("iw3_depth_pro.available", return_value=True):
            components = app.build().get_config_file()["components"]
        dropdown = next(c["props"] for c in components if c["props"].get("label") == "视频深度模型")
        self.assertEqual(dropdown["value"], "VDA_Metric_L")
        self.assertIn(e.iw3_depth_pro.MODEL, {value for _, value in dropdown["choices"]})
        _, packed = e.prepare_job(self.src / "集合/a.mp4")
        self.assertEqual(json.loads(packed)["model"], "VDA_Metric_L")

    def test_queue_pause_persists_and_resume_claims_the_oldest_job(self):
        first = e.enqueue(self.src / "集合/a.mp4")
        e.set_queue_paused(True)
        e.initialize()
        second = e.enqueue(self.src / "其他/b.mov")
        self.assertIsNone(e.claim_next_job())
        self.assertEqual(app.get_job(first)["status"], "queued")
        self.assertEqual(app.get_job(second)["status"], "queued")

        with e.FileLock(e.STATE / "worker.lock", timeout=0):
            controls = app.queue_controls()
            self.assertIn("队列已暂停", controls[0])
            self.assertTrue(controls[2]["interactive"])
            app.change_queue_pause(False)

        self.assertEqual(e.claim_next_job()["id"], first)
        self.assertEqual(app.get_job(first)["status"], "running")
        e.set_queue_paused(True)
        self.assertIsNone(e.claim_next_job())
        self.assertEqual(app.get_job(first)["status"], "running")
        self.assertEqual(app.get_job(second)["status"], "queued")

    def test_live_progress_switches_from_diffusion_to_stereo_writes(self):
        (e.STATE / "logs").mkdir()
        key = e.enqueue(self.src / "集合/a.mp4", mode="VR180 110°", auto_stage=True)
        with e.db() as c:
            c.execute("UPDATE jobs SET status='running' WHERE id=?", (key,))
        log = e.set_stage(key, "VR360 A 连续原帧扩画", 3, 100)
        with log.open("a", encoding="utf8") as f:
            f.write("VR360 A shot-0-0 frame=100\n")
        self.assertIn("100/100", app.live_progress()[0])
        folder = e.STATE / f"work-{key}-test"
        folder.mkdir()
        (folder / "stage.mkv").write_bytes(b"frame")
        html = app.live_progress()[0]
        self.assertIn("正在进行双眼边缘合成", html)
        self.assertNotIn("100/100", html)
        self.assertIsNone(app.stereo_output_progress(key, (folder / "stage.mkv").stat().st_mtime + 1, True))
        log = e.set_stage(key, "双眼补边与细节合成", 4, 240)
        with log.open("a", encoding="utf8") as f:
            f.write("VR180 双眼合成 frame=120\n")
        html = app.live_progress()[0]
        self.assertIn("双眼补边与细节合成", html)
        self.assertIn("120/240", html)

    def test_both_presets_use_gpu_and_allow_manual_cpu_selection(self):
        opts = {"mode": "VR180 110°", "auto_stage": True}
        src = self.src / "集合/a.mp4"
        normal, saved = e.prepare_job(src, **opts)
        quality, quality_spec = e.prepare_job(src, **opts, **app.SPEED_PRESETS["质量"])
        self.assertTrue(json.loads(quality_spec)["vr360"]["detector_cuda"])
        self.assertEqual((normal, saved), (quality, quality_spec))
        key = e.enqueue(src, **opts, **app.SPEED_PRESETS["快速"])
        self.assertEqual(key, quality)
        manual = {**app.SPEED_PRESETS["质量"], "detector_cuda": False}
        cpu_key = e.enqueue(src, **opts, **manual)
        self.assertNotEqual(key, cpu_key)
        self.assertFalse(json.loads(app.get_job(cpu_key)["spec"])["vr360"]["detector_cuda"])
        with e.db() as connection:
            settings = json.loads(connection.execute("select spec from jobs where id=?", (key,)).fetchone()[0])["vr360"]
        for name, value in app.SPEED_PRESETS["快速"].items():
            self.assertEqual(settings[name], value)
        self.assertTrue(settings["protect_actors"])
        self.assertTrue(settings["contour_enabled"])

    def test_editable_fields_show_their_default_and_help(self):
        components = app.build().get_config_file()["components"]
        fields = [c["props"] for c in components
                  if c["type"] in {"checkbox", "dropdown", "number", "radio", "slider", "textbox"}
                  and c["props"].get("label") and c["props"].get("interactive") is not False]
        labels = {p["label"] for p in fields}
        self.assertTrue({entry[0] for entry in app.CONTROLS.values()} <= labels)
        for field in fields:
            with self.subTest(field=field["label"]):
                if field["label"] in {"输入根目录", "输出根目录", "本次处理目录（含子目录）", "单个视频（可选）", "外部深度 YAML（可选）"}:
                    self.assertTrue(field.get("info"))
                    self.assertNotIn("默认值", field["info"])
                    continue
                prefix, _, description = field.get("info", "").partition("。")
                if field["label"] in {app.CONTROLS[k][0] for k in ("background_lock", "character_sheet")}:
                    # This checkbox has two preset defaults. A single “默认值为 关闭” would mislead quality users.
                    self.assertEqual(prefix, "质量档默认开启，快速档关闭")
                else:
                    self.assertTrue(prefix.startswith("默认值为 "))
                self.assertTrue(description.strip())

    def submit(self, target, **options):
        return app.submit(
            target,
            3.5,
            0,
            "VDA_S",
            mode="VR180 100°",
            auto_stage=True,
            stage_preset=e.CLOSEUP,
            output_path=self.out,
            **options,
        )

    def test_recursive_batch_is_scoped_and_retry_reuses_single_file_job(self):
        _, first = self.submit(
            self.src, listing_root="集合", single_video=str(self.src / "集合/a.mp4")
        )
        summary, key = self.submit(self.src, listing_root="集合")
        self.assertEqual(first, key)
        self.assertIn("本次入队 1 个", summary)
        specs = [json.loads(row["spec"]) for row in e.rows()]
        jobs = {s["rel"]: s for s in specs}
        self.assertEqual(set(jobs), {"集合/a.mp4", "集合/子目录/a.MKV"})
        nested = jobs["集合/子目录/a.MKV"]
        self.assertEqual(e.job_output_folder(nested), self.out / "集合/子目录")
        self.assertEqual(nested["stage_version"], e.VR360_A)
        self.assertTrue(all(spec["vr360"]["source_mask_enabled"] for spec in specs))
        _, disabled = self.submit(self.src / "集合/a.mp4", source_mask_enabled=False)
        self.assertFalse(json.loads(app.get_job(disabled)["spec"])["vr360"]["source_mask_enabled"])
        self.assertIn("本次入队 0 个", self.submit(self.src, listing_root="集合")[0])

    def test_custom_input_root_and_nested_scope(self):
        root = self.src / "集合"
        summary, key = self.submit(root, listing_root="子目录")
        self.assertIn(str(self.out / "子目录"), summary)
        self.assertEqual(
            e.job_output_folder(json.loads(app.get_job(key)["spec"])),
            self.out / "子目录",
        )
        with self.assertRaisesRegex(gr.Error, "本次处理目录"):
            self.submit(root, listing_root="子目录", single_video=str(root / "a.mp4"))
        with self.assertRaisesRegex(gr.Error, "输入根目录"):
            self.submit(root, listing_root="../其他")
        self.assertEqual(len(e.rows()), 1)

    def test_batch_skips_a_full_existing_output_for_the_same_projection(self):
        output = self.out / "其他"
        output.mkdir()
        existing = output / "b_C_MetricL_12345678_Center_Curve50_VR360A_FOV100_LR_180.mp4"
        existing.write_bytes(b"verified output")
        picture = {"codec_type": "video", "codec_name": "hevc", "width": 5760, "height": 2880,
                   "duration": "42.0", "side_data_list": [
                       {"side_data_type": "Stereo 3D"}, {"side_data_type": "Spherical Mapping"}]}
        audio = {"codec_type": "audio"}
        metadata = {"format": {"duration": "42"}, "streams": [picture, audio]}
        with patch.object(e, "probe", return_value=metadata):
            message, key = self.submit(self.src, listing_root="其他")
            self.assertIn("已有成片跳过 1 个", message)
            self.assertIsNone(key)
            self.assertEqual(e.rows(), [])
            _, single = self.submit(self.src / "其他/b.mov")
            self.assertEqual(e.rows()[0]["id"], single)

    def test_batch_does_not_skip_a_short_output_or_a_different_fov(self):
        output = self.out / "其他"
        output.mkdir()
        short = output / "b_A_a1234567_FOV100_LR_180.mp4"
        wrong_fov = output / "b_A_a1234568_FOV110_LR_180.mp4"
        short.write_bytes(b"short sample")
        wrong_fov.write_bytes(b"another view")
        video = {"codec_type": "video", "codec_name": "hevc", "width": 5760, "height": 2880,
                 "duration": "10", "side_data_list": [
                     {"side_data_type": "Stereo 3D"}, {"side_data_type": "Spherical Mapping"}]}
        source_meta = {"format": {"duration": "42"}, "streams": []}
        with patch.object(e, "probe", side_effect=lambda path: {
            "format": {"duration": "10"}, "streams": [video]
        } if path == short else source_meta) as probe:
            message, key = self.submit(self.src, listing_root="其他")
            self.assertNotIn(wrong_fov, [call.args[0] for call in probe.call_args_list])
        self.assertIn("本次入队 1 个", message)
        self.assertIsNotNone(key)

    def test_unified_vr360_settings(self):
        options = dict(mode="VR180 100°", auto_stage=True)
        plain = e.prepare_job("其他/b.mov", **options)
        for preset in (e.CLOSEUP, e.DANCE):
            self.assertEqual(plain, e.prepare_job("其他/b.mov", stage_preset=preset, **options))
        for change in (dict(seed=0), dict(match_stage=False), dict(seam_luma=False),
                       dict(observed_edges=False), dict(anime_detail=False), dict(contour_enabled=False), dict(contour_strength=0.5), dict(contour_width=32), dict(texture_enabled=False), dict(union_enabled=False), dict(depth_attention=.6), dict(palette_enabled=True), dict(generation_fps=12)):
            self.assertNotEqual(plain, e.prepare_job("其他/b.mov", **options, **change))
        self.assertEqual(json.loads(plain[1])["stage_version"], e.VR360_A)
        with self.assertRaises(ValueError):
            e.prepare_job("其他/b.mov", **options, seed=0.5)

    def test_root_and_flat_output(self):
        self.submit(".", keep_folders=False)
        self.assertEqual(len(e.rows()), 3)
        for row in e.rows():
            self.assertEqual(e.job_output_folder(json.loads(row["spec"])), self.out)

    def test_extended_controls_roundtrip_in_single_and_directory_submissions(self):
        import inspect
        from vr360_options import BASE_FIELDS, CHECKPOINTS, CONTROLS, GROUPS, OPTIMIZATIONS, OUTPAINT_MIX_FIELDS, SEAM_FIELDS

        visible = [key for group in GROUPS.values() for key in group]
        self.assertCountEqual(visible, [*BASE_FIELDS, *CONTROLS])
        params = list(inspect.signature(app.submit).parameters)
        self.assertEqual(params[params.index("union_enabled"):],
                         [*(k for k in CONTROLS if k not in ("front_only", "union_variant",
                                                            "opening_window_frames", "generation_order", "seam_contrast",
                                                            *OUTPAINT_MIX_FIELDS, *SEAM_FIELDS)), "outpaint_model",
                          *app.H3_FIELDS, "front_only", "view_zoom", "union_variant",
                          "opening_window_frames", "generation_order", "external_depth_path",
                          *(name for name in OPTIMIZATIONS if name not in app.SAMPLING_OPTIMIZATIONS),
                          "seam_contrast", *OUTPAINT_MIX_FIELDS, *SEAM_FIELDS, *app.SAMPLING_OPTIMIZATIONS])
        changes = dict(guide_extension_enabled=False, guide_extension_width=48, guide_extension_margin=20,
                       guide_extension_blur=4, guide_extension_contrast=50,
                       seam_luma=False, seam_strength=1.35, seam_contrast=.65, observed_edges=False, observed_strength=.3,
                       anime_detail=False, detail_strength=.25, source_mask_enabled=True, source_mask_inside=.85, source_mask_outside=.15,
                       source_attention=.75, portrait_enabled=False, union_enabled=False, steps=6, generation_fps=16,
                       detector_cuda=True, iw3_batch=2, offload_streams=4, joint_audio=False, png_compression=0,
                       front_only=False, opening_window_frames=89, generation_order="倒序",
                       outpaint_mix_enabled=True, outpaint_checkpoint_secondary=CHECKPOINTS[1], outpaint_mix_percent=35,
                       camera_lock=False, camera_lock_strength=.8, camera_lock_threshold=.65, camera_lock_feather=32,
                       stereo_extension=False, stereo_extent=42, observed_verify=False, texture_mix=.75)
        for item in ("集合/a.mp4", "其他"):
            _, key = self.submit(self.src / item, **changes)
            saved = json.loads(app.get_job(key)["spec"])["vr360"]
            self.assertEqual({k: saved[k] for k in changes}, changes)

    def test_projection_and_front_only_save_for_a_new_job(self):
        _, key = self.submit(self.src / "集合/a.mp4", curvature=100)
        spec = json.loads(app.get_job(key)["spec"])
        self.assertEqual((spec["curvature"], spec.get("view_zoom", 1.0), spec["vr360"]["front_only"]), (100, 1.0, True))
        _, zoomed = self.submit(self.src / "集合/a.mp4", curvature=100, view_zoom=1.10)
        self.assertEqual(json.loads(app.get_job(zoomed)["spec"])["view_zoom"], 1.10)
        for zoom in (0.9, 1.26, float("nan"), True):
            with self.assertRaisesRegex(ValueError, "正前方放大"):
                e.prepare_job("其他/b.mov", mode="VR180 110°", view_zoom=zoom)

    def test_ltx25_uses_the_shared_ltx_settings_when_installed(self):
        with patch("vr360_options.ltx25_available", return_value=True):
            _, key = self.submit(self.src / "集合/a.mp4", outpaint_model="ltx25",
                                 steps=12, source_mask_outside=0.2, h3_union=False)
        opts = json.loads(app.get_job(key)["spec"])["vr360"]
        self.assertEqual((opts["outpaint_model"], opts["steps"], opts["source_mask_outside"]),
                         ("ltx25", 12, 0.2))
        self.assertNotIn("h3_union", opts)
        self.assertIs(opts["portrait_enabled"], True)
        self.assertEqual(opts["window_frames"], 121)
        self.assertEqual((opts["opening_window_frames"], opts["generation_order"]), (153, "自动"))

    def test_legacy_single_lora_and_mixed_installations(self):
        from stage_vr360 import resolve_outpaint_weights
        from vr360_options import LTX_DEFAULTS, outpaint_adapters, STEP7000_OUTPAINT_CHECKPOINT

        opts = dict(LTX_DEFAULTS)
        resolve_outpaint_weights(opts, str(self.src))
        self.assertEqual(outpaint_adapters(opts), ((opts["outpaint_checkpoint"], 1.0),))
        (self.src / STEP7000_OUTPAINT_CHECKPOINT).touch()
        opts = dict(LTX_DEFAULTS)
        resolve_outpaint_weights(opts, str(self.src))
        self.assertEqual(outpaint_adapters(opts)[1], (STEP7000_OUTPAINT_CHECKPOINT, .2))

    def test_ltx_window_and_portrait_defaults_in_both_presets(self):
        from vr360_options import OUTPAINT_MIX_FIELDS, outpaint_adapters

        expected = (("360vroutpaint_v2_step09000.safetensors", 0.8),
                    ("360vroutpaint_v2_step07000.safetensors", 0.2))
        for model in ("ltx2", "ltx25", "ltx25_w4a8"):
            for name in ("快速", "质量"):
                _, options = app.generation_profile(name, model)
                self.assertEqual(outpaint_adapters(options), expected)
                self.assertEqual(options["window_frames"], 121)
                self.assertEqual((options["opening_window_frames"], options["generation_order"]), (153, "自动"))
                self.assertIs(options["portrait_enabled"], True)
                self.assertIs(options["multi_reference"], True)
                self.assertIs(options["zoom_reference"], True)
                self.assertTrue(options["natural_framing"])
                self.assertEqual(app.profile_match(model, dict(options, zoom_reference=False)), name)
                self.assertEqual(app.profile_match(model, dict(options, multi_reference=False)), name)
        _, options = app.generation_profile("快速", "h3")
        self.assertNotIn("portrait_enabled", options)
        self.assertNotIn("multi_reference", options)
        self.assertNotIn("generation_order", options)
        self.assertNotIn("opening_window_frames", options)
        self.assertTrue(set(OUTPAINT_MIX_FIELDS).isdisjoint(options))

        _, key = self.submit(self.src / "集合/a.mp4")
        saved = json.loads(app.get_job(key)["spec"])["vr360"]
        self.assertEqual(outpaint_adapters(saved), expected)
        self.assertIs(saved["multi_reference"], True)
        self.assertIs(saved["zoom_reference"], True)
        _, key = self.submit(self.src / "集合/a.mp4", zoom_reference=False, natural_framing=False)
        saved = json.loads(app.get_job(key)["spec"])["vr360"]
        self.assertIs(saved["zoom_reference"], False)
        self.assertFalse(saved["natural_framing"])
        self.assertIs(saved["portrait_enabled"], True)
        _, key = self.submit(self.src / "集合/a.mp4", multi_reference=False)
        saved = json.loads(app.get_job(key)["spec"])["vr360"]
        self.assertIs(saved["multi_reference"], False)
        self.assertIs(saved["portrait_enabled"], True)
        _, key = self.submit(self.src / "集合/a.mp4", outpaint_mix_enabled=False)
        saved = json.loads(app.get_job(key)["spec"])["vr360"]
        self.assertEqual(outpaint_adapters(saved), ((expected[0][0], 1.0),))
        self.assertTrue(set(OUTPAINT_MIX_FIELDS).isdisjoint(saved))


    def test_ltx_quality_preset_persists_syfe_and_fast_reuses_official_defaults(self):
        with patch("vr360_options.ltx25_available", return_value=True), \
                patch("vr360_options.syfe_union_path", return_value=Path("syfe.safetensors")):
            for model in ("ltx2", "ltx25", "ltx25_w4a8"):
                fast_model, fast = app.generation_profile("快速", model)
                quality_model, quality = app.generation_profile("质量", model)
                self.assertEqual((fast_model, quality_model), (model, model))
                self.assertTrue(quality["background_lock"])
                self.assertTrue(quality["character_sheet"])
                self.assertEqual(fast, dict(quality, union_variant="official", background_lock=False, character_sheet=False))
                for preset, settings in (("快速", fast), ("质量", quality)):
                    self.assertTrue(settings["camera_lock"] and settings["stereo_extension"] and settings["observed_verify"])
                    custom = dict(settings, camera_lock=False, stereo_extent=42,
                                  background_lock=not settings["background_lock"])
                    self.assertEqual(app.profile_match(model, custom), preset)
                    self.assertIn("D4 关闭", app.profile_header(model, custom, preset))
                a, default_spec = e.prepare_job("其他/b.mov", mode=fast["mode"], auto_stage=True,
                                                outpaint_model=model)
                b, fast_spec = e.prepare_job("其他/b.mov", mode=fast["mode"], auto_stage=True,
                                             outpaint_model=model, union_variant=fast["union_variant"])
                self.assertEqual((a, default_spec), (b, fast_spec))
                _, key = self.submit(self.src / "集合/a.mp4", outpaint_model=model,
                                     union_variant=quality["union_variant"], background_lock=quality["background_lock"],
                                     character_sheet=quality["character_sheet"])
                opts = json.loads(app.get_job(key)["spec"])["vr360"]
                self.assertEqual(opts["union_variant"], "syfe")
                self.assertTrue(opts["background_lock"])
                self.assertTrue(opts["character_sheet"])
        with patch("vr360_options.syfe_union_path", return_value=None):
            with self.assertRaisesRegex(ValueError, "缺少 SyFe"):
                e.prepare_job("其他/b.mov", mode="VR180 110°", auto_stage=True, union_variant="syfe")

    def test_rife_is_queued_only_for_the_installed_ltx25_quality_profile(self):
        with (
            patch("vr360_options.ltx25_available", return_value=True),
            patch("vr360_options.syfe_union_path", return_value=Path("syfe.safetensors")),
        ):
            cases = (
                ("ltx25", "质量", True, {}, True),
                ("ltx25", "快速", True, {}, False),
                ("ltx25_w4a8", "质量", True, {}, True),
                ("ltx25_w4a8", "快速", True, {}, False),
                ("ltx25", "质量", False, {}, False),
                ("ltx25", "质量", True, {"steps": 12}, False),
                ("ltx2", "质量", True, {}, False),
            )
            for model, preset, installed, custom, expected in cases:
                with (
                    self.subTest(model=model, preset=preset, installed=installed, custom=custom),
                    patch("app.rife_available", return_value=installed),
                    patch("vr360_options.rife_available", return_value=installed),
                ):
                    selected, options = app.generation_profile(preset, model)
                    _, job = app.submit(
                        "其他/b.mov", 3.5, 0, "VDA_S", auto_stage=True, keep_center=True,
                        outpaint_model=selected, **{**options, **custom},
                    )
                    saved = json.loads(app.get_job(job)["spec"])["vr360"]
                    self.assertIs(saved.get("rife_enabled", False), expected)
                    if model in ("ltx25", "ltx25_w4a8"):
                        self.assertEqual(saved["outpaint_model"], model)
                        self.assertEqual((saved["generation_fps"], saved["steps"], saved["front_only"]),
                                         (24, custom.get("steps", 8), True))
                        union = "syfe" if preset == "质量" else "official"
                        self.assertEqual(saved.get("union_variant", "official"), union)
                        description = app.profile_description(preset, model, has_syfe=True)
                        self.assertIn("W4A8" if model == "ltx25_w4a8" else "Q4_K_M", description)
                        self.assertEqual("RIFE" in description, installed and preset == "质量")

    def test_h3_routing_and_inactive_parameters(self):
        for enabled in (False, True):
            _, key = self.submit(self.src / "集合", outpaint_model="h3", h3_union=enabled,
                                 h3_size=512, h3_steps=20, union_enabled=True, steps=2)
            spec = json.loads(app.get_job(key)["spec"])
            opts = spec["vr360"]
            self.assertEqual(opts["h3_union"], enabled)
            self.assertEqual(opts["h3_steps"], 20)
            self.assertFalse(app.LTX_ONLY & opts.keys())
            import vr360_h3
            graph = vr360_h3.graph(opts, "shot-0-0")
            self.assertEqual("union" in graph["13"]["inputs"], enabled)
            self.assertEqual("15" in graph, enabled)
            self.assertEqual(len([n for n in graph.values() if n["class_type"] == "H3SphereOutpaint"]), 1)
        _, hq = self.submit(self.src / "集合", outpaint_model="h3_hq", h3_union=True)
        opts = json.loads(app.get_job(hq)["spec"])["vr360"]
        self.assertEqual(opts["outpaint_model"], "h3")
        self.assertEqual(vr360_h3.graph(opts, "shot-0-0")["8"]["inputs"]["unet_name"],
                         "MiniMax-H3_FL2VA-NVFP4-HQ.safetensors")
        self.assertNotEqual(key, hq)

    def test_custom_model_choice_and_job_use_manifest_capabilities(self):
        from vr360_options import CUSTOM_ASSET_DIRS
        import stage_vr360
        import vr360_h3

        root = e.STATE / "models"
        self.enterContext(patch.dict("os.environ", {"NUNIF_HOME": str(root)}))
        for family in ("ltx2", "ltx25", "h3"):
            manifest_path = root / "outpaint" / family / "model.json"
            roles = ["checkpoint", "video_vae", "text_encoder"]
            if family != "h3":
                roles.append("outpaint_lora")
            if family == "ltx2":
                roles.append("text_projection")
            assets = {role: f"test-{family}-{role}.safetensors" for role in roles}
            for role, name in assets.items():
                file = manifest_path.parent / CUSTOM_ASSET_DIRS[role] / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"fixture")
            steps = "h3_steps" if family == "h3" else "steps"
            manifest = {"label": f"Example {family}", "family": family, "assets": assets,
                        "features": [], "settings": {steps: 12}}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            selection = f"custom:{family}"
            self.assertIn((f"Example {family} · 自定义", selection), app.available_model_choices())
            _, key = self.submit(
                self.src / "集合/a.mp4", outpaint_model=selection, union_enabled=True, union_variant="syfe",
                h3_union=True, source_mask_enabled=True, source_attention=.5, guide_extension_enabled=True,
                palette_enabled=True, vae_tiled=True, detector_cuda=True, joint_audio=True,
            )
            spec = json.loads(app.get_job(key)["spec"])
            opts = spec["vr360"]
            self.assertIn(f"Example {family}", app.mode_label(spec))
            self.assertEqual(opts[steps], 12)
            self.assertEqual(opts["custom_model"]["assets"], assets)
            for name in ("multi_reference", "camera_lock", "background_lock", "outpaint_mix_enabled", "character_sheet"):
                self.assertFalse(opts.get(name), name)
            for field in ("source_mask_enabled", "guide_extension_enabled", "palette_enabled", "detector_cuda"):
                self.assertFalse(opts[field])
            if family == "h3":
                graph = vr360_h3.graph(opts, "window")
                self.assertNotIn("15", graph)
                self.assertNotIn("union", graph["13"]["inputs"])
                self.assertEqual(graph["8"]["inputs"]["unet_name"], assets["checkpoint"])
                self.assertEqual(graph["6"]["inputs"]["vae_name"], assets["video_vae"])
                self.assertEqual(graph["7"]["inputs"]["clip_name"], assets["text_encoder"])
            else:
                graph = json.loads((e.ROOT / "vr360_graph.json").read_bytes())
                stage_vr360.configure_custom_ltx(graph, opts["custom_model"], opts["prompt"])
                stage_vr360.apply_inference_controls(graph, "window", opts)
                for field in ("union_enabled", "joint_audio", "vae_tiled", "front_only"):
                    self.assertFalse(opts[field])
                self.assertEqual(graph["1"]["inputs"]["unet_name"], assets["checkpoint"])
                self.assertEqual(graph["2"]["inputs"]["lora_name"], assets["outpaint_lora"])
                self.assertNotIn("4", graph)
                self.assertNotIn("source_weights", graph)
                self.assertEqual(graph["12"]["inputs"]["width"], 1280)

            manifest["settings"][steps] = 16
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            _, changed = self.submit(self.src / "集合/a.mp4", outpaint_model=selection)
            self.assertNotEqual(key, changed)
            self.assertEqual(json.loads(app.get_job(key)["spec"])["vr360"][steps], 12)
            manifest["assets"]["checkpoint"] = "../hidden.safetensors"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(gr.Error, "模型文件名"):
                self.submit(self.src / "集合/a.mp4", outpaint_model=selection)

    def test_empty_or_invalid_batch_does_not_queue_partial_work(self):
        (self.src / "空").mkdir()
        with self.assertRaisesRegex(gr.Error, "没有支持的视频"):
            self.submit("空")
        with self.assertRaises(ValueError):
            e.enqueue_many(["集合/a.mp4", "消失.mp4"])
        self.assertEqual(e.rows(), [])

    def test_stop_button_uses_named_route_when_event_indices_change(self):
        from fastapi.testclient import TestClient
        from gradio.routes import App

        running = e.enqueue(self.src / "集合/a.mp4")
        queued = e.enqueue(self.src / "其他/b.mov")
        self.assertEqual(e.claim_next_job()["id"], running)

        blocks = app.build()
        indices = {fn.api_name: index for index, fn in blocks.fns.items()}
        stop = indices["stop_queue"]
        stale = indices["preview_source"]
        self.assertNotEqual(stop, stale)
        client = TestClient(App.create_app(blocks, app_kwargs=app.launch_app_kwargs(blocks), mcp_server=False))

        for endpoint in ("/gradio_api/run/preview_source", "/gradio_api/queue/join"):
            reply = client.post(endpoint, json={"data": [], "fn_index": stop})
            self.assertEqual(reply.status_code, 409)
            self.assertEqual(app.get_job(running)["cancel"], 0)
            self.assertEqual(app.get_job(queued)["status"], "queued")

        reply = client.post("/gradio_api/run/stop_queue", json={
            "data": [], "fn_index": stale, "session_hash": "cached-webui",
        })
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertIn("已取消 1 个排队任务", reply.json()["data"][0])
        self.assertEqual(app.get_job(running)["cancel"], 1)
        self.assertEqual(app.get_job(queued)["status"], "cancelled")

    def test_stopped_directory_can_be_submitted_again(self):
        with e.FileLock(e.STATE / "worker.lock", timeout=0):
            app.change_queue_pause(True)
            unrelated = e.enqueue(self.src / "其他/b.mov")
            _, first = self.submit(self.src, listing_root="集合")
            self.assertIn("已取消 3 个排队任务", app.stop_queue_api())

            summary, same = self.submit(self.src, listing_root="集合")
            self.assertEqual(first, same)
            self.assertIn("本次入队 2 个", summary)
            self.assertIn("队列已暂停", summary)
            self.assertIn("本次入队 0 个", self.submit(self.src, listing_root="集合")[0])
            self.assertEqual(app.get_job(unrelated)["status"], "cancelled")
            self.assertIsNone(e.claim_next_job())
            app.change_queue_pause(False)
            self.assertEqual(e.claim_next_job()["id"], first)
            self.assertFalse(app.get_job(first)["cancel"])

    def test_submit_during_stop_requeues_after_worker_releases_the_job(self):
        path = self.src / "集合/a.mp4"
        key = e.enqueue(path)
        handled = []

        def process(current, spec):
            handled.append(current)
            if len(handled) == 2:
                raise KeyboardInterrupt
            e.stop_queue()
            self.assertEqual(e.enqueue_many([path]), ([key], 1))
            self.assertEqual(e.enqueue_many([path]), ([key], 0))
            self.assertIn("完成后重新入队", app.live_progress()[0])
            self.assertIsNone(e.claim_next_job())
            raise e.Cancelled()

        with patch.object(e, "transcode", side_effect=process):
            with self.assertRaises(KeyboardInterrupt):
                e.worker()
        self.assertEqual(handled, [key, key])
        self.assertFalse(app.get_job(key)["cancel"])
        self.assertFalse(app.get_job(key)["restart_requested"])

    def test_second_stop_clears_pending_resubmission(self):
        path = self.src / "集合/a.mp4"
        key = e.enqueue(path)
        self.assertEqual(e.claim_next_job()["id"], key)
        e.stop_queue()
        self.assertEqual(e.enqueue_many([path]), ([key], 1))
        e.stop_queue()
        with e.db() as db:
            e.finish_stopped_job(db, app.get_job(key), "interrupted", "上次运行中断")
        self.assertEqual(app.get_job(key)["status"], "cancelled")
        self.assertIsNone(e.claim_next_job())

    def test_optimization_controls_reach_the_worker_and_keep_legacy_defaults(self):
        from vr360_options import OPTIMIZATIONS, apply_optimization_environment, optimization_default

        self.enterContext(patch.dict(os.environ, {"MMD_VR180_GUARDED_PROJECTION": "1"}))
        for setting in OPTIMIZATIONS.values():
            if setting.env != "MMD_VR180_GUARDED_PROJECTION":
                os.environ.pop(setting.env, None)
        self.enterContext(patch("vr360_options.ltx25_available", return_value=True))
        self.enterContext(patch("iw3_depth_pro.available", return_value=True))

        blocks = app.build()
        submit = next(fn for fn in blocks.fns.values() if fn.api_name == "submit")
        names = list(submit.fn.__code__.co_varnames[:submit.fn.__code__.co_argcount])
        self.assertEqual(submit.inputs[names.index("texture_mix")].value, .45)
        fields = [submit.inputs[names.index(name)] for name in OPTIMIZATIONS]
        self.assertEqual([field.label for field in fields], [opt.label for opt in OPTIMIZATIONS.values()])
        for name in app.SEAM_FIELDS:
            control = submit.inputs[names.index(name)]
            self.assertEqual((control.label, control.value), app.CONTROLS[name][:2])
            self.assertIn(app.CONTROL_INFO[name], control.info)
        defaults = {name: field.value for name, field in zip(OPTIMIZATIONS, fields)}
        self.assertEqual(defaults, {name: optimization_default(name) for name in OPTIMIZATIONS})
        self.assertTrue(all(isinstance(field, gr.Checkbox)
                            for name, field in zip(OPTIMIZATIONS, fields) if name != "dp2_png_workers"))
        source = self.src / "集合/a.mp4"
        inputs = dict(model=e.iw3_depth_pro.MODEL, mode="VR180 110°", auto_stage=True,
                      outpaint_model="ltx25_w4a8")
        self.assertEqual(e.prepare_job(source, **inputs, optimizations=defaults),
                         e.prepare_job(source, **inputs))
        changes = {name: 2 if name == "dp2_png_workers" else not optimization_default(name)
                   for name in OPTIMIZATIONS}
        _, key = submit.fn(source, 3.5, 0, output_path=self.out, **inputs, **changes)
        spec = json.loads(app.get_job(key)["spec"])
        self.assertEqual(spec["optimizations"], changes)
        env = dict(os.environ)
        apply_optimization_environment(env, spec["optimizations"])
        self.assertEqual({setting.env: env[setting.env] for setting in OPTIMIZATIONS.values()},
                         {setting.env: str(int(changes[name]))
                          for name, setting in OPTIMIZATIONS.items()})
        self.assertEqual(os.environ["MMD_VR180_GUARDED_PROJECTION"], "1")
        _, cinema = e.prepare_job(source, model=e.iw3_depth_pro.MODEL, optimizations=changes)
        self.assertEqual(set(json.loads(cinema)["optimizations"]), set(app.DEPTH_OPTIMIZATIONS))
        _, h3 = e.prepare_job(source, mode="VR180 110°", auto_stage=True, outpaint_model="h3",
                              optimizations=changes)
        self.assertEqual(set(json.loads(h3)["optimizations"]),
                         app.EXTERIOR_OPTIMIZATIONS.keys() | app.DELIVERY_OPTIMIZATIONS.keys())
        for model in ("h3", "ltx2", "ltx25"):
            with self.subTest(model=model):
                disabled = {"stream_vr180_projection": "disabled", "window_resume": "disabled",
                            "seam_preserve_contrast": "disabled", "guarded_projection": False}
                _, packed = e.prepare_job(source, mode="VR180 110°", auto_stage=True, outpaint_model=model,
                                          optimizations=disabled)
                self.assertEqual(json.loads(packed)["optimizations"], dict.fromkeys(disabled, False))
        with self.assertRaisesRegex(ValueError, "线程数"):
            e.prepare_job(source, **inputs, optimizations={"dp2_png_workers": 8})
