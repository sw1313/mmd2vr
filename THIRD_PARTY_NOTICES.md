# 第三方来源及许可证

- [Lightricks / ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo) 的代码用于 `comfy_nodes/vr360_nodes/` 中的 `iclora.py`、`latents.py`、`nodes_registry.py`、`tiled_fusion_plan.py` 等适配文件。相关代码适用该目录的 [LTX-2 Community License](comfy_nodes/vr360_nodes/LICENSE-LTX)，包括第 4 条及附件 A。
- [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) 的低显存节点代码用于 `comfy_nodes/h3_nodes/minimax_lowmem.py`。该文件保留其 [GPLv3 条款](comfy_nodes/h3_nodes/LICENSE-KJ)。
- [MiniMax H3 Audio T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8) 的扩画规划和解码代码用于同目录下的 `video_outpaint_plan.py` 与 `video_outpaint_decode.py`。保留 [GPL-3.0-or-later 声明](comfy_nodes/h3_nodes/LICENSE-T8)及同目录[完整 GPLv3 正文](comfy_nodes/h3_nodes/LICENSE-KJ)。
- [nunif / iw3](https://github.com/nagadomi/nunif)、[ComfyUI](https://github.com/Comfy-Org/ComfyUI)、[ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) 从各上游获取，适用对应项目的许可证。
- 可选的 RIFE 4.9 插帧使用 [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) 及 [ComfyUI-Frame-Interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) 提供的实现和权重。文件由用户按[模型配置](docs/models.md#可选的-rife-49-画外插帧)获取。

- [ComfyUI-BFSNodes](https://github.com/alisson-anjos/ComfyUI-BFSNodes) 的参考位置与重叠逻辑用于 `comfy_nodes/vr360_nodes/sheet_overlap.py` 和 `reference_temporal_offset.py`。2026-12-14 适配 CharacterSheet 参考与 SyFe 引导的组合。保留上游 [NOTICE](comfy_nodes/vr360_nodes/NOTICE-BFS) 和 [GPLv3 正文](LICENSE)。[CharacterSheet 权重与使用说明](https://huggingface.co/Alissonerdx/LTX-Best-Face-ID)由上游另行提供。

## 模型权重和示例素材

模型权重及 LoRA 适用对应上游的许可。下载前请查看模型卡和许可文件。[模型配置与来源](docs/models.md)

`docs/figures/` 中的测试画面用于展示评测结果。画面所含第三方角色、场景及其他素材的权利归各自权利人，复用时遵循相应的素材授权。

## 项目自有代码

项目自有代码采用 [GPL-3.0-only](LICENSE)。将代码与第三方节点或模型打包再分发时，需核对各组成部分的许可及兼容性。
