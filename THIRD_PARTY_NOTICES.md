# 第三方来源及许可证

- [Lightricks / ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo) 的 IC-LoRA 节点及相关代码在 `comfy_nodes/vr360_nodes` 中作了适配。相关代码按该目录的 [LTX-2 Community License](comfy_nodes/vr360_nodes/LICENSE-LTX) 分发，适用其中第 4 条及附件 A。
- [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) 的低显存节点代码用于 `comfy_nodes/h3_nodes/minimax_lowmem.py`。随附 [GPLv3 文本](comfy_nodes/h3_nodes/LICENSE-KJ)。
- [MiniMax H3 Audio T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8) 的扩画规划和解码代码用于同目录下的 `video_outpaint_plan.py` 与 `video_outpaint_decode.py`。保留 [GPL-3.0-or-later 声明](comfy_nodes/h3_nodes/LICENSE-T8)及同目录完整 GPLv3 文本。
- [nunif / iw3](https://github.com/nagadomi/nunif)、[ComfyUI](https://github.com/Comfy-Org/ComfyUI)、[ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) 及模型组件从各上游获取。模型来源见[模型配置](docs/models.md)。

- 可选的 RIFE 4.9 插帧使用 [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) 及 [ComfyUI-Frame-Interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) 提供的实现和权重。文件由用户按[模型配置](docs/models.md#可选的-rife-49-画外插帧)获取。

上述许可证适用于各自的第三方组件。项目自有代码目前未指定统一许可证。
