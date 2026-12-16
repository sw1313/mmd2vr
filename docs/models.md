# 模型配置

本页的路径相对于模型根目录。Windows 默认根目录为 `.runtime/models`，可用 `NUNIF_HOME` 覆盖。Compose 将宿主机模型目录挂载到 `/models`。各模型及量化权重从发布者处获取，并适用各自的使用条款。

## 基础立体转制

iw3 从模型根目录的 `iw3/pretrained_models/hub` 加载模型缓存。在新机器首次运行时，iw3 会按所选深度模型下载所需文件。如果使用 VDA_Metric_L，也可以把 `metric_video_depth_anything_vitl.pth` 放到该缓存的 `checkpoints` 中。[iw3](https://github.com/nagadomi/nunif/tree/92c294e6624802dd78042ebd47370a127a6d6f96/iw3) · [Metric Video Depth Anything Large](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Large)

WebUI 的「视频深度模型」可选 `VDA_Metric_S`，默认仍为 `VDA_Metric_L`。首次使用时，iw3 自动下载 Small 权重。也可将 `metric_video_depth_anything_vits.pth` 放入同一缓存目录。[Metric Video Depth Anything Small](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small)


### 导入外部深度

在「视频深度模型」选「导入外部深度（iw3 YAML）」。单片可指定素材根目录内的 YAML 文件。路径栏留空时，应用会寻找和原片同目录、同名的 `视频文件名.iw3.yml`，目录批量任务也用这个规则。

- 使用完整的 8 位 SDR 恒帧率视频，最高 60 fps。需要导入某个片段时，先把原片裁成单独的视频，再为该视频生成逐帧深度图。
- YAML 使用 iw3 视频导出格式。若填写 `basename`，它须与原片文件名（不含扩展名）一致。支持整数或分数帧率，例如 `30000/1001`。
- `depth_dir` 使用相对于 YAML 的路径。目录放置与原片一一对应的 **16 位灰度 PNG**。数字编号应连续、位数一致，各帧尺寸一致，深度图宽高比应与原片一致。可直接使用 iw3 的 `--export-disparity --export-depth-only` 生成这一文件夹与 YAML。
- 应用解码所选原片生成 RGB 帧，从原片封装音轨。之后的投影、外围扩画和交付校验沿用正常流程。长片需要为临时 PNG 预留空间。若深度文件在任务入队后发生变化，重新提交任务。

下面的最小示例假设 `sample.mp4` 为 30 fps，深度目录的图已转换为白近黑远的归一化视差。使用 iw3 原生导出时，保留它生成的 `mapper` 和边缘处理配置。

```yaml
type: video
basename: sample
fps: 30
depth_dir: sample-depth
mapper: none
skip_mapper: true
```

[iw3 外部深度格式](https://github.com/nagadomi/nunif/issues/97#issuecomment-2027349722)

### 可选 Depth Pro 2 Base

公开版默认使用 `VDA_Metric_L`。已有可用的 Depth Pro 2 Base 安装时，可以将运行库和权重放在模型根目录的 `depth-pro-2/`，再创建空文件 `depth-pro-2/enabled`。适配器识别以下目录结构。

```text
depth-pro-2/
  enabled
  depthpro2-b-xb7m9egktw.pt
  depthpro2-fov-ew55zg4kq7.pt
  runtime/
    depth_pro_2/
      model.py
```

运行库、权重和所需依赖由用户按上游说明准备，项目发行包只提供调用适配器。重新打开 WebUI 后可在视频深度模型中选择 Depth Pro 2 Base。适配器用于 8 位 SDR，较高位深的 SDR 输入切回 Metric‑L。也可在外部执行深度估计并以 iw3 YAML 导入。[Depth Pro 2 上游](https://github.com/apple-aiml-research/ml-depth-pro-2)

## ComfyUI 运行环境

Docker 镜像提供已验证的 ComfyUI 环境。Windows 可以复用现有兼容环境，在启动前将 `MMD_COMFY` 指向 ComfyUI 目录，并将 `MMD_STAGE_PYTHON` 指向其 Python 解释器。H3 在 Windows 使用 `MMD_H3_PYTHON`，可以指向同一个环境。该环境还需安装 `onnxruntime-gpu`、`opencv-python-headless` 和 `gguf`。[ComfyUI](https://github.com/Comfy-Org/ComfyUI)

## LTX 共享文件

默认目录为 `vr360-a`，可通过 `MMD_VR360_WEIGHTS` 覆盖。

| 相对路径 | 用途 |
| --- | --- |
| `loras/360vroutpaint_v2_step09000.safetensors` | 第一款扩画 LoRA，默认占 80%。 |
| `loras/360vroutpaint_v2_step07000.safetensors` | 第二款扩画 LoRA，默认占 20%。旧安装仅有 step9000 时，内置默认组合会保留 step9000 单独生成并提示。 |
| `loras/ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors` | 官方 Union，供 LTX 快速档使用。 |
| `detectors/person.onnx` | 人物检测。输入 `images` 为动态批次 RGB NCHW，640×640，范围 0–1。输出形状为 `[batch, 5, anchors]`，5 个通道为中心 xy、宽高、人物分数。 |
| `detectors/isnetis.onnx` | 人物前景分割。需支持方形 RGB 0–1、NCHW 输入和单通道前景概率输出，供空景与人物参考使用。 |
| `loras/Best_FaceID_CharacterSheet_v1.0_LoRA.safetensors` | 单人全身多视图参考的可选权重，见 [LTX Best-Face-ID 的 Character Sheet 说明](https://huggingface.co/Alissonerdx/LTX-Best-Face-ID)。 |

### 人物和接缝参考

- 局部脸参考使用 [DWPose ONNX](https://huggingface.co/yzd-v/DWPose/blob/main/dw-ll_ucoco_384.onnx)，放在 LTX 扩画权重目录的 `detectors/dwpose.onnx`。缺少权重时跳过脸部引导。

- 「按人物比例引导画外头肩与躯干」默认关闭。需启用 Union 和外围深度图引导。单人需开启全身多视图参考，多人需启用独立跟踪。参考不足或轨迹冲突时会跳过。可在日志中查找 `BODY_DEPTH_APPLIED` 核对实际生效的帧数。[单人和多人验证](experiment-reproducibility.md)
- 「保持人物比例，允许自然出框」在 LTX 两档默认开启。它控制人物参考的投影和构图提示，按可见范围截取已匹配的参考，不会开启额外的检测器或第二轮采样。头肩与躯干深度引导仍可单独选择。
- 「快速变焦头肩参考」在 LTX 快速档和质量档默认开启。需开启自动切镜、原片参考掩码和局部脸参考，并在同一检测器目录提供 `person.onnx`、`dwpose.onnx` 和 `isnetis.onnx`。只处理不同源帧不足 9 张、没有其他人物参考接管的短窗口。可通过 `ZOOM_LOCK` 核对目标帧和参考帧，通过 `ZOOM_TIME` 查看匹配准备耗时。[触发条件与局限](experiment-short-zoom.md)
- 「多人独立跟踪与姿态参考」需要自动切镜、原片参考掩码及 person、DWPose、ISNet 三个 ONNX 模型。先在窗口内按服饰与姿态建立轨迹，再用可靠关节推算每个人的身体比例。开启「局部脸参考」后按人对齐眼睛和脸部姿态。多人交叉、遮挡或候选难以区分时可能跳过。
- 「自动全身多视图参考」在内置 LTX 质量档开启、快速档关闭。多人路径从原片其他镜头匹配同一人的参考，分割后仅用于对应的画外区域，不需要 CharacterSheet LoRA 权重。关闭多视图时仍可用当前窗口的独立跟踪。开启「自动背向参考」后，按人结合相邻帧的肩、髋方向判断背向，背向时跳过正脸。开启「背向镜头跨窗口连续参考」后，同一镜头的重叠帧可用于延续人物和参考姿态，切镜后重新匹配。
- 通过 `MULTI_GALLERY` 核对候选数量与取样耗时，`MULTI_ID` 核对人物匹配、背向、局部脸与跨窗衔接，`MULTI_TRACK` 核对参考源帧，`MULTI_PLAN` 查看准备耗时。[多人实测与限制](experiment-multi-views.md)
- 单人的「自动全身多视图参考」在内置 LTX 质量档默认开启，快速档关闭。检查片段开头 10 秒内符合条件的镜头，自动从原片选取可用脸部和服装视图。背向判断用于避开正脸误引导。只有符合条件的同镜头背向窗口才交接参考，需开启 D4，重叠至少 8 帧。实际使用见 `AUTO_ID_ACTIVE`。未安装对应权重时不执行此路径。
- 「同镜头空景锁定（New SyFe）」是质量档的引导处理，继续使用 SyFe Union 权重。需要 D4、同镜头重叠和可信的背景位置，避免把出框肢体当成空景。只有一个窗口的镜头没有可交接的空景。
- 双眼原片保护区保持原样。画外视差默认逐眼延伸 56 像素，亮度、对比度分开调整，外围纹理简化混合强度为 0.45。邻帧补边默认检查匹配可靠性。错贴补片、几何错位和生成的模糊是不同问题，见[同视角对照](experiment-multi-seam.md)。
- 在内置 LTX 中可更换两款扩画 LoRA，滑块表示第二款占比。相同权重或端点比例只用一个适配器，混合使用单轮采样。自定义模型沿用清单中的 `outpaint_lora`。

外围深度引导使用 iw3 缓存下的 `checkpoints/video_depth_anything_vits.pth`，并读取同一 hub 目录下的 Video Depth Anything iw3 代码。可先使用 iw3 的 Video Depth Anything Small 模型初始化其缓存。[全景扩画权重](https://huggingface.co/TheBurgstall/VR-360-Outpaint-LTX2.3-IC-LoRA) · [官方 Union](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control)

### LTX‑2.3

在 `vr360-a` 下补齐：

- `diffusion_models/ltx-2.3-22b-distilled-1.1_transformer_only_mxfp8_block32.safetensors`
- `vae/LTX23_video_vae_bf16.safetensors` 和 `vae/LTX23_audio_vae_bf16.safetensors`
- `text_encoders/gemma_3_12B_it_fp4_mixed.safetensors` 和 `text_encoders/ltx-2.3_text_projection_bf16.safetensors`

有自备的 `embeddings/vr.safetensors` 时，默认提示词可以读取缓存。缺少缓存或修改提示词时，使用文本编码器。[ComfyUI 分拆权重](https://huggingface.co/Kijai/LTX2.3_comfy/tree/main)

### LTX‑2.5 和 SyFe

Windows 默认目录为 `.runtime/models/ltx25`，容器为 `/models/ltx25`。用 `MMD_LTX25_HOME` 指定该目录，并保留下面的子目录结构。

| 相对路径 | 来源 |
| --- | --- |
| `models/diffusion_models/LTX-2.5-Distilled-Q4_K_M.gguf` | [Abiray Q4_K_M](https://huggingface.co/Abiray/LTX-2.5-Distilled-GGUF/blob/main/LTX-2.5-Distilled-Q4_K_M.gguf) |
| `models/diffusion_models/ltx-2.5-22b-distilled-transformer-w4a8.safetensors` | [neuregex W4A8](https://huggingface.co/neuregex/LTX-2.5-w4a8-comfy/blob/3ed7991ccda2b07db86e9ba197e2049fde768070/diffusion_models/ltx-2.5-22b-distilled-transformer-w4a8.safetensors)。可选，安装后可在模型菜单选择。 |
| `models/text_encoders/gemma4-12b-with-proj-ltx-2.5-nvfp4.safetensors` | [Gemma 4 NVFP4](https://huggingface.co/Deadshot699/ltx-2.5-gemma4-12b-comfy-nvfp4/tree/main) |
| `models/vae/ltx-2.5-video-vae-conv-bf16.safetensors` 和 `models/vae/ltx-2.5-audio-vae-bf16.safetensors` | [LTX‑2.5 VAE](https://huggingface.co/Lightricks/LTX-2.5/tree/main/vae) |
| `gguf_nodes/` | [ComfyUI-GGUF 固定提交](https://github.com/city96/ComfyUI-GGUF/tree/6ea2651e7df66d7585f6ffee804b20e92fb38b8a)。该目录内应直接包含 `__init__.py`。 |
| `models/loras/syfe-union-step05000.safetensors` | 下载 [SyFe 5000 步权重](https://huggingface.co/SyFeee/LTX-2.3-SyFe-Union-Control/tree/main/runs/union_control_bal/checkpoints) 后用此文件名保存。LTX‑2.3 和 2.5 共用，用于质量档。 |

LTX‑2.5 Distilled Q4_K_M 和 LTX‑2.5 Distilled W4A8 各自提供快速档和质量档。先在模型菜单选择量化版本，再应用该模型的档位。快速档使用官方 Union（参考图宽高各 0.5×），质量档使用 SyFe Union（1.0×）和 RIFE 画外插帧。两个档位都是 24 fps、8 步和前半球画布。

W4A8 使用 ComfyUI 原生量化加载。提示词编码、VAE 和降噪分阶段占用显存，主模型在每个窗口采样时全驻显存，完成采样后释放空间供 VAE 解码。任务日志的 `MMD_DIT_VRAM` 行记录每步已驻权重和设备显存。所需显存随画布、窗口帧数、Union 设置和其他进程变化。

内置 W4A8 会按普通、人物、背向等实际需要的文本分别预编码。跨任务缓存仅保留最近一次可复用的文本条件。提示词、编码器或相关实现变化时重新编码，缓存异常时走原编码流程。采样与显存调度中可分别控制跨任务复用、等待编码时准备长窗口、窗口间保留部分权重。后两项的实际生效条件见[群晖测试](experiment-multi-seam.md#群晖单卡调度)。内置 Q4_K_M 可设置 `MMD_LTX25_CONDITIONING_CACHE=1` 启用同样的任务级缓存。后续窗口读取原样保存的条件，文件随任务临时目录清理。保存或读取出错时会恢复逐窗口文本编码。可用 `MMD_LTX25_RESERVE_VRAM` 覆盖内置 GGUF worker 的 3 GiB 显存预留。[ComfyUI 条件保存与读取](https://github.com/Comfy-Org/ComfyUI/blob/0072b8680dd2db0b6d68c06f718fa33bd92a728c/comfy_extras/nodes_cond.py#L573-L693) · [显存预留参数](https://docs.comfy.org/development/comfyui-server/startup-flags#vram-memory)

在主机内存紧张的环境中，可设置 `MMD_LTX25_DISABLE_PINNED_MEMORY=1`，让内置 LTX‑2.5 的 ComfyUI 关闭锁页内存。模型、采样和传输流数量仍按任务配置执行。

任务日志的 `LTX25_WINDOW` 行记录窗口帧数、起点和总耗时。worker 可用 ComfyUI WebSocket 时，还会分别记录文本编码、采样、VAE 与写帧耗时。设置 `MMD_LTX25_WINDOW_TIMING=0` 可关闭单窗口计时。

### MiniMax H3

默认目录为模型根目录下的 `h3`，可用 `MMD_H3_WEIGHTS` 覆盖。

- `diffusion_models/MiniMax-H3_FL2VA-NVFP4.safetensors` 或 `diffusion_models/MiniMax-H3_FL2VA-NVFP4-HQ.safetensors`。[FL2VA 量化权重](https://huggingface.co/DmitryDB/MiniMax-H3-ComfyUI-Quants/tree/main/FL2VA)
- `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` 和 `vae/minimax_h3_video_vae_fp16.safetensors`。[ComfyUI H3 模型](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main)
- 质量档需要 `model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors` 和一份从裁剪版 FL2VA 提取的时间表。[H3 Union 权重](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors) · [时间表来源](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/e5eb578a89295337b8ff433a035929ce0279e0b6/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors)

在装有 NumPy 的环境运行提取脚本，把生成文件放在模型根目录的 `h3/fl-union-table.npy`。脚本只从固定版本读取文件头和所需系数，可用 `--checkpoint` 改读本机已有的同款裁剪权重。Windows 也可设置 `MMD_H3_UNION_TABLE` 指向生成的文件。

```sh
python tools/extract_h3_union_table.py models/h3/fl-union-table.npy
```

H3 使用同一个人物检测器路径 `vr360-a/detectors/person.onnx`。快速档可以只配置普通 NVFP4、VAE 和编码器。

## 可选的 RIFE 4.9 画外插帧

安装下列两个文件后，使用内置 LTX‑2.5「质量档」参数的新任务会启用 RIFE 画外插帧，「快速档」沿用线性补帧。RIFE 用于减少画外快速运动的重影，原片帧率沿用现有流程。

把文件放到模型目录的 `rife/` 子目录，或设置 `MMD_RIFE_HOME` 直接指定该目录。容器默认读取 `/models/rife`。

| 文件 | SHA‑256 |
| --- | --- |
| [rife_arch.py](https://raw.githubusercontent.com/Fannovel16/ComfyUI-Frame-Interpolation/26545cc2dd95bc3d27f056016300673bdeee78f5/vfi_models/rife/rife_arch.py) | `1cb6a4ef8f38b12cbfc260df4f8656a92e5c89f0e764b8f2339beb411147311c` |
| [rife49.pth](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/rife49.pth) | `e55fd00f3cc184e3c65961f4bb827a9da022e78eed36b055242c0ac30000d533` |

## 导入自己的外围扩画模型

在模型根目录下新建 `outpaint/<模型 ID>/`，然后放入 `model.json` 和配套权重。Docker 中对应 `/models/outpaint/`。Windows 使用 `NUNIF_HOME` 指定的模型目录，默认是项目下的 `.runtime/models`。模型 ID 使用小写英文字母、数字、下划线或连字符，首字符为字母或数字。

按下面的目录放文件。配置里填写文件名，文件名可自行更换。

| 目录 | 配置键 | 用途 |
| --- | --- | --- |
| `diffusion_models/` | `checkpoint` | 基础模型。LTX 支持适配的 safetensors 或 GGUF，H3 使用兼容 FL2VA 工作流的 safetensors。 |
| `vae/` | `video_vae` | 与底模匹配的视频 VAE。 |
| `vae/` | `audio_vae` | LTX 声画联合推理开启时填写。 |
| `text_encoders/` | `text_encoder` | 与底模匹配的文本编码器。LTX‑2.5 使用含投影的一体权重。 |
| `text_encoders/` | `text_projection` | LTX‑2.3 需要单独填写文本投影权重。 |
| `loras/` | `outpaint_lora` | LTX 需要与模型和 VR360 扩画工作流兼容的 IC-LoRA。 |

例如 `outpaint/my-ltx25/model.json` 可以写成：

```json
{
  "label": "我的 LTX-2.5 扩画",
  "family": "ltx25",
  "assets": {
    "checkpoint": "my-ltx25.gguf",
    "video_vae": "my-video-vae.safetensors",
    "text_encoder": "my-text-encoder.safetensors",
    "outpaint_lora": "my-outpaint-lora.safetensors"
  },
  "features": ["source_mask", "front_only"],
  "settings": {
    "steps": 8,
    "cfg": 1.0
  }
}
```

`family` 选择 `ltx2`（LTX‑2.3）、`ltx25`（LTX‑2.5）或 `h3`（H3 FL2VA）。目录导入会复用选定的工作流，其他架构需要另写适配。LTX 使用 GGUF 时仍需按上文安装加载器。

`features` 声明权重兼容的功能。省略或留空时，表内功能均关闭，WebUI 隐藏相应控件。启用的功能仍可通过页面或 `settings` 调整。Union 使用当前工作流对应的控制权重，人物检测和深度图沿用已配置的公共依赖。

| 功能 | 可用于 |
| --- | --- |
| `union`、`source_mask`、`background_extension`、`palette` | LTX 与 H3 |
| `vae_tiling`、`front_only`、`joint_audio`、`camera_lock`、`character_sheet` | LTX |

自定义 LTX 的 `source_mask` 同时允许使用多人独立参考。`camera_lock` 允许使用 D4 与同镜头空景锁定，`character_sheet` 允许全身和背向参考。声明前请确认模型接受相应引导和附加权重。

`settings` 固定指定的参数，例如 LTX 的 `steps`、`sampler`，或 H3 的 `h3_size`、`h3_steps`。固定参数通过配置文件修改，其他兼容参数继续用 WebUI。快速档和质量档按钮用于内置模型。

重启 WebUI 后，在「外围生成模型」下拉框选择带「自定义」标记的模型。缺少文件或配置无效时，该条目会被跳过，原因写入 WebUI 日志。入队任务使用提交时的配置。更换同名权重后重新提交；批处理中已用相同模型配置和权重版本完成的成片会跳过。
