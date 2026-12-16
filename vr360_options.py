"""Controls shared by the VR360 submission API and the WebUI."""

import json
import logging
import math
import os
from pathlib import Path
import re
from dataclasses import dataclass

DEFAULT_PROMPT = "360 degree equirectangular panorama, high quality, detailed video"
DEFAULT_OUTPAINT_CHECKPOINT = "360vroutpaint_v2_step09000.safetensors"
STEP7000_OUTPAINT_CHECKPOINT = "360vroutpaint_v2_step07000.safetensors"
DEFAULT_VIEW_ZOOM = 1.0
LTX_DEFAULT_MODE = "VR180 110°"
LTX_DEFAULT_CURVATURE = 100
LTX_DEFAULT_FPS = 24
LTX_DEFAULT_WINDOW_FRAMES = 121
LTX_DEFAULT_OPENING_FRAMES = 153
VIEW_ZOOM_RANGE = (1.0, 1.25)
LTX_FRONT_WIDTH = 768
SYFE_UNION = "syfe-union-step05000.safetensors"
UNION_LABELS = {"official": "官方 Union · 0.5×", "syfe": "SyFe Union · 1.0×"}
H3_PROMPT = "Forward view. Continue the same animated scene and motion. High quality, detailed video. Match the original 3D animation, surface materials, texture detail, lighting direction, and soft shadows. Preserve each visible character's proportions and the continuity of their movements."
H3_NEGATIVE = 'extra limbs, missing limbs, fused limbs, disconnected arms or legs, duplicated bodies, malformed hands, extra fingers, flickering textures, blurry details, smeared surface textures, flat painted backdrops'
CHECKPOINTS = [
    DEFAULT_OUTPAINT_CHECKPOINT,
    STEP7000_OUTPAINT_CHECKPOINT,
]
OUTPAINT_MIX_FIELDS = ("outpaint_mix_enabled", "outpaint_checkpoint_secondary", "outpaint_mix_percent")
CAMERA_FIELDS = ('camera_lock', 'camera_lock_strength', 'camera_lock_threshold', 'camera_lock_feather', 'background_lock')
SEAM_FIELDS = (*CAMERA_FIELDS, "stereo_extension", "stereo_extent", "observed_verify")
CHOICES = {
    "union_variant": tuple(UNION_LABELS),
    "outpaint_checkpoint": CHECKPOINTS,
    "outpaint_checkpoint_secondary": CHECKPOINTS,
    "sampler": ["euler_ancestral", "euler", "heun"],
    "window_frames": [9, 17, 33, 49, 65, 89, 121],
    "opening_window_frames": [9, 17, 33, 49, 65, 89, 121, 153],
    "generation_order": ["自动", "正序", "倒序"],
    "depth_size": [280, 392, 518],
    "vae_tile": [256, 384, 512, 640],
    "offload_streams": [2, 4],
    "iw3_batch": [1, 2, 4],
    "png_compression": [0, 1, 4],
}

# Label, default, minimum, maximum and slider step. Boolean values use a checkbox.
CONTROLS = {
    "union_enabled": ("Union 外围深度控制", True, None, None, None),
    "union_variant": ("LTX Union 模型", "official", None, None, None),
    "union_weight": ("Union 模型权重", 1.0, 0, 1, 0.05),
    "depth_attention": ("深度引导强度", 1.0, 0, 1, 0.05),
    "texture_enabled": ("简化外围纹理（保留轮廓）", True, None, None, None),
    "texture_mix": ("纹理简化混合强度", 0.45, 0, 1, 0.05),
    "texture_radius": ("双边滤波半径（像素）", 4, 1, 8, 1),
    "texture_sigma1": ("第一遍颜色差阈值（σ）", 32, 1, 100, 1),
    "texture_sigma2": ("第二遍颜色差阈值（σ）", 28, 1, 100, 1),
    "texture_space": ("双边滤波空间范围（σ，像素）", 5, 1, 16, 1),
    "finish_feather": ("纹理和配色的外侧过渡宽度（像素）", 12, 0, 64, 1),
    "palette_enabled": ("按同镜头原片背景调整外围配色", False, None, None, None),
    "palette_strength": ("原片配色强度", 0.85, 0, 1, 0.05),
    "outpaint_checkpoint": ("第一扩画 LoRA", DEFAULT_OUTPAINT_CHECKPOINT, None, None, None),
    "outpaint_mix_enabled": ("混合两款扩画 LoRA", True, None, None, None),
    "outpaint_checkpoint_secondary": ("第二扩画 LoRA", STEP7000_OUTPAINT_CHECKPOINT, None, None, None),
    "outpaint_mix_percent": ("第二扩画 LoRA 占比（%）", 20, 0, 100, 1),
    "outpaint_weight": ("扩画 LoRA 权重", 1.0, 0, 1.5, 0.05),
    "source_strength": ("原片参考引导强度", 1.0, 0, 1, 0.05),
    "prompt": ("生成提示词", DEFAULT_PROMPT, None, None, None),
    "sampler": ("采样器", "euler_ancestral", None, None, None),
    "steps": ("扩画采样步数", 8, 2, 32, 1),
    "cfg": ("提示词引导（CFG）", 1.0, 1, 3, 0.1),
    "window_frames": ("后续生成窗口上限（帧）", LTX_DEFAULT_WINDOW_FRAMES, None, None, None),
    "opening_window_frames": ("同镜头首窗口上限（帧）", LTX_DEFAULT_OPENING_FRAMES, None, None, None),
    "generation_order": ("首窗口引导顺序", "自动", None, None, None),
    "window_overlap": ("长镜头窗口重叠（帧）", 8, 0, 32, 1),
    "split_shots": ("自动按镜头切分", True, None, None, None),
    "seed_per_shot": ("按镜头递增种子", True, None, None, None),
    "vae_tiled": ("分块编码和解码", True, None, None, None),
    "vae_tile": ("VAE 分块大小（像素）", 512, None, None, None),
    "depth_enabled": ("使用外围深度图引导", True, None, None, None),
    "depth_strength": ("深度参考帧强度", 1.0, 0, 1, 0.05),
    "depth_size": ("深度模型输入尺寸", 392, None, None, None),
    "depth_smoothing": ("深度时序中值半径（帧）", 2, 0, 8, 1),
    "protect_actors": ("保护出框人物附近的扩画区域", True, None, None, None),
    "person_threshold": ("人物检测置信度", 0.307, 0.05, 0.95, 0.001),
    "depth_margin": ("深度引导距原片的留白（像素）", 12, 0, 64, 1),
    "depth_feather": ("深度引导外围过渡宽度（像素）", 40, 1, 128, 1),
    "texture_passes": ("纹理滤波遍数", 2, 1, 2, 1),
    "seam_strength": ("画外亮度校正强度（倍）", 1.0, 0, 1.5, 0.05),
    "seam_contrast": ("画外对比度校正强度（倍）", 1.0, 0, 1.5, 0.05),
    "observed_strength": ("双眼原帧补边混合强度", 1.0, 0, 1, 0.05),
    "background_lock": ("同镜头空景锁定（New SyFe）", False, None, None, None),
    "observed_verify": ("自动拒绝错贴补片", True, None, None, None),
    "donor_radius": ("双眼补边前后搜索范围（60 fps 等效帧）", 65, 5, 120, 1),
    "donor_count": ("双眼补边候选帧数", 12, 3, 24, 1),
    "detail_strength": ("外围动漫细节强度", 1.0, 0, 1, 0.05),
    "detail_fps": ("外围细节采样帧率", 10, 1, 30, 1),
    "contour_enabled": ("二维外围接缝融合", True, None, None, None),
    "contour_strength": ("二维接缝融合强度", 1.0, 0, 1, 0.05),
    "contour_width": ("二维接缝外侧宽度（输出像素）", 64, 8, 128, 1),
    "source_mask_enabled": ("使用原片有效区域参考掩码", True, None, None, None),
    "source_mask_inside": ("原片有效区域权重", 1.0, 0, 1, 0.05),
    "source_mask_outside": ("原片以外区域权重", 0.10, 0, 1, 0.05),
    "portrait_enabled": ("局部脸参考", True, None, None, None),
    "natural_framing": ("保持人物比例，允许自然出框", True, None, None, None),
    "zoom_reference": ("快速变焦头肩参考", True, None, None, None),
    "multi_reference": ("多人独立跟踪与姿态参考", True, None, None, None),
    "body_depth": ("按人物比例引导画外头肩与躯干", False, None, None, None),
    "character_sheet": ("自动全身多视图参考（CharacterSheet）", False, None, None, None),
    "rear_reference": ("自动背向参考", True, None, None, None),
    "rear_continuity": ("背向镜头跨窗口连续参考", True, None, None, None),
    "source_attention": ("原片参考注意力强度", 1.0, 0, 1, 0.05),
    "detector_cuda": ("使用 GPU 检测人物", True, None, None, None),
    "offload_streams": ("模型权重传输流数", 2, None, None, None),
    "joint_audio": ("扩画时联合推算音频和画面", True, None, None, None),
    "iw3_batch": ("原片立体估深批大小", 1, None, None, None),
    "png_compression": ("扩画中间帧 PNG 压缩等级", 0, None, None, None),
    "guide_extension_enabled": ("生成前延续外围背景", True, None, None, None),
    "guide_extension_width": ("背景延续宽度（全景引导图像素）", 40, 4, 96, 1),
    "guide_extension_margin": ("人物框外保护距离（原帧引导图像素）", 15, 0, 64, 1),
    "guide_extension_contrast": ("背景取色的局部亮度差上限", 45, 5, 100, 1),
    "guide_extension_blur": ("背景取色平滑半径（高斯 σ）", 3.0, 0.5, 8, 0.5),
    "camera_lock": ("锁定原片坐标（D4）", True, None, None, None),
    "camera_lock_strength": ("原片锁定强度", 1.0, 0.0, 1.0, 0.05),
    "camera_lock_threshold": ("锁定起始覆盖率", 0.50, 0.1, 0.95, 0.05),
    "camera_lock_feather": ("参考图柔化宽度（像素）", 44, 4, 128, 1),
    "stereo_extension": ("逐眼延伸接缝视差", True, None, None, None),
    "stereo_extent": ("画外视差延伸宽度（像素）", 56, 16, 96, 1),
    "front_only": ("只生成前半球", True, None, None, None),
}

H3_FIELDS = {
    "h3_size": ("H3 生成画布（每边像素）", 512, None, None, None),
    "h3_union": ("使用 H3 Union 2.0 · INT8 ConvRot", True, None, None, None),
    "h3_strength": ("H3 Union 控制强度", 1.0, 0.05, 2.0, 0.05),
    "h3_steps": ("H3 采样步数", 20, 2, 40, 1),
    "h3_cfg": ("H3 提示词引导（CFG）", 1.25, 1, 4, 0.05),
    "h3_sampler": ("H3 采样器", "res_multistep", None, None, None),
    "h3_prompt": ("H3 正向提示词", H3_PROMPT, None, None, None),
    "h3_negative": ("H3 负向提示词", H3_NEGATIVE, None, None, None),
    "h3_window": ("H3 单窗口上限（帧）", 141, None, None, None),
    "h3_overlap": ("H3 窗口重叠（帧）", 8, 0, 32, 1),
}
CHOICES.update(h3_size=[448, 512, 640], h3_window=[39, 73, 107, 141], h3_sampler=["res_multistep", "euler"])
H3_CHECKPOINTS = {
    "h3": "MiniMax-H3_FL2VA-NVFP4.safetensors",
    "h3_hq": "MiniMax-H3_FL2VA-NVFP4-HQ.safetensors",
}
MODEL_CHOICES = [("H3 FL2VA · NVFP4", "h3"), ("H3 FL2VA · NVFP4 HQ", "h3_hq"),
                 ("LTX-2.3 · VR360", "ltx2"), ("LTX-2.5 · Distilled Q4_K_M", "ltx25"),
                 ("LTX-2.5 · Distilled W4A8", "ltx25_w4a8")]
LTX25_ASSETS = {
    "diffusion_models": "LTX-2.5-Distilled-Q4_K_M.gguf",
    "text_encoders": "gemma4-12b-with-proj-ltx-2.5-nvfp4.safetensors",
    "vae": "ltx-2.5-video-vae-conv-bf16.safetensors",
}
LTX25_AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
LTX25_W4A8 = "ltx25_w4a8"
LTX25_W4A8_CHECKPOINT = "ltx-2.5-22b-distilled-transformer-w4a8.safetensors"
LTX25_MODELS = ("ltx25", LTX25_W4A8)


@dataclass(frozen=True)
class Optimization:
    label: str
    env: str
    default: bool | int
    help: str


DEPTH_OPTIMIZATIONS = {
    "dp2_stream_rgb": Optimization(
        "原片 RGB 直读", "MMD_ENABLE_DP2_RGB_STREAM", True,
        "Depth Pro 2 Base 与双眼合成直接读取 8 位原片帧流。关闭时先写原片 PNG。"),
    "dp2_prefetch_rgb": Optimization(
        "预读原片 RGB 帧", "MMD_DP2_PREFETCH_RGB", True,
        "启用 RGB 直读时提前读取和缩放下一批原片帧，与估深并行。"),
    "dp2_png_workers": Optimization(
        "深度 PNG 写入线程数", "MMD_DP2_PNG_WORKERS", 0,
        "控制无损深度图写盘并行度。自动时，原片直读用 4 线程，文件输入用 1 线程。"),
    "dp2_png_sub_filter": Optimization(
        "深度 PNG 使用 Sub 滤波", "MMD_DP2_PNG_SUB_FILTER", True,
        "在支持此滤波的 OpenCV 中加快无损 PNG 写盘，保留深度值。"),
    "iw3_gpu_rgb": Optimization(
        "双眼合成在 GPU 转换 RGB", "MMD_IW3_GPU_RGB", True,
        "启用 RGB 直读时，以 8 位字节上传原画，在 CUDA 上转换为浮点数。"),
}
EXTERIOR_OPTIMIZATIONS = {
    "seam_preserve_contrast": Optimization(
        "校正接缝时保留局部纹理对比", "MMD_SEAM_PRESERVE_CONTRAST", True,
        "开启接缝亮度校正时，按局部平均亮度修正，保留细小纹理的对比。"),
    "crop_texture_filter": Optimization(
        "仅滤波最终可见的外围区域", "MMD_CROP_TEXTURE_FILTER", True,
        "外围纹理简化适用时，仅对 VR180 投影会用到的区域滤波，并保留采样所需边缘。"),
    "detail_channels_last": Optimization(
        "优化外围动漫细节的显存布局", "MMD_DETAIL_CHANNELS_LAST", True,
        "外围细节使用整帧推理时，采用 channels_last 布局以降低显存开销。"),
    "crop_foreground_projection": Optimization(
        "只投影双眼原片的有效行", "MMD_CROP_FOREGROUND_PROJECTION", True,
        "在适用的 8 位曲面 VR180 中，缩小原片投影的计算范围，保留全部可见原画。"),
}
DELIVERY_OPTIMIZATIONS = {
    "stream_vr180_projection": Optimization(
        "流式 VR180 投影", "MMD_STREAM_VR180_PROJECTION", True,
        "用于开启二维接缝融合和外围动漫细节的 8 位 VR180。使用曲率或非 1.00× 倍率时直接把双眼和细节层送入编码。失败时使用中间文件。"),
    "guarded_projection": Optimization(
        "单卡按镜头并行", "MMD_VR180_GUARDED_PROJECTION", False,
        "开启流式投影后，让扩画与合成重叠。需要交接显存的长窗口会在采样前结束当前编码分段，采样完成后继续封装。"),
    "window_resume": Optimization(
        "保留扩画窗口用于续跑", "MMD_ENABLE_WINDOW_CACHE", True,
        "重试同一任务时复用已完成的扩画窗口，任务成功后清理。"),
}
SAMPLING_OPTIMIZATIONS = {
    "reuse_conditioning": Optimization(
        "跨任务复用提示词编码", "MMD_REUSE_CONDITIONING", True,
        "仅保留最近一次文本条件。提示词或编码器变化时重新编码，关闭后只在当前任务内复用。"),
    "late_handoff": Optimization(
        "等待编码时准备长窗口", "MMD_LATE_HANDOFF", True,
        "单卡按镜头并行时，提前做引导编码。显存允许时同时加载权重，仍等 NVENC 释放显存后再采样。"),
    "partial_residency": Optimization(
        "窗口间保留部分模型权重", "MMD_PARTIAL_RESIDENCY", True,
        "前半球扩画的下一窗不超过 81 帧时，为编解码留出空间后复用部分权重。长窗前和最后一窗后卸载主模型。"),
}
LEGACY_OPTIMIZATION_CHOICES = ("seam_preserve_contrast", "stream_vr180_projection", "window_resume")
# Keep the existing positional submit API order.
OPTIMIZATIONS = {
    **DEPTH_OPTIMIZATIONS,
    **DELIVERY_OPTIMIZATIONS,
    **EXTERIOR_OPTIMIZATIONS,
    **SAMPLING_OPTIMIZATIONS,
}


def optimization_default(name, *, env=None):
    env = os.environ if env is None else env
    setting = OPTIMIZATIONS[name]
    value = env.get(setting.env)
    if name == "window_resume" and env.get("MMD_DISABLE_WINDOW_CACHE"):
        return False
    if value is None:
        return setting.default
    if name == "dp2_png_workers":
        return int(value)
    return value == "1"


def optimization_overrides(values, *, depth_model, outpaint_model):
    applicable = {}
    if depth_model:
        applicable.update(DEPTH_OPTIMIZATIONS)
    if outpaint_model:
        applicable.update(EXTERIOR_OPTIMIZATIONS)
        applicable.update(DELIVERY_OPTIMIZATIONS)
        if outpaint_model == LTX25_W4A8:
            applicable.update(SAMPLING_OPTIMIZATIONS)
    unknown = values.keys() - OPTIMIZATIONS.keys()
    if unknown:
        raise ValueError(f"未知流程优化参数 {sorted(unknown)}")
    overrides = {}
    for name in applicable:
        value = values.get(name)
        if value is None or (name in LEGACY_OPTIMIZATION_CHOICES and value == "auto"):
            continue
        setting = OPTIMIZATIONS[name]
        if name == "dp2_png_workers":
            if type(value) is not int or not 0 <= value <= 4:
                raise ValueError(f"{setting.label}须为自动或 1–4")
        else:
            if name in LEGACY_OPTIMIZATION_CHOICES and value in ("enabled", "disabled"):
                value = value == "enabled"
            if type(value) is not bool:
                raise ValueError(f"{setting.label}须为开关")
        if value != optimization_default(name):
            overrides[name] = value
    return overrides


def apply_optimization_environment(env, overrides):
    for name, value in overrides.items():
        variable = OPTIMIZATIONS[name].env
        if name == "window_resume":
            env.pop("MMD_DISABLE_WINDOW_CACHE", None)
        if name == "dp2_png_workers" and value == 0:
            env.pop(variable, None)
        else:
            env[variable] = str(int(value))


def ltx25_path():
    if explicit := os.environ.get("MMD_LTX25_HOME"):
        return Path(explicit)
    return Path(__file__).resolve().parent / ".runtime" / "models" / "ltx25"


def ltx25_available(selection="ltx25"):
    home = ltx25_path()
    if home is None:
        return False
    if not all((home / "models" / kind / name).is_file()
               for kind, name in LTX25_ASSETS.items() if kind != "diffusion_models"):
        return False
    if not (home / "models" / "vae" / LTX25_AUDIO_VAE).is_file():
        return False
    diffusion = home / "models" / "diffusion_models"
    if selection == LTX25_W4A8:
        checkpoint = diffusion / LTX25_W4A8_CHECKPOINT
        return checkpoint.is_file()
    return ((diffusion / LTX25_ASSETS["diffusion_models"]).is_file()
            and (home / "gguf_nodes" / "__init__.py").is_file())


def syfe_union_path():
    home = ltx25_path()
    if home:
        path = home / "models" / "loras" / SYFE_UNION
        if path.is_file():
            return path
    return None


def available_model_choices():
    builtins = [item for item in MODEL_CHOICES
                if item[1] not in LTX25_MODELS or ltx25_available(item[1])]
    root = custom_models_root()
    if not root.is_dir():
        return builtins
    for folder in sorted(root.iterdir()):
        if not (folder / "model.json").is_file():
            continue
        selection = CUSTOM_PREFIX + folder.name
        try:
            manifest = custom_model(selection)
            style_options({"outpaint_model": selection}, manifest)
        except (OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("跳过自定义扩画模型 %s：%s", folder.name, exc)
            continue
        builtins.append((f"{manifest['label']} · 自定义", selection))
    return builtins


LTX_ONLY = {
    *CAMERA_FIELDS,
    "outpaint_checkpoint", "outpaint_weight", "prompt", "sampler", "steps", "cfg",
    *OUTPAINT_MIX_FIELDS,
    "window_frames", "opening_window_frames", "generation_order", "window_overlap", "vae_tiled", "vae_tile", "source_strength",
    "source_attention", "union_enabled", "union_variant", "union_weight", "depth_enabled", "depth_strength",
    "depth_attention", "depth_size", "depth_smoothing", "protect_actors", "depth_margin",
    "depth_feather", "joint_audio", "portrait_enabled", "natural_framing", "zoom_reference", "multi_reference", "body_depth", "character_sheet", "rear_reference", "rear_continuity",
    "front_only",
}

CUSTOM_PREFIX = "custom:"
CUSTOM_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
CUSTOM_ASSET_DIRS = {
    "checkpoint": "diffusion_models", "video_vae": "vae", "audio_vae": "vae",
    "text_encoder": "text_encoders", "text_projection": "text_encoders", "outpaint_lora": "loras",
}
# Absent capabilities disable both the operation and its related controls.
CUSTOM_FEATURES = {
    "union": {
        "union_enabled": False, "union_variant": "official", "union_weight": 0.0,
        "depth_enabled": False, "depth_strength": 0.0, "depth_attention": 0.0, "body_depth": False,
        "depth_size": 392, "depth_smoothing": 0, "protect_actors": False,
        "depth_margin": 0, "depth_feather": 1,
        "h3_union": False, "h3_strength": 1.0,
    },
    "source_mask": {
        "source_mask_enabled": False, "source_mask_inside": 1.0, "source_mask_outside": 0.0,
        "source_attention": 1.0, "portrait_enabled": False, "multi_reference": False,
    },
    "camera_lock": {"camera_lock": False, "camera_lock_strength": 0.0, "camera_lock_threshold": CONTROLS["camera_lock_threshold"][1],
                    "camera_lock_feather": CONTROLS["camera_lock_feather"][1], "background_lock": False},
    "character_sheet": {"character_sheet": False, "rear_reference": False, "rear_continuity": False},
    "vae_tiling": {"vae_tiled": False, "vae_tile": 512},
    "joint_audio": {"joint_audio": False},
    "front_only": {"front_only": False},
    "background_extension": {
        "guide_extension_enabled": False, "guide_extension_width": 40,
        "guide_extension_margin": 15, "guide_extension_contrast": 45, "guide_extension_blur": 3.0,
    },
    "palette": {"palette_enabled": False, "palette_strength": 0.0},
}
CUSTOM_FAMILY_FEATURES = {
    "ltx2": set(CUSTOM_FEATURES), "ltx25": set(CUSTOM_FEATURES),
    "h3": {"union", "source_mask", "background_extension", "palette"},
}


def custom_models_root():
    return (Path(os.getenv("NUNIF_HOME", Path(__file__).resolve().parent / ".runtime/models"))
            / "outpaint").resolve()


def custom_model_folder(selection):
    model_id = selection.removeprefix(CUSTOM_PREFIX)
    if not selection.startswith(CUSTOM_PREFIX) or not CUSTOM_ID.fullmatch(model_id):
        raise ValueError("无效的自定义扩画模型 ID")
    root = custom_models_root()
    folder = (root / model_id).resolve()
    if folder.parent != root or folder.name != model_id:
        raise ValueError("自定义扩画模型目录须位于模型根目录内")
    return folder


def custom_model_files(selection, assets):
    folder = custom_model_folder(selection)
    paths = {}
    for role, name in assets.items():
        suffixes = (".safetensors", ".gguf") if role == "checkpoint" else (".safetensors",)
        if (role not in CUSTOM_ASSET_DIRS or not isinstance(name, str) or name != name.strip()
                or not name.isprintable() or any(c in name for c in "/\\:\r\n") or Path(name).suffix.lower() not in suffixes):
            raise ValueError(f"自定义扩画模型的 {role} 须为模型文件名")
        path = folder / CUSTOM_ASSET_DIRS[role] / name
        if not path.resolve().is_relative_to(folder) or not path.is_file():
            raise ValueError(f"自定义扩画模型 {folder.name} 缺少有效的 {role} 文件")
        paths[role] = path
    return paths


def unsupported_custom_settings(manifest):
    features = set(manifest["features"])
    settings = {
        key: neutral
        for feature, controls in CUSTOM_FEATURES.items()
        if feature not in features
        for key, neutral in controls.items()
    }
    if not features.intersection({"union", "background_extension", "palette"}):
        settings.update(detector_cuda=False, person_threshold=CONTROLS["person_threshold"][1])
    if manifest["family"] != "h3":
        settings["outpaint_mix_enabled"] = False
    return settings


def model_file_versions(paths):
    revisions = {}
    for role, path in paths.items():
        info = path.stat()
        revisions[role] = [info.st_size, info.st_mtime_ns]
    return revisions


def custom_model(selection):
    folder = custom_model_folder(selection)
    path = folder / "model.json"
    if not path.is_file() or path.resolve().parent != folder or path.stat().st_size > 65536:
        raise ValueError(f"缺少可读取的自定义模型配置 {folder.name}/model.json")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"自定义扩画模型 {folder.name} 的 model.json 格式无效") from exc
    if not isinstance(manifest, dict) or manifest.keys() - {"label", "family", "assets", "features", "settings"}:
        raise ValueError("自定义扩画模型配置包含未知字段")
    label, family = manifest.get("label"), manifest.get("family")
    if not isinstance(label, str) or not 1 <= len(label.strip()) <= 80 or not label.isprintable():
        raise ValueError("自定义扩画模型的 label 须为 1–80 个字符")
    if not isinstance(family, str) or family not in CUSTOM_FAMILY_FEATURES:
        raise ValueError("自定义模型须使用 ltx2、ltx25 或 h3 工作流")
    features = manifest.get("features", [])
    if (not isinstance(features, list) or any(not isinstance(item, str) for item in features)
            or set(features) - CUSTOM_FAMILY_FEATURES[family]):
        raise ValueError("自定义模型声明了这个工作流不支持的功能")
    assets = manifest.get("assets")
    required = {"checkpoint", "video_vae", "text_encoder"}
    if family != "h3":
        required.add("outpaint_lora")
    if family == "ltx2":
        required.add("text_projection")
    if "joint_audio" in features:
        required.add("audio_vae")
    if not isinstance(assets, dict) or assets.keys() != required:
        raise ValueError(f"自定义模型的 assets 须填写 {', '.join(sorted(required))}")
    paths = custom_model_files(selection, assets)
    if paths["checkpoint"].suffix.lower() == ".gguf" and (family == "h3" or not gguf_loader_path().is_file()):
        raise ValueError("H3 自定义工作流使用 safetensors，LTX 的 GGUF 需要安装 GGUF 加载器")
    settings = manifest.get("settings", {})
    allowed = set(CONTROLS) - {"outpaint_checkpoint"}
    if family == "h3":
        allowed = (allowed - LTX_ONLY) | H3_FIELDS.keys()
    result = dict(label=label.strip(), family=family, assets=assets, features=sorted(set(features)))
    if not isinstance(settings, dict) or settings.keys() - (allowed - unsupported_custom_settings(result).keys()):
        raise ValueError("自定义模型的 settings 包含未知、禁用或由权重文件指定的参数")
    return {**result, "settings": settings, "versions": model_file_versions(paths)}


def gguf_loader_path():
    return ltx25_path() / "gguf_nodes" / "__init__.py"


# The submit endpoint takes these six fields before the extended controls.
BASE_FIELDS = ("match_stage", "seam_luma", "generation_fps", "seed", "observed_edges", "anime_detail")

GROUPS = {
    "原片坐标锁定": CAMERA_FIELDS,
    "扩画与采样": (
        "match_stage",
        "front_only",
        "outpaint_checkpoint",
        *OUTPAINT_MIX_FIELDS,
        "outpaint_weight",
        "prompt",
        "generation_fps",
        "sampler",
        "steps",
        "cfg",
        "generation_order",
        "opening_window_frames",
        "window_frames",
        "window_overlap",
        "split_shots",
        "seed",
        "seed_per_shot",
        "vae_tiled",
        "vae_tile",
    ),
    "原片参考与掩码": (
        "source_strength", "source_attention", "source_mask_enabled",
        "source_mask_inside", "source_mask_outside", "portrait_enabled", "natural_framing", "zoom_reference", "multi_reference", "body_depth", "character_sheet", "rear_reference", "rear_continuity",
    ),
    "生成前外围背景延续": (
        "guide_extension_enabled", "guide_extension_width", "guide_extension_margin",
        "guide_extension_contrast", "guide_extension_blur",
    ),
    "Union 外围深度": (
        "union_enabled",
        "union_variant",
        "union_weight",
        "depth_enabled",
        "depth_strength",
        "depth_attention",
        "depth_size",
        "depth_smoothing",
        "protect_actors",
        "person_threshold",
        "depth_margin",
        "depth_feather",
    ),
    "外围纹理和配色": (
        "texture_enabled",
        "texture_mix",
        "texture_passes",
        "texture_radius",
        "texture_sigma1",
        "texture_sigma2",
        "texture_space",
        "palette_enabled",
        "palette_strength",
        "finish_feather",
    ),
    "接缝亮度与轮廓融合": (
        "seam_luma",
        "seam_strength",
        "seam_contrast",
        "contour_enabled",
        "contour_strength",
        "contour_width",
    ),
    "双眼原帧补边": (
        "stereo_extension", "stereo_extent",
        "observed_edges",
        "observed_verify",
        "observed_strength",
        "donor_radius",
        "donor_count",
    ),
    "外围动漫细节": (
        "anime_detail",
        "detail_strength",
        "detail_fps",
    ),
    "推理与中间帧": (
        "detector_cuda", "offload_streams", "joint_audio", "iw3_batch", "png_compression",
    ),
}

CONTROL_INFO = {
    "camera_lock": "采样前单独编码原片，约束画内位置，帮助窗柱等轮廓跨过接缝。每个窗口多一次编码，画外细纹可能变软。",
    "background_lock": "质量档默认开启，快速档关闭。配合 D4，在同镜头的后续窗口复用可信背景，给出框人物留出活动空间。切镜或匹配失败时跳过。",
    "camera_lock_strength": "越高越贴近原片位置，降低可给模型更多调整空间。调至 0 会跳过额外编码。",
    "camera_lock_threshold": "原片覆盖比例超过该值的采样格才逐渐锁定。调高可减少边界附近的约束。",
    "camera_lock_feather": "仅对单独编码的参考图生效。越宽，向画外延续的颜色过渡到平滑背景越慢。",
    "stereo_extension": "用左右眼各自的原片采样位置调整画外接缝，随距离逐渐减弱。保留双眼原片区域。",
    "stereo_extent": "在每眼 640 像素宽的合成层上计算。过宽可能拉弯远处线条，过窄可能留下跳变。",
    "front_only": "使用 768×640 前向画布，覆盖前方 180° 并在左右各留 18° 余量。关闭时生成完整 360°，交付仍为双眼 VR180。",
    "guide_extension_enabled": "无匹配舞台时，在原片轮廓外延续平滑背景颜色，减轻扩画模型沿边界生成黑框的倾向。",
    "guide_extension_width": "在 1280×640 全景引导图上向外延伸的距离。颜色向远端逐渐淡出。",
    "guide_extension_margin": "在当前和相邻引导帧的人物检测框外额外留白，减少将头发或衣服颜色延伸到外围。",
    "guide_extension_contrast": "局部亮度差达到该值时跳过取色。调低会更严格地避开轮廓和纹理。",
    "guide_extension_blur": "从原帧边缘取色时的高斯平滑尺度。调大可减少延伸到外围的细碎纹理。",
    "outpaint_checkpoint": "用于补全全景的第一款 LoRA。开启混合时，第一款占比为 100% 减去第二款占比。",
    "outpaint_mix_enabled": "在同一次 LTX 扩画采样中混合两款 LoRA。启用后下方的第二款权重和比例生效。",
    "outpaint_checkpoint_secondary": "开启混合时使用。默认与第一款搭配为 step9000 80%、step7000 20%。",
    "outpaint_mix_percent": "第二款 LoRA 占总权重的百分比。0 仅用第一款，100 仅用第二款。",
    "outpaint_weight": "调整扩画 LoRA 对基础模型的影响。调高会更偏向该检查点学到的全景构图。",
    "prompt": "描述希望生成的外围场景。修改文字可能改变布景和画风，自定义文字需加载文本编码器。",
    "sampler": "选择每一步更新画面的算法。更换算法后，即使种子相同，外围也可能改变。",
    "steps": "每个窗口的去噪迭代次数。增加步数通常延长推理时间，可能改变外围细节。",
    "cfg": "控制生成时对提示词的偏重。高于 1 会加强文本引导，可能改变原片场景的延续。",
    "window_frames": "后续窗口的帧数上限。121 帧在 24 fps 时约 5 秒。关闭自动切分时，整段使用这一上限。",
    "opening_window_frames": "每个镜头的首窗口可参考的帧数。153 帧在 24 fps 时约 6.4 秒。短镜头按实际长度处理，需启用自动按镜头切分。",
    "generation_order": "自动仅在开头人物上身被裁切、首窗口后段有清楚的头肩参考时使用倒序。也可强制首窗口正序或倒序。需启用自动按镜头切分，后续窗口和成片按正序处理。",
    "window_overlap": "相邻窗口共用的生成帧数。增加重叠可延长衔接过渡，也会重复计算更多帧。",
    "split_shots": "检测画面切换并从新镜头重新生成外围，减少上一个镜头的布景混入。",
    "seed_per_shot": "按镜头编号给起始种子加一。关闭时每个镜头使用同一个起始种子。",
    "vae_tiled": "将编码或解码的画面拆成小块以降低显存需求。关闭会改变显存占用和生成结果。",
    "vae_tile": "启用分块时每块的边长。较大的块需要更多显存，较小的块需要处理更多分块。",
    "source_strength": "控制连续原帧作为视觉引导输入的强度。调低后外围更容易偏离原片。",
    "source_attention": "调节生成时对原帧引导的整体注意力，与有效区和外围的局部权重配合使用。",
    "source_mask_enabled": "按原片覆盖范围给视觉参考分配权重，可帮助外围延续原场景。最终合成仍会贴回原片中心。",
    "source_mask_inside": "开启参考掩码时生效。提高此值会保留更多对原片有效区域的参考，黑色物体也属于有效区。",
    "character_sheet": "质量档默认开启，快速档关闭。单人镜头在开头 10 秒内匹配全身参考板。多人镜头按轨迹匹配原片不同镜头的全身视图，用于推算身体比例和挑选局部参考。身份不明时跳过。",
    "rear_reference": "配合全身多视图参考，根据连续多帧的肩胯朝向选择背面参考。多人镜头按人判断，背向时不使用正脸。",
    "rear_continuity": "单人背向镜头配合 D4 延续画外内容，需要至少 8 帧重叠。多人镜头按重叠区轨迹延续每个人的参考和姿态，遇到切镜或身份冲突时重选。",
    "body_depth": "在 Union 深度引导开启时生效。单人使用全身多视图匹配到的比例，多人沿各自轨迹定位。只引导画外头肩与躯干，重叠不清或参考不足时跳过。",
    "natural_framing": "沿用原片边缘的人物尺度。普通近景、快速变焦和多人镜头允许头部、手脚只露出一部分。已有脸部、躯干和腿部参考按可见范围裁切，具体效果取决于参考和模型。",
    "zoom_reference": "开启局部脸参考、自动切镜和原片参考掩码时，对不足 9 张不同输入帧的快速变焦镜头逐帧匹配。只在单人头肩出框且服饰特征能连续对应时补充画外参考。需要 DWPose 和 ISNet。",
    "multi_reference": "多人出框时，按人跟踪服饰和关节，结合身体比例和姿态引导画外头肩与腿脚。搭配全身多视图参考时会从其他镜头挑选同一人物的参考。匹配不清时跳过。需要自动切镜、原片参考掩码、人物检测、DWPose 和 ISNet。",
    "portrait_enabled": "只引导画外脸部。多人镜头需开启多人独立跟踪，按人对齐眼睛和脸部姿态。需自动切分、原片参考掩码和 DWPose，朝向不明时跳过。",
    "source_mask_outside": "开启参考掩码时生效。调低会弱化对原片外填充区域的参考，也会弱化该处已有的舞台参考。",
    "union_enabled": "加载 Union 控制 LoRA，使扩画可以使用外围深度条件。关闭后跳过这条引导。",
    "union_variant": "官方 Union 的参考图宽高各缩为 0.5×，SyFe 使用 1.0×。所选模型在同一遍扩画采样中生效。",
    "union_weight": "调节 Union LoRA 对基础模型的影响。降低后对外围结构和材质的约束可能减弱。",
    "depth_enabled": "启用 Union 时，将估计的场景深度作为额外视频参考，帮助模型延续空间布局。",
    "depth_strength": "调整深度视频参考帧作为生成条件的强度。需要同时开启 Union 和外围深度图。",
    "depth_attention": "调整模型对深度参考的注意力。调低会减弱深度图对扩画布局的影响。",
    "depth_size": "外围引导估深时的输入尺寸。增大可保留更细的空间变化，也会增加计算量。",
    "depth_smoothing": "用前后相邻帧的中值平滑背景深度拟合。设为 0 时仅使用当前帧。",
    "protect_actors": "在靠近原片边界的人物周围减弱背景深度引导，为出框肢体留出空间。",
    "person_threshold": "筛选人物检测框的最低置信度。调低会保留更多候选框，也可能误判背景。",
    "depth_margin": "原片边界外暂不施加深度引导的距离。增大可给接缝和出框物体留下更多空间。",
    "depth_feather": "留白外逐渐增强深度引导的距离。增大可使从弱到强的过渡更缓。",
    "texture_enabled": "用保边滤波简化外围的细碎材质，尽量保留轮廓，使生成区更接近动漫画面。",
    "texture_mix": "外围使用滤波结果的比例。0 保留生成纹理，1 使用完整滤波结果。",
    "texture_radius": "滤波时搜索周围像素的半径。半径越大，会综合更大范围内的纹理。",
    "texture_passes": "控制保边滤波运行一遍或两遍。第二遍可以进一步简化小纹理。",
    "texture_sigma1": "第一遍滤波允许混合的颜色差异。数值越大，色差较大的像素也能被平滑。",
    "texture_sigma2": "第二遍滤波的颜色差异尺度，仅在选择两遍滤波时生效。",
    "texture_space": "滤波对邻近像素距离的容许程度。增大后较远的像素也能影响结果。",
    "finish_feather": "在原片边缘外逐渐引入纹理简化和配色。增加宽度使这两种处理过渡得更缓。",
    "palette_enabled": "从同镜头原片背景取样，用其颜色校正生成的外围。开启后可能改变外围色调。",
    "palette_strength": "控制背景配色修正的幅度。0 保留生成色彩，较高值更接近原片背景样本。",
    "seam_strength": "按可见重叠区匹配画外平均亮度。0 关闭此项，1 为自动估算量，1.5 为其 150%。",
    "seam_contrast": "按重叠区的亮部和暗部匹配画外对比度。0 关闭此项，1 为自动估算量，1.5 为其 150%。",
    "contour_enabled": "在最终投影的原片轮廓外融合亮度和颜色，减轻竖边和拐角处的框感。",
    "contour_strength": "调节最终二维接缝融合的修正幅度。设为 0 时保留融合前的像素。",
    "contour_width": "最终输出上沿原片轮廓向外融合的距离。较宽的范围会影响更远的外围。",
    "observed_strength": "找到同镜头可对齐的原帧像素时，控制它们覆盖生成边缘的比例。",
    "observed_verify": "启用邻帧补边时，跳过有多个相似位置或反向匹配不回原处的补片，减少局部色块闪烁。被跳过的区域保留扩画结果。",
    "donor_radius": "在当前帧前后多远寻找可用于补边的同镜头画面。实际搜索范围按原片帧率换算。",
    "donor_count": "同镜头补边时最多比较的候选帧数。增加候选可扩大选择，也需要更多匹配计算。",
    "detail_strength": "开启动漫细节增强后，调节外围细节层的混合强度。越高，细节处理越明显。",
    "detail_fps": "每秒计算外围动漫细节的次数。降低可减少细节处理量，快速运动时细节更新也变慢。",
    "detector_cuda": "优先使用 GPU 检测人物，为深度引导和取色提供人物框。关闭时使用 CPU。",
    "offload_streams": "模型显存卸载时并行传输权重的 CUDA 流数。支持 2 或 4 条，实际速度取决于设备。",
    "joint_audio": "在扩画推理时联合计算音频和画面，可能影响外围内容。成片音轨取自原片。",
    "iw3_batch": "原片立体估深每批处理的数量。增大批次会改变显存需求，也可能改变视差。",
    "png_compression": "扩画临时 PNG 的无损压缩等级。0 通常写入更快，较高等级可节省临时磁盘空间。",
}


# Values are copied into the editable form and into each new job.
SPEED_PRESETS = {
    name: {"generation_fps": LTX_DEFAULT_FPS, "detail_fps": 10, "detector_cuda": True}
    for name in ("质量", "快速")
}
LTX_DEFAULTS = {
    "mode": LTX_DEFAULT_MODE,
    "curvature": LTX_DEFAULT_CURVATURE,
    "view_zoom": DEFAULT_VIEW_ZOOM,
    "generation_fps": LTX_DEFAULT_FPS,
    **{name: CONTROLS[name][1] for name in (
        "outpaint_checkpoint", *OUTPAINT_MIX_FIELDS, *SEAM_FIELDS, "steps", "front_only", "union_enabled", "union_variant", "union_weight",
        "depth_enabled", "depth_strength",
        "depth_attention", "window_frames", "opening_window_frames", "generation_order", "portrait_enabled", "natural_framing", "zoom_reference", "multi_reference", "body_depth", "character_sheet", "rear_reference", "rear_continuity",
    )},
}


def rife_model_dir():
    models = os.getenv("NUNIF_HOME")
    default = Path(models) / "rife" if models else Path(__file__).resolve().parent / ".runtime/models/rife"
    return Path(os.getenv("MMD_RIFE_HOME") or default)


def rife_available():
    path = rife_model_dir()
    return (path / "rife49.pth").is_file() and (path / "rife_arch.py").is_file()


def outpaint_adapters(options, primary=None):
    if primary is None:
        primary = options.get("outpaint_checkpoint", DEFAULT_OUTPAINT_CHECKPOINT)
    if not options.get("outpaint_mix_enabled"):
        return ((primary, 1.0),)
    secondary = options["outpaint_checkpoint_secondary"]
    percent = options["outpaint_mix_percent"]
    if primary == secondary or percent == 0:
        return ((primary, 1.0),)
    if percent == 100:
        return ((secondary, 1.0),)
    adapters = ((primary, (100 - percent) / 100), (secondary, percent / 100))
    return tuple(sorted(adapters, key=lambda adapter: adapter[1], reverse=True))


def style_options(values, manifest=None):
    values = dict(values)
    rife_enabled = values.pop("rife_enabled", False)
    if type(rife_enabled) is not bool:
        raise ValueError("RIFE 画外插帧须为布尔值")
    selection = values.pop("outpaint_model", "ltx2")
    if not isinstance(selection, str):
        raise ValueError("无效的扩画模型")
    if selection.startswith(CUSTOM_PREFIX):
        manifest = custom_model(selection) if manifest is None else manifest
        backend = manifest["family"]
        values.update(manifest["settings"])
        values.update(unsupported_custom_settings(manifest))
        values.pop("outpaint_checkpoint", None)
        values.pop("h3_checkpoint", None)
    else:
        backend = selection
    if backend not in (*H3_CHECKPOINTS, "ltx2", *LTX25_MODELS):
        raise ValueError("无效的扩画模型")
    if backend in LTX25_MODELS and not ltx25_available(backend) and manifest is None:
        label = "W4A8" if backend == LTX25_W4A8 else "Q4_K_M"
        raise ValueError(f"本服务缺少 LTX-2.5 {label} 或所需配套文件")
    controls = dict(CONTROLS)
    checkpoint = values.pop("h3_checkpoint", H3_CHECKPOINTS.get(backend))
    if backend in H3_CHECKPOINTS:
        if checkpoint not in H3_CHECKPOINTS.values() or (backend == "h3_hq" and checkpoint != H3_CHECKPOINTS[backend]):
            raise ValueError("无效的 H3 FL2VA 权重")
        for key in LTX_ONLY:
            values.pop(key, None)
            controls.pop(key)
        controls.update(H3_FIELDS)
    else:
        for key in H3_FIELDS:
            values.pop(key, None)
    unknown = values.keys() - controls.keys()
    if unknown:
        raise ValueError(f"未知扩画参数 {sorted(unknown)}")
    result = {"outpaint_model": "h3"} if backend in H3_CHECKPOINTS else {}
    if backend in LTX25_MODELS:
        result["outpaint_model"] = backend
    if backend in H3_CHECKPOINTS and checkpoint != H3_CHECKPOINTS["h3"]:
        result["h3_checkpoint"] = checkpoint
    for key, (label, default, low, high, _) in controls.items():
        value = values.get(key, default)
        if key in CHOICES:
            if type(value) is bool or value not in CHOICES[key]:
                raise ValueError(f"无效的{label}")
            value = type(default)(value)
        elif key in ("prompt", "h3_prompt", "h3_negative"):
            if not isinstance(value, str) or not value.strip() or len(value) > 4096:
                raise ValueError("提示词须为 1–4096 个字符")
            value = value.strip()
        elif type(default) is bool:
            if type(value) is not bool:
                raise ValueError(f"{label}须为开关")
        else:
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not low <= value <= high
            ):
                raise ValueError(f"{label}须在 {low}–{high} 内")
            if type(default) is int and int(value) != value:
                raise ValueError(f"{label}须为整数")
            value = type(default)(value)
        result[key] = value
    if not result.get("outpaint_mix_enabled"):
        for key in OUTPAINT_MIX_FIELDS:
            result.pop(key, None)
    if (result.get("h3_overlap", 0) >= result.get("h3_window", 1)
            or result.get("window_overlap", 0) >= result.get("window_frames", 1)
            or (result.get("split_shots") and result.get("window_overlap", 0) >= result.get("opening_window_frames", 1))):
        raise ValueError("窗口重叠帧数必须小于窗口上限")
    if rife_enabled and backend in LTX25_MODELS and manifest is None and result.get("union_variant") == "syfe":
        if not rife_available():
            raise ValueError("本服务缺少 RIFE 4.9 权重或配套实现")
        result["rife_enabled"] = True
    if manifest:
        result["custom_model"] = {"id": selection, **manifest}
    if result.get("union_variant") == "syfe" and (not manifest or result["union_enabled"]):
        if syfe_union_path() is None:
            raise ValueError("本服务缺少 SyFe Union 权重")
    else:
        # Preserve IDs and behavior for official Union jobs and previously saved tasks.
        result.pop("union_variant", None)
    return result

H3_INFO = {
    "h3_size": "等距鱼眼画布的边长，包含保护边。调整它会改变推理耗时、显存占用和外围细节。头显输出尺寸由单眼上限控制。",
    "h3_union": "在同一次 H3 采样中用原片和遮罩控制外围。快速档关闭，质量档开启。",
    "h3_strength": "开启 H3 Union 后生效。调整外围对可见原片轮廓的跟随程度。",
    "h3_steps": CONTROL_INFO["steps"], "h3_cfg": CONTROL_INFO["cfg"],
    "h3_prompt": "描述希望向外围延续的动作、材质和光照。",
    "h3_negative": "描述希望避免的错误。CFG 大于 1 时生效。",
    "h3_sampler": CONTROL_INFO["sampler"], "h3_window": "单次生成窗口的帧数上限。短镜头按实际长度处理。",
    "h3_overlap": CONTROL_INFO["window_overlap"],
}
