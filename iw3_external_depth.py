import hashlib
import json
import re
import struct
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PureWindowsPath

import yaml


MODEL = "external_depth"
_MAPPER_NAME = r"(?:none|pow2|softplus2?|div_(?:25|10|6|4|2|1)|(?:inv_)?mul_[123]|shift_(?:045|06|08|14|20|30))"
_MAPPER = re.compile(rf"{_MAPPER_NAME}(?:\+{_MAPPER_NAME}=(?:0(?:\.[0-9]+)?|1(?:\.0+)?)?)?")
_IW3_OTHER_IMAGES = {".jpg", ".jpeg", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp", ".dds"}


@dataclass(frozen=True)
class DepthPackage:
    rate: Fraction
    frames: tuple[Path, ...]
    signature: str
    options: dict


def numbered_pngs(directory):
    """Read paths in the same lexicographic order as the pinned iw3 loader."""
    frames = []
    for path in directory.iterdir():
        suffix = path.suffix.lower()
        if suffix != ".png":
            if suffix in _IW3_OTHER_IMAGES:
                raise ValueError("深度目录只能包含逐帧 PNG 图片")
            continue
        if not path.is_file() or path.is_symlink() or not re.fullmatch(r"[0-9]{1,9}", path.stem):
            raise ValueError("深度图须为以连续数字命名的 PNG 普通文件")
        frames.append(path)
    frames.sort(key=lambda path: path.name)
    if not frames:
        raise ValueError("深度目录里没有逐帧 PNG")
    first, digits = int(frames[0].stem), len(frames[0].stem)
    if any(path.stem != f"{i:0{digits}d}" or len(path.stem) != digits for i, path in enumerate(frames, first)):
        raise ValueError("深度图的编号必须连续且位数一致")
    return tuple(frames)


def read_package(manifest, source):
    if manifest.suffix.lower() not in {".yml", ".yaml"} or not manifest.is_file():
        raise ValueError("找不到外部深度的 iw3 YAML 文件")
    with manifest.open("rb") as stream:
        raw = stream.read(262145)
    if len(raw) > 262144:
        raise ValueError("外部深度 YAML 超过 256 KiB")
    try:
        config = yaml.safe_load(raw.decode("utf-8-sig"))
    except (UnicodeError, yaml.YAMLError) as exc:
        raise ValueError("外部深度 YAML 格式无效") from exc
    if not isinstance(config, dict) or config.get("type") != "video":
        raise ValueError("外部深度 YAML 的 type 必须是 video")
    basename = config.get("basename")
    if basename is not None and basename != source.stem:
        raise ValueError("外部深度 YAML 的 basename 与选中的原片文件名不匹配")
    try:
        value = config["fps"]
        rate = Fraction(str(value))
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("外部深度 YAML 须提供有效帧率 fps") from exc
    if rate <= 0 or rate > 60:
        raise ValueError("外部深度帧率须为 0–60 fps 范围内的正数")

    value = config.get("depth_dir") or "depth"
    if not isinstance(value, str) or Path(value).is_absolute() or PureWindowsPath(value).anchor:
        raise ValueError("外部深度的 depth_dir 须使用相对于 YAML 的目录")
    directory = (manifest.parent / value).resolve()
    if not directory.is_relative_to(manifest.parent) or not directory.is_dir():
        raise ValueError("外部深度图须位于 YAML 所在目录或其子目录内")
    frames = numbered_pngs(directory)
    mapper = config.get("mapper", "none")
    if (not isinstance(mapper, str) or len(mapper) > 128
            or not all(_MAPPER.fullmatch(part) for part in mapper.split(":"))):
        raise ValueError("外部深度 YAML 的 mapper 不受支持")
    options = {"mapper": mapper}
    for flag in ("skip_mapper", "skip_edge_dilation"):
        options[flag] = config.get(flag, False)
        if type(options[flag]) is not bool:
            raise ValueError(f"外部深度 YAML 的 {flag} 须为 true 或 false")
    user_data = config.get("user_data", {})
    cuts = user_data.get("scene_boundary", "") if isinstance(user_data, dict) else None
    if not isinstance(cuts, str) or (cuts and not set(cuts.split(",")) <= {frame.stem for frame in frames}):
        raise ValueError("外部深度 YAML 的切镜编号必须对应深度图帧号")
    options["user_data"] = {"scene_boundary": cuts} if cuts else {}

    digest = hashlib.sha256(raw)
    for frame in frames:
        stat = frame.stat()
        digest.update(f"\n{frame.name}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
    return DepthPackage(rate, frames, digest.hexdigest(), options)


def validate_depth_images(package, source_size):
    size = None
    for path in package.frames:
        with path.open("rb") as stream:
            header = stream.read(26)
        if len(header) != 26 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR" or header[24:] != b"\x10\x00":
            raise ValueError(f"深度图 {path.name} 必须是 16 位灰度 PNG")
        current = struct.unpack(">II", header[16:24])
        if size is None:
            size = current
        if current != size or not all(0 < dim <= 8192 for dim in current):
            raise ValueError("深度图的图像尺寸无效或各帧尺寸不一致")
    w, h = source_size
    if abs(size[0] * h / (size[1] * w) - 1) > 0.03:
        raise ValueError("深度图和原片的宽高比不一致")


def write_import_manifest(work, package, rgb_dir, rate, *, stream_rgb=False):
    rgb_frames = ([f"{index:08d}" for index in range(len(package.frames))] if stream_rgb else
                  [path.stem for path in numbered_pngs(rgb_dir)])
    if rgb_frames != [path.stem for path in package.frames]:
        raise ValueError(f"深度图和原片帧序不一致，原片 {len(rgb_frames)} 帧，深度 {len(package.frames)} 帧")
    target = work / "iw3_import.yml"
    # Only pass paths chosen by the application to iw3. Source audio is handled by the caller.
    data = {
        "type": "video", "fps": rate.numerator if rate.denominator == 1 else str(rate),
        "rgb_dir": str(rgb_dir), "depth_dir": str(package.frames[0].parent), **package.options,
    }
    target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return target
