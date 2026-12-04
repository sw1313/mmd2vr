"""Feed the iw3 importer normalized RGB frames without a PNG round trip."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys


def video_info(path, *, count=False):
    options = ["-count_packets"] if count else []
    data = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", *options,
                                    "-show_entries", "stream=width,height,codec_name,nb_read_packets",
                                    "-of", "json", str(path)])
    stream, = json.loads(data)["streams"]
    if count and (stream["codec_name"] != "h264" or int(stream["nb_read_packets"]) < 1):
        raise ValueError("流式估深输入须使用应用生成的 H.264 归一化片段")
    return stream


@contextmanager
def stream_rgb(clip, size):
    import numpy as np

    w, h = size
    frame_bytes = w * h * 3
    process = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", str(clip),
                                "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                                "-threads", "4", "-f", "rawvideo", "pipe:1"], stdout=subprocess.PIPE)

    def frames():
        while True:
            raw = process.stdout.read(frame_bytes)
            if not raw:
                if process.wait():
                    raise RuntimeError("流式原片解码失败")
                return
            if len(raw) != frame_bytes:
                raise ValueError("流式原片包含不完整帧")
            yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)

    try:
        yield frames()
    finally:
        if process.poll() is None:
            process.kill()
        process.stdout.close()
        process.wait()


def cuda_rgb_input(transforms, device):
    """Upload bytes and reproduce torchvision's CPU float32 RGB values on the device."""
    import numpy as np
    import torch

    class RawRGB(np.ndarray):
        pass

    levels = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    table = transforms.to_tensor(levels).reshape(-1).to(device)

    class GPUTransforms:
        def __getattr__(self, name):
            return getattr(transforms, name)

        def to_tensor(self, image):
            if not isinstance(image, RawRGB):
                return transforms.to_tensor(image)
            values = torch.from_numpy(image.copy()).to(device).reshape(-1)
            rgb = table.index_select(0, values.to(torch.int32)).view(image.shape)
            return rgb.permute(2, 0, 1).contiguous()

    return lambda pixels: pixels.view(RawRGB), GPUTransforms()


def run_iw3(clip, argv, *, gpu_rgb=None):
    from PIL import Image
    from iw3 import utils
    from iw3.cli import create_parser, iw3_main, set_state_args
    from iw3_external_depth import numbered_pngs
    from nunif.utils.video import pyav_init_cuda_primary_context

    args = create_parser().parse_args(argv)
    config = json.loads(Path(args.input).read_bytes())
    virtual = Path(config["rgb_dir"]).resolve()
    names = [str(virtual / path.name) for path in numbered_pngs(Path(config["depth_dir"]))]
    geometry = video_info(clip)
    original_loader = utils.ImageLoader
    original_transforms = utils.TF
    consumed = 0
    make_rgb = Image.fromarray
    if gpu_rgb is None:
        gpu_rgb = os.getenv("MMD_IW3_GPU_RGB", "1") == "1"

    with stream_rgb(clip, (geometry["width"], geometry["height"])) as source:
        def images():
            nonlocal consumed
            for name, pixels in zip(names, source, strict=True):
                consumed += 1
                yield make_rgb(pixels), {"filename": name}

        class Loader:
            def __new__(cls, *args, **kwargs):
                if kwargs.get("files") == names:
                    return images()
                return original_loader(*args, **kwargs)

            @staticmethod
            def listdir(directory, *args, **kwargs):
                if Path(directory).resolve() == virtual:
                    return names
                return original_loader.listdir(directory, *args, **kwargs)

        pyav_init_cuda_primary_context()
        set_state_args(args)
        transforms = original_transforms
        device = args.state["device"]
        if gpu_rgb and device.type == "cuda":
            make_rgb, transforms = cuda_rgb_input(original_transforms, device)
            print("iw3 原片 RGB 字节上传 CUDA", flush=True)
        utils.ImageLoader = Loader
        utils.TF = transforms
        try:
            iw3_main(args)
        finally:
            utils.ImageLoader = original_loader
            utils.TF = original_transforms
    if consumed != len(names):
        raise ValueError("原片与深度帧没有完整配对")


if __name__ == "__main__":
    run_iw3(Path(sys.argv[1]), sys.argv[2:])
