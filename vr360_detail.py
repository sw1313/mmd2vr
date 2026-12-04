"""Anime SR luminance detail from the A reference render."""

import cv2 as cv
import numpy as np
import torch


def detail(im, net, gate):
    rgb = (
        torch.from_numpy(cv.cvtColor(im, cv.COLOR_BGR2RGB))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to("cuda", torch.float16)
        / 255
    )
    # 2x display detail from the model's native 4x result. The input is the shared FP8 backdrop.
    with torch.inference_mode():
        pred = net(rgb)
        half = torch.nn.functional.avg_pool2d(pred, 2).clamp(0, 1)
        rgb8 = (
            half[0].mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
        )
    ref = cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        (1280, 1280),
        interpolation=cv.INTER_LANCZOS4,
    ).astype("f")
    lum = cv.cvtColor(rgb8, cv.COLOR_RGB2GRAY).astype("f")
    diff = lum - ref
    extra = 0.72 * (diff - cv.GaussianBlur(diff, (0, 0), 2.0)) + 0.43 * (
        ref - cv.GaussianBlur(ref, (0, 0), 2.3)
    )
    return np.uint8(np.rint(128 + np.clip(extra, -14, 14) * gate))


def apply_tiles(source, layer, tile, halo, scale, channels):
    h, w = source.shape[-2:]
    layout = torch.channels_last if source.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
    output = torch.empty((1, channels, scale * h, scale * w), dtype=source.dtype, device=source.device,
                         memory_format=layout)
    for y in range(0, h, tile):
        y1 = min(y + tile, h)
        ys, ye = max(y - halo, 0), min(y1 + halo, h)
        for x in range(0, w, tile):
            x1 = min(x + tile, w)
            xs, xe = max(x - halo, 0), min(x1 + halo, w)
            values = layer(source[..., ys:ye, xs:xe])
            output[..., scale*y:scale*y1, scale*x:scale*x1] = values[
                ..., scale*(y-ys):scale*(y1-ys), scale*(x-xs):scale*(x1-xs)]
    return output


def tiled_tail(descriptor, tile, trunk_tile=0):
    model = descriptor.model
    layers = model.model
    expected = ("Conv2d", "ShortcutBlock", "Upsample", "Conv2d", "LeakyReLU", "Upsample",
                "Conv2d", "LeakyReLU", "Conv2d", "LeakyReLU", "Conv2d")
    if model.shuffle_factor is not None or tuple(type(layer).__name__ for layer in layers) != expected:
        raise ValueError("Expected the x4 anime RRDBNet with nearest upsampling and 3×3 convolutions")
    if any(layer.kernel_size != (3, 3) or layer.padding != (1, 1)
           for layer in layers if isinstance(layer, torch.nn.Conv2d)):
        raise ValueError("The tiled tail requires same-size 3×3 convolutions")
    trunk, tail = layers[:2], layers[2:]
    body = layers[1].sub
    if trunk_tile and tuple(type(layer).__name__ for layer in body) != ("RRDB",) * 6 + ("Conv2d",):
        raise ValueError("Expected six RRDB blocks before the low-resolution output convolution")

    def forward(rgb):
        if trunk_tile:
            residual = feat = layers[0](rgb)
            # Each RRDB contains three five-convolution dense blocks.
            for block in body[:-1]:
                feat = apply_tiles(feat, block, trunk_tile, 15, 1, feat.shape[1])
            feat = residual + body[-1](feat)
        else:
            feat = trunk(rgb)
        return apply_tiles(feat, tail, tile, 3, 4, 3).clamp_(0, 1)

    return forward
