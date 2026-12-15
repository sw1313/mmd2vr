"""Reproduce the reference workstation's float32 ancestral noise on CUDA."""

from functools import lru_cache
from contextlib import nullcontext
from unittest.mock import patch

import torch


# torch.randn assigns one Philox subsequence per CUDA thread and scatters
# each group of four draws with a stride capped by the GPU's SM count.
# Preserve the 5070 Ti reference layout independently of the executing GPU.
REFERENCE_THREADS = 70 * 1536
BLOCK = 256

_SOURCE = r"""
extern "C" __global__ void ancestral(float *out, int size, int round0,
                                     int key_lo, int key_hi) {
    int seq = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int start = seq, r = round0; start < size; start += stride * 4, ++r) {
        unsigned x = r, y = 0, z = seq, w = 0, k0 = key_lo, k1 = key_hi;
        for (int i = 0; i < 10; ++i) {
            unsigned a = __umulhi(0xd2511f53u, x) ^ w ^ k1;
            unsigned b = __umulhi(0xcd9e8d57u, z) ^ y ^ k0;
            w = x * 0xd2511f53u;
            y = z * 0xcd9e8d57u;
            x = b;
            z = a;
            k0 += 0x9e3779b9u;
            k1 += 0xbb67ae85u;
        }
        for (int pair = 0; pair < 2; ++pair) {
            int j = start + pair * 2 * stride;
            if (j >= size) break;
            const float unit = 2.3283064365386963e-10f;
            const float angle = unit * 6.283185307179586f;
            float u = (pair ? z : x) * unit + 0.5f * unit;
            float v = (pair ? w : y) * angle + 0.5f * angle;
            float radius = sqrtf(-2.0f * logf(u));
            float s, c;
            __sincosf(v, &s, &c);
            out[j] = s * radius;
            if (j + stride < size) out[j + stride] = c * radius;
        }
    }
}
"""


@lru_cache(None)
def _kernel(device):
    from torch.utils import cpp_extension

    # Runtime-only PyTorch distributions ship NVRTC without CUDA SDK headers.
    # This kernel has no includes.
    headers = (nullcontext() if cpp_extension.CUDA_HOME else
               patch.object(cpp_extension, "include_paths", return_value=[]))
    with torch.cuda.device(device), headers:
        return torch.cuda._compile_kernel(_SOURCE, "ancestral")


def reference_draw(x, seed):
    size = x.numel()
    blocks = min((size + BLOCK - 1) // BLOCK, REFERENCE_THREADS // BLOCK)
    rounds = (size - 1) // (4 * BLOCK * blocks) + 1
    kernel = _kernel(x.device)
    offset = 0

    def draw(sigma, sigma_next):
        nonlocal offset
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        with torch.cuda.device(x.device):
            kernel(grid=(blocks, 1, 1), block=(BLOCK, 1, 1),
                   args=[out, size, offset, seed & 0xffffffff, (seed >> 32) & 0xffffffff])
        offset += rounds
        return out

    return draw


def consistent_noise():
    from comfy.k_diffusion import sampling

    original = sampling.default_noise_sampler

    def make_noise(x, seed=None):
        if seed is None or not x.is_cuda or x.dtype != torch.float32 or not x.numel():
            return original(x, seed=seed)
        try:
            draw = reference_draw(x, int(seed))
        except (ImportError, AttributeError, RuntimeError, OSError) as exc:
            print(f"VR360 统一采样噪声不可用，使用原生随机数：{exc}", flush=True)
            return original(x, seed=seed)
        print(f"VR360 统一采样噪声 seed={seed} elements={x.numel()}", flush=True)
        return draw

    return patch.object(sampling, "default_noise_sampler", make_noise)
