"""Group the per-module CUDA barriers during research-only full residency loading."""

from contextlib import contextmanager
import json
from unittest.mock import patch

import comfy.model_patcher as patcher_module


@contextmanager
def batched_barriers(device, group):
    torch = patcher_module.torch
    seen = 0

    class Cuda:
        def __getattr__(self, name):
            return getattr(torch.cuda, name)

        def synchronize(self, requested=None):
            nonlocal seen
            if requested is not None:
                return torch.cuda.synchronize(requested)
            seen += 1
            if seen % group == 0:
                torch.cuda.synchronize(device)

    class Torch:
        cuda = Cuda()

        def __getattr__(self, name):
            return getattr(torch, name)

    try:
        with patch.object(patcher_module, "torch", Torch()):
            yield
    finally:
        if seen % group:
            torch.cuda.synchronize(device)
        print("MMD_LOAD_BARRIERS " + json.dumps({
            "modules": seen, "group": group, "barriers": (seen + group - 1) // group,
        }), flush=True)
