"""Research-only, bounded reuse of the fully patched W4A8 tensors in one task."""

from collections import namedtuple
from contextlib import contextmanager
import json
from unittest.mock import patch
from weakref import ref

import psutil

from comfy import utils
from comfy.model_patcher import get_key_weight
from comfy.quant_ops import QuantizedTensor


MIB = 1 << 20
Backup = namedtuple("Backup", "weight inplace_update")
_owner = None
_uuid = None
_weights = {}
_bytes = 0


@contextmanager
def reuse(patcher, cap_mib):
    global _owner, _uuid, _bytes
    if (_owner is None or _owner() is not patcher.model or _uuid != patcher.patches_uuid):
        _weights.clear()
        _bytes = 0
        _owner = ref(patcher.model)
        _uuid = patcher.patches_uuid

    original = patcher.patch_weight_to_device
    cap = cap_mib * MIB
    hits = misses = cached_this_load = 0

    def cached_patch(key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        global _bytes
        nonlocal hits, misses, cached_this_load
        if (key not in patcher.patches or device_to is None or device_to.type != "cuda"
                or inplace_update or patcher.weight_inplace_update or return_weight or force_cast
                or patcher.offload_device.type != "cpu" or key in patcher.backup):
            return original(key, device_to, inplace_update, return_weight, force_cast)

        weight, setter, _ = get_key_weight(patcher.model, key)
        if not isinstance(weight, QuantizedTensor) or setter is None or weight.device.type != "cpu":
            return original(key, device_to, inplace_update, return_weight, force_cast)

        if key in _weights:
            # Preserve the same original parameter for ComfyUI's normal unpatch path.
            updated = _weights[key].to(device=device_to)
            utils.set_attr_param(patcher.model, key, updated)
            patcher.backup[key] = Backup(weight, False)
            hits += 1
            return None

        misses += 1
        result = original(key, device_to, inplace_update, return_weight, force_cast)
        merged, _, _ = get_key_weight(patcher.model, key)
        if isinstance(merged, QuantizedTensor):
            size = sum(t.nbytes for t in merged.state_dict().values())
            if _bytes + size <= cap and psutil.virtual_memory().available >= 4096 * MIB + size:
                _weights[key] = merged.detach().to(device="cpu")
                _bytes += size
                cached_this_load += 1
        return result

    try:
        with patch.object(patcher, "patch_weight_to_device", cached_patch):
            yield
    finally:
        print("MMD_PATCH_REUSE " + json.dumps({
            "hits": hits, "misses": misses, "added": cached_this_load, "kept": len(_weights),
            "cpu_mib": round(_bytes / MIB, 1), "budget_mib": cap_mib,
        }), flush=True)
