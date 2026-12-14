# Adapted from alisson-anjos/ComfyUI-BFSNodes for MMD2VR on 2026-12-14.
# GPL-3.0, see the project LICENSE and THIRD_PARTY_NOTICES.md.
"""CharacterSheet reference tokens. Adapted from the LTX Best-Face-ID overlap node.
Keep reference tokens separate from SyFe guide tokens and trim them before decoding.
"""
import functools
import logging
import os
import weakref

import folder_paths
import torch

from .reference_temporal_offset import (
    shift_reference_temporal_positions,
)

STRATA_SLOT_WIDTH = 1.5
log = logging.getLogger("LTXIdentityOverlap")
_USE_GPU = os.environ.get("LTX_IDPROJ_ARCFACE_GPU", "0") == "1"
_FACE_APP = None


def _shape(x):
    """Readable shape/structure of tensors, lists, tuples, CompressedTimestep, etc."""
    try:
        if hasattr(x, "shape"):
            return f"T{tuple(x.shape)}"
        if isinstance(x, (list, tuple)):
            return f"{type(x).__name__}[{', '.join(_shape(i) for i in x)}]"
        return type(x).__name__
    except Exception:
        return "?"


# Per-step debug logging. Off by default; toggled by the node's `debug_log` input
# (env var LTX_IDOVERLAP_DEBUG=1 sets the initial value).
_DEBUG_ENABLED = os.environ.get("LTX_IDOVERLAP_DEBUG", "0") == "1"


def _dbg(*a):
    if _DEBUG_ENABLED:
        print("[LTXIdOverlap] " + " ".join(str(x) for x in a), flush=True)


def _rotate_ref_block(pe, start, length, seg_value, theta=10000.0):
    """Rotate RoPE freqs of tokens [start:start+length] by phase = seg_value * theta^(-d/L).
    One reference block's own token range gets its own seg_value (source_id*phase_scale) --
    callers loop this once per stacked reference so each keeps its own RoPE phase tag. With a
    single reference (the common case), this is exactly the old "last ref_len tokens" rotation.

    Two upstream pe formats, detected at runtime (ComfyUI changed this in 2026-07):
    - fused matrix (current): pe = (rotation_matrix, split_mode_bool); rotation_matrix shape
      [B, T, num_heads, L, 2, 2], one true 2x2 rotation matrix per (batch, token, head, freq).
      We compose an additional phase rotation via matmul -- 2D rotation matrices commute, so
      left/right composition order doesn't matter: R(seg*rate) @ R(existing) == R(existing+seg*rate).
    - separate cos/sin (pre-2026-07 ComfyUI): pe = (cos, sin, [split_flag]), each [..., T, L].
    """
    if length <= 0 or seg_value == 0.0:
        return pe
    first = pe[0]
    if torch.is_tensor(first) and first.dim() >= 3 and first.shape[-2:] == (2, 2):
        # fused rotation-matrix format: pe = (matrix[B,T,H,L,2,2], split_mode)
        matrix = first
        rest = tuple(pe[1:])
        L = matrix.shape[-3]
        d = torch.arange(L, device=matrix.device, dtype=torch.float32)
        rate = theta ** (-d / float(L))
        phase = seg_value * rate                          # [L]
        cp = phase.cos().to(matrix.dtype)
        sp = phase.sin().to(matrix.dtype)
        r_phase = torch.stack(
            (torch.stack((cp, -sp), dim=-1), torch.stack((sp, cp), dim=-1)), dim=-2
        )                                                   # [L, 2, 2]
        sub = matrix[:, start:start + length]                # [B, length, H, L, 2, 2]
        rotated = torch.matmul(r_phase, sub)
        matrix = matrix.clone()
        matrix[:, start:start + length] = rotated
        _dbg("rotate ref block (matrix): L", L, "start", start, "length", length, "seg", seg_value)
        return (matrix, *rest)

    # legacy separate cos/sin format
    cos, sin = pe[0], pe[1]
    rest = tuple(pe[2:])
    L = cos.shape[-1]
    d = torch.arange(L, device=cos.device, dtype=torch.float32)
    rate = theta ** (-d / float(L))                      # (0,1], high-freq carries the tag
    phase = (seg_value * rate)                           # [L]
    pc = phase.cos().to(cos.dtype); ps = phase.sin().to(sin.dtype)
    # index the token axis (=-2)
    idx = [slice(None)] * cos.dim()
    idx[-2] = slice(start, start + length)
    idx = tuple(idx)
    c0, s0 = cos[idx], sin[idx]
    cos = cos.clone(); sin = sin.clone()
    cos[idx] = c0 * pc - s0 * ps
    sin[idx] = s0 * pc + c0 * ps
    _dbg("rotate ref block: L", L, "start", start, "length", length, "seg", seg_value)
    return (cos, sin, *rest)


# ---------------- model patches (idempotent, on the av_model instance) ----------------
def _find_ltxv(model):
    m = getattr(model, "model", model)
    m = getattr(m, "diffusion_model", m)
    return m


def _tass_axis_stats(positions):
    """Per-axis (min, max), reduced over every dimension EXCEPT the T/H/W one.

    Two coordinate shapes reach this node: older LTX builds hand out one corner per token,
    [B, 3 (T/H/W), N], while LTX-2.5 hands out patch bounds, [B, 3, N, 2] -- the same shape
    the trainer works in. Reducing over "everything but the axis" is correct for both, and
    keeps a patch's two bounds shifted by the SAME amount instead of by their own separate
    minima (which would squeeze the span).

    The batch is reduced too. Layouts run before the reference tokens are expanded to the CFG
    batch, so target_positions can be [2, ...] while the reference is still [1, ...]; cond and
    uncond share one geometry, so a batch-wide min/max is the same number either way and
    broadcasts into whichever side is batch-1.
    """
    dims = (0,) + tuple(range(2, positions.dim()))
    return positions.amin(dim=dims, keepdim=True), positions.amax(dim=dims, keepdim=True)


def _apply_tass_layout(reference_positions, target_positions, layout: str, strata_start: float | None = None,
                       sidecar_margin_pixels: float = 0.0, use_middle_indices_grid: bool = True):
    """Place reference pixel-coords in a non-overlapping TASS region -- mirrors
    ltx_core.conditioning.reference_layout.apply_reference_layout (kept in sync manually since
    this node can't import the trainer package). Handles both coordinate shapes ComfyUI emits;
    see _tass_axis_stats.
    layout='overlap' returns the input unchanged.
    layout='st_drc' shifts every axis (T, H, W) past the target's own extent.
    layout='strata' shifts ONLY the T axis to an absolute band start (`strata_start`, in the
    same raw pixel/frame units as `reference_positions` -- caller converts from seconds using
    the model's frame_rate), leaving H/W overlapping the target -- see STRATA_SLOT_WIDTH.
    layout='sidecar' places the reference BESIDE the target on the W axis, vertically centred on
    it, and stretches its T span to cover the target's whole clip -- so the reference is present
    for every frame instead of sitting at one instant. This is the layout the replace_refedit
    recipe validated for an object reference.
    """
    if layout == "overlap":
        return reference_positions
    # ComfyUI's pixel coords are int64 (latent corners times integer VAE scale factors), while
    # centring and midpoints are inherently half-pixel maths -- an in-place += of a float shift
    # into a Long tensor just raises "result type Float can't be cast to the desired output
    # type Long". Compute in float and round back on the way out, so callers keep the dtype
    # they passed in (the caller casts to the target grid's dtype when concatenating, and a
    # cast truncates where rounding is what we want).
    coordinate_dtype = reference_positions.dtype
    if not reference_positions.is_floating_point():
        reference_positions = reference_positions.to(torch.float32)
    if not target_positions.is_floating_point():
        target_positions = target_positions.to(torch.float32)

    def _restore(shifted):
        if shifted.dtype == coordinate_dtype:
            return shifted
        return shifted.round().to(coordinate_dtype)

    target_min, target_extent = _tass_axis_stats(target_positions)
    reference_origin, reference_extent = _tass_axis_stats(reference_positions)
    if layout == "st_drc":
        return _restore(reference_positions + (target_extent - reference_origin))
    if layout == "strata":
        if strata_start is None:
            raise ValueError("layout='strata' requires strata_start")
        shifted = reference_positions.clone()
        shifted[:, 0:1, ...] += strata_start - reference_origin[:, 0:1, ...]
        return _restore(shifted)
    if layout == "sidecar":
        if reference_positions.shape[1] < 3:
            raise ValueError(
                f"layout='sidecar' expects at least 3 coordinate axes, got {reference_positions.shape[1]}"
            )
        shifted = reference_positions.clone()
        # H: centraliza a referencia na altura do alvo
        target_center_h = (target_min[:, 1:2, ...] + target_extent[:, 1:2, ...]) * 0.5
        reference_center_h = (reference_origin[:, 1:2, ...] + reference_extent[:, 1:2, ...]) * 0.5
        shifted[:, 1:2, ...] += target_center_h - reference_center_h
        # W: desloca para a direita do alvo, mais a margem
        shifted[:, 2:3, ...] += (
            target_extent[:, 2:3, ...] + float(sidecar_margin_pixels) - reference_origin[:, 2:3, ...]
        )
        # T: a referencia cobre todo o intervalo do alvo. O trainer escreve o par
        # (inicio, fim) = (t_min, t_max), e o modelo o colapsa num unico numero por token --
        # de duas maneiras diferentes, e e por isso que aqui tem um `if`:
        #   use_middle_indices_grid=True  (2.5, e qualquer 2.3 cujo metadata declare) -> (inicio+fim)/2
        #   use_middle_indices_grid=False (2.3 nos checkpoints antigos)                -> so o inicio
        # Escrever (t_min, t_max) nos dois casos poria a referencia no MEIO do clipe no 2.5 e no
        # FRAME 0 no 2.3 -- placements diferentes para o mesmo LoRA. Escrever o ponto medio nos
        # dois bounds da a mesma posicao efetiva sob qualquer uma das regras.
        t_min = target_min[:, 0, 0, 0] if target_min.dim() == 4 else target_min[:, 0, 0]
        t_max = target_extent[:, 0, 0, 0] if target_extent.dim() == 4 else target_extent[:, 0, 0]
        if shifted.dim() == 4 and use_middle_indices_grid:
            shifted[:, 0, :, 0] = t_min
            shifted[:, 0, :, 1] = t_max
        elif shifted.dim() == 4:
            shifted[:, 0, :, :] = ((t_min + t_max) * 0.5).unsqueeze(-1)
        else:
            # Coordenadas legadas [B, 3, N]: um canto por token, lido direto pelo RoPE.
            shifted[:, 0, :] = (t_min + t_max) * 0.5
        return _restore(shifted)
    raise ValueError(f"Unsupported TASS layout {layout!r}")


def _unbound(obj, name):
    """The plain function behind `obj.name`, so closures never pin the instance.

    A bound method carries a strong reference to its instance; captured inside the patch closures
    below it would keep the model alive through its own __dict__ (see _bind_weak).
    """
    function = getattr(type(obj), name, None)
    if function is not None:
        return function
    attribute = getattr(obj, name, None)
    if attribute is None:
        return None
    # Dynamically assigned (already patched by another node): fall back to its underlying
    # function when there is one, otherwise wrap the bound callable and accept the reference.
    return getattr(attribute, "__func__", None) or (lambda _self, *a, **k: attribute(*a, **k))


def _bind_weak(function, instance):
    """Install-ready callable with a method's signature but no reference cycle.

    `instance._x = types.MethodType(fn, instance)` makes instance -> __dict__ -> method ->
    instance, a cycle only a full collection can break. ComfyUI holds a weakref to the model and,
    finding it alive after a run, logs "memory leak with model LTXAV" and forces a full gc every
    execution -- which is what makes repeated runs progressively slower (issue #9). Resolving the
    instance from a weakref at call time keeps the patch working with none of that.
    """
    reference = weakref.ref(instance)

    @functools.wraps(function)
    def patched(*args, **kwargs):
        target = reference()
        if target is None:
            raise RuntimeError("LTXIdentityOverlap: the patched model no longer exists")
        return function(target, *args, **kwargs)

    return patched


def _install_patches(ltxv):
    if getattr(ltxv, "_id_overlap_patched", False):
        return
    orig_process_input = _unbound(ltxv, "_process_input")
    orig_prepare_ts = _unbound(ltxv, "_prepare_timestep")
    orig_prepare_pe = _unbound(ltxv, "_prepare_positional_embeddings")
    orig_process_output = _unbound(ltxv, "_process_output")
    orig_forward_internal = _unbound(ltxv, "_forward")

    if orig_forward_internal is not None:
        def _forward_capture_fps(self, x, timestep, context, attention_mask, frame_rate=25,
                                  transformer_options={}, keyframe_idxs=None, denoise_mask=None, **kwargs):
            # _forward calls _process_input BEFORE _prepare_positional_embeddings (the only
            # other place frame_rate normally reaches) -- process_input needs it EARLIER, to
            # convert the seconds-scale STRATA_SLOT_WIDTH into this step's raw pixel/frame
            # units. Stash here so it's always current, never a step behind.
            self._id_frame_rate = float(frame_rate)
            return orig_forward_internal(
                self, x, timestep, context, attention_mask, frame_rate=frame_rate,
                transformer_options=transformer_options, keyframe_idxs=keyframe_idxs,
                denoise_mask=denoise_mask, **kwargs,
            )
        ltxv._forward = _bind_weak(_forward_capture_fps, ltxv)

    def process_input(self, x, keyframe_idxs, denoise_mask, **kw):
        # Reset per-forward state first so a stale value from a previous run can never leak
        # into this forward (e.g. if ref specs stop arriving after a Comfy update).
        self._id_ref_len = 0
        self._id_blocks = []
        out = orig_process_input(self, x, keyframe_idxs, denoise_mask, **kw)
        ref_specs = kw.get("_id_ref_specs")
        if ref_specs is None:
            ref_specs = (kw.get("transformer_options") or {}).get("_id_ref_specs")
        if not ref_specs:
            return out
        try:
            from comfy.ldm.lightricks.model import latent_to_pixel_coords
            xx, pix, add = out
            is_av = isinstance(xx, (list, tuple))
            vx = xx[0] if is_av else xx
            vco = pix[0] if is_av else pix
            target_len = vx.shape[1]
            self._id_target_len = target_len
            frame_rate = float(getattr(self, "_id_frame_rate", 25.0))
            # Raw pixel/frame units (pre frame_rate-division -- that happens later inside
            # _prepare_positional_embeddings) -- convert to seconds only for the strata math,
            # then back, since STRATA_SLOT_WIDTH is calibrated in seconds on the trainer side.
            target_max_t_raw = float(vco[:, 0, :].amax().item())
            _dbg("process_input IN: is_av", is_av, "| vx", _shape(vx), "| vco", _shape(vco),
                 "| n_refs", len(ref_specs), "| frame_rate", frame_rate)
            blocks = []  # (start, length, seg_value) per ref, in concatenation order
            offset = target_len
            for spec in ref_specs:
                ref_lat = spec["latent"]
                rt, rlc = self.patchifier.patchify(ref_lat.to(dtype=vx.dtype, device=vx.device))
                rpc = latent_to_pixel_coords(latent_coords=rlc, scale_factors=self.vae_scale_factors,
                                             causal_fix=self.causal_temporal_positioning)
                # downscale_factor: this ref was VAE-encoded at target_size/downscale_factor,
                # so its raw pixel-coords only span that smaller extent. Multiply the H/W axes
                # back up by downscale_factor to re-stretch them across the target's actual
                # coordinate range (fewer tokens, same spatial span) -- mirrors ltx_core's
                # VideoConditionByReferenceLatent.apply_to (positions[:,1:3,...] *= downscale_factor).
                dsf = spec.get("downscale_factor", 1)
                if dsf != 1:
                    rpc = rpc.clone()
                    rpc[:, 1, ...] *= dsf
                    rpc[:, 2, ...] *= dsf
                strata_start_raw = None
                if spec["layout"] == "strata":
                    slot = int(spec["strata_slot"])
                    strata_start_sec = target_max_t_raw / frame_rate + (slot + 1) * STRATA_SLOT_WIDTH
                    strata_start_raw = strata_start_sec * frame_rate
                rpc = _apply_tass_layout(
                    rpc, vco, spec["layout"], strata_start=strata_start_raw,
                    sidecar_margin_pixels=spec.get("sidecar_margin_pixels", 0.0),
                    use_middle_indices_grid=bool(getattr(self, "use_middle_indices_grid", False)),
                )
                # Appearance references may be placed before frame zero to reduce the learned
                # overlap frame-0 copy/leak. Old/external specs without this key retain offset 0.
                # The shift is applied AFTER layout placement so it remains explicit for every
                # supported layout; guide/mask specs opt into 0 in LTX Multiple Controls.
                rpc = shift_reference_temporal_positions(
                    rpc,
                    spec.get("temporal_offset_latents", 0),
                    self.vae_scale_factors[0],
                )
                # Learned per-slot tag, added in FEATURE space on the raw patchified tokens --
                # i.e. before patchify_proj, exactly where the trainer adds it (the model's
                # input projection is applied after). Specs without the key are unaffected.
                slot_vector = spec.get("slot_vector")
                if slot_vector is not None:
                    rt = rt + slot_vector.to(device=rt.device, dtype=rt.dtype)
                rt = self.patchify_proj(rt)
                if rt.shape[0] != vx.shape[0]:
                    rt = rt.expand(vx.shape[0], -1, -1)
                if rpc.shape[0] != vco.shape[0]:
                    rpc = rpc.expand(vco.shape[0], *([-1] * (rpc.dim() - 1)))
                rlen = rt.shape[1]
                vx = torch.cat([vx, rt], dim=1)
                vco = torch.cat([vco, rpc.to(vco)], dim=2)
                blocks.append((offset, rlen, float(spec["seg_value"])))
                offset += rlen
            ref_len = offset - target_len
            self._id_ref_len = ref_len
            self._id_blocks = blocks
            add = dict(add); add["_id_ref_len"] = ref_len
            # SyFe and RGB guides precede the reference, retain their actual offset.
            if add.get("num_guide_tokens"):
                add["num_guide_tokens"] += ref_len
            print("AUTO_ID_TOKENS",target_len,ref_len,add.get("num_guide_tokens"),flush=True)
            _dbg("process_input OUT: blocks", blocks, "| target_len", target_len,
                 "| vx", _shape(vx), "| vco", _shape(vco))
            if is_av:
                xx = [vx, xx[1]]; pix = [vco, pix[1]]
            else:
                xx, pix = vx, vco
            return xx, pix, add
        except Exception as e:
            _dbg("ERROR process_input:", repr(e), "| out", _shape(out), "| n_refs", len(ref_specs) if ref_specs else 0)
            raise

    def prepare_timestep(self, timestep, batch_size, hidden_dtype, **kw):
        # Give the ref tokens clean (0) timestep by editing the timestep INPUT before the
        # model's per-frame compression/adaln (mirrors the audio-ref path in av_model).
        # Use ONLY the instance attribute, not kw["_id_ref_len"] — when multi-angle patches
        # are also installed, their process_input sets kw["_id_ref_len"] which we must NOT
        # consume here (that would double-extend the timestep and cause shape mismatches).
        ref_len = getattr(self, "_id_ref_len", 0)
        if ref_len:
            target_len = getattr(self, "_id_target_len", None)
            if timestep.dim() <= 1 and target_len is not None:
                timestep = timestep.view(-1, 1).expand(batch_size, target_len).contiguous()
            if timestep.dim() >= 2 and target_len is not None:
                cur = timestep.shape[1]
                _gm0 = kw.get("grid_mask")
                _full = _gm0.shape[-1] if (_gm0 is not None and hasattr(_gm0, "shape")) else None
                if _full is not None and cur == _full:
                    # Per-token timestep spans the grid-mask domain (video + IC-LoRA guide
                    # tokens, indexed later via timestep[:, grid_mask]). Do NOT trim — append
                    # ref zeros and let the grid_mask pad below keep everything in lockstep.
                    ref_ts = torch.zeros(batch_size, ref_len, *timestep.shape[2:], device=timestep.device, dtype=timestep.dtype)
                    timestep = torch.cat([timestep, ref_ts], dim=1)
                    _dbg("prepare_timestep: grid-domain cur", cur, "-> appended ref", ref_len)
                elif cur > target_len + ref_len:
                    _dbg("prepare_timestep: oversized", cur, "-> trimming to video-only", target_len)
                    timestep = timestep[:, :target_len]
                    cur = target_len
                if (_full is None or timestep.shape[1] != _full + ref_len) and cur == target_len:
                    ref_ts = torch.zeros(batch_size, ref_len, *timestep.shape[2:], device=timestep.device, dtype=timestep.dtype)
                    timestep = torch.cat([timestep, ref_ts], dim=1)
                    _dbg("prepare_timestep: ref_len", ref_len, "| timestep ->", _shape(timestep), "| target_len", target_len)
                else:
                    _dbg("prepare_timestep: skip (cur", cur, "!= target", target_len, ")")
                # Guide nodes (IC-LoRA Guide / Director Guide, etc.) inject a grid_mask that
                # FILTERS x tokens in _process_input (x = x[:, grid_mask]) and later indexes the
                # timestep (timestep[:, grid_mask]). Our ref tokens are appended AFTER that
                # filter, so extend the mask with True for them — keeps modulation and vx in
                # lockstep (False would drop our clean timesteps and desync again).
                gm = kw.get("grid_mask")
                if gm is not None and hasattr(gm, "shape"):
                    gap = timestep.shape[1] - gm.shape[-1]
                    if 0 < gap <= ref_len:
                        pad = torch.ones(*gm.shape[:-1], gap, dtype=gm.dtype, device=gm.device)
                        kw = dict(kw); kw["grid_mask"] = torch.cat([gm, pad], dim=-1)
                        _dbg("prepare_timestep: grid_mask extended by", gap)
        return orig_prepare_ts(self, timestep, batch_size, hidden_dtype, **kw)

    def prepare_pe(self, pixel_coords, frame_rate, x_dtype):
        pe = orig_prepare_pe(self, pixel_coords, frame_rate, x_dtype)
        blocks = getattr(self, "_id_blocks", [])
        theta = getattr(self, "_id_rope_theta", 10000.0)
        if not blocks:
            return pe
        try:
            _dbg("prepare_pe IN: pe struct", _shape(pe), "| blocks", blocks)

            def rot(v_pe):
                for start, length, seg in blocks:
                    v_pe = _rotate_ref_block(v_pe, start, length, seg, theta)
                return v_pe

            # av returns [(v_pe, av_cross_video), (a_pe, av_cross_audio)]; v_pe = (cos, sin, split).
            if isinstance(pe, list) and len(pe) and isinstance(pe[0], (list, tuple)) and isinstance(pe[0][0], (list, tuple)):
                v_pe, cross_v = pe[0][0], pe[0][1]
                v_pe = rot(v_pe)
                pe = [(v_pe, cross_v), pe[1]]
            else:
                pe = rot(pe)
            return pe
        except Exception as e:
            _dbg("ERROR prepare_pe:", repr(e), "| pe", _shape(pe))
            raise

    def process_output(self, x, embedded_timestep, keyframe_idxs, **kw):
        ref_len = getattr(self, "_id_ref_len", 0)
        if ref_len:
            try:
                from comfy.ldm.lightricks.av_model import CompressedTimestep
                _dbg("process_output IN: x", _shape(x), "| et", _shape(embedded_timestep), "| ref_len", ref_len)
                # trim ref tokens from the video stream
                if isinstance(x, (list, tuple)):
                    x = [x[0][:, :x[0].shape[1] - ref_len], *x[1:]]
                    import copy
                    et_list = list(embedded_timestep) if isinstance(embedded_timestep, (list, tuple)) else [embedded_timestep]
                    v_et = et_list[0]
                    if getattr(v_et,"indices",None) is not None:
                        et_list[0] = v_et.expand()[:,:-ref_len]
                    elif isinstance(v_et, CompressedTimestep):
                        # clone + edit slots directly (version-agnostic; some builds lack per_frame kwarg)
                        ppf = max(1, getattr(v_et, "patches_per_frame", 1) or 1)
                        n_ref_frames = max(1, ref_len // ppf)
                        v_et2 = copy.copy(v_et)
                        v_et2.data = v_et.data[:, : v_et.num_frames - n_ref_frames].contiguous()
                        v_et2.num_frames = v_et.num_frames - n_ref_frames
                        et_list[0] = v_et2
                    elif hasattr(v_et, "shape") and v_et.dim() >= 2 and v_et.shape[1] > 1:
                        et_list[0] = v_et[:, : v_et.shape[1] - ref_len]
                    embedded_timestep = et_list
                else:
                    x = x[:, :x.shape[1] - ref_len]
                    if hasattr(embedded_timestep, "shape") and embedded_timestep.dim() >= 2 and embedded_timestep.shape[1] > 1:
                        embedded_timestep = embedded_timestep[:, : embedded_timestep.shape[1] - ref_len]
                _dbg("process_output: trimmed -> x", _shape(x), "| et", _shape(embedded_timestep))
            except Exception as e:
                _dbg("ERROR process_output:", repr(e), "| x", _shape(x), "| et", _shape(embedded_timestep))
                raise
        return orig_process_output(self, x, embedded_timestep, keyframe_idxs, **kw)

    ltxv._process_input = _bind_weak(process_input, ltxv)
    ltxv._prepare_timestep = _bind_weak(prepare_timestep, ltxv)
    ltxv._prepare_positional_embeddings = _bind_weak(prepare_pe, ltxv)
    ltxv._process_output = _bind_weak(process_output, ltxv)
    ltxv._id_overlap_patched = True
    log.info("LTXIdentityOverlap patches installed on %s", type(ltxv).__name__)



class CharacterSheet:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"vae":("VAE",),"reference_image":("IMAGE",),"lora_name":("STRING",)}}
    RETURN_TYPES=("MODEL",)
    FUNCTION="apply"
    CATEGORY="MMD2VR"

    def apply(self,model,vae,reference_image,lora_name):
        import comfy.sd
        import comfy.utils
        path=folder_paths.get_full_path_or_raise("loras",lora_name)
        weights=comfy.utils.load_torch_file(path,safe_load=True)
        m,_=comfy.sd.load_lora_for_models(model,None,weights,1.0,0)
        applied=sum(len(v)-len(model.patches.get(k,[])) for k,v in m.patches.items())
        print("AUTO_ID_LORA",applied,len(weights),flush=True)
        if not applied:
            raise RuntimeError("CharacterSheet LoRA has no matching layers")
        del weights
        ltxv=_find_ltxv(m)
        latent=vae.encode(reference_image[:1,:,:,:3])
        ref_specs=[{"latent":latent,"seg_value":2.0,"layout":"overlap","strata_slot":0,"temporal_offset_latents":0}]
        _install_patches(ltxv)
        ltxv._id_rope_theta = 10000.0
        m.model_options = dict(m.model_options)
        to = dict(m.model_options.get("transformer_options", {}))
        to["_id_ref_specs"] = ref_specs
        m.model_options["transformer_options"] = to

        return (m,)
