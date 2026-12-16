"""Project body references at the measured scale, clipping at the viewing boundary."""

import numpy as np


def _continue_axis(coord, length, focal):
    """Follow the slope at each source edge instead of fitting an infinite plane."""
    half = 0.5 * length
    center = half - 0.5
    dist = coord - center
    mask = np.abs(dist) > half
    step = focal + half * half / focal
    arc = np.arctan2(np.abs(dist[mask]), focal) - np.arctan2(half, focal)
    out = coord.copy()
    out[mask] = center + np.copysign(half + arc * step, dist[mask])
    return out


def _project_axis(coord, length, focal):
    """Match the rim locally and keep the true perspective near the poles."""
    half = length / 2
    edge = np.arctan2(half, focal)
    angle = np.arctan2(np.abs(coord - (half - 0.5)), focal)
    # An angular extrapolation alone maps the entire zenith to part of one
    # reference row. Return smoothly to the camera rays over half the free arc.
    t = np.clip((angle - edge) * 2 / (np.pi / 2 - edge), 0, 1)
    weight = 1 - t * t * (3 - 2 * t)
    return coord + weight * (_continue_axis(coord, length, focal) - coord)


def outside_reference(geom, x, y, unit):
    """Skip a guide if its subject falls entirely outside the extended frame."""
    if not getattr(geom, "natural_framing", False):
        return False
    for center, length in zip((x, y), geom.size):
        half = length / 2
        remaining = np.arctan2(geom.focal, half)
        span = remaining * (geom.focal + half * half / geom.focal)
        if abs(center - (half - 0.5)) > half + span + unit:
            return True
    return False


def reference_coords(geom):
    """One shared map for face, upper-body, and leg guides, including depth."""
    if not getattr(geom, "natural_framing", False):
        return geom.px, geom.py
    saved = getattr(geom, "_person_coords", None)
    if saved is not None and saved[0] is geom.px:
        return saved[1:]
    width, height = geom.size
    focal = geom.focal
    # A character sheet uses a disk whose horizontal coordinate is already
    # angular. Its back hemisphere must never be filled by a front-facing guide.
    if hasattr(geom, "id_rays"):
        x = geom.px.copy()
        back = geom.id_rays[..., 2] <= 0
    else:
        x = _project_axis(geom.px, width, focal)
        cols = geom.px.shape[1]
        back = np.broadcast_to(
            np.abs(np.arange(cols) + 0.5 - cols / 2) >= cols / 4, x.shape
        )
    y = _project_axis(geom.py, height, focal)
    x[back] = y[back] = -1.0e6
    geom._person_coords = (geom.px, x, y)
    return x, y


def vertical_step(slope, available, required, natural):
    """Keep the shoulder scale even if the crown is outside the visible arc."""
    step = 1 / max(slope, 0.1)
    return step if natural else min(step, 0.94 * available / required)


def prompt(text):
    return (
        text.rstrip()
        + " Keep the original framing and body proportions. Heads and limbs can extend beyond the frame."
    )
