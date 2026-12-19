"""Synthetic corruptions of a ground-truth organ mask.

Each (subject, organ) pair is assigned one of 12 strata from an MD5 hash. Stratum 0
leaves the mask (nearly) intact; higher strata chain more and harsher operations, so
the Dice of the corrupted masks spans the whole [0, 1] range.
"""
from __future__ import annotations

import hashlib
from typing import Tuple

import numpy as np
from scipy import ndimage

N_STRATA = 12


def stratum(subject_id: str, organ_idx: int, organ: str, n_strata: int = N_STRATA) -> int:
    key = f"{subject_id}|{organ_idx}|{organ}"
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % max(1, n_strata)


def corrupt(gt: np.ndarray, rng: np.random.Generator, stratum: int, n_strata: int = N_STRATA) -> np.ndarray:
    """Corrupt a binary mask with a strength set by ``stratum``; returns float32 {0, 1}."""
    m = (gt > 0.5).copy()
    if not m.any():
        return m.astype(np.float32)
    n_strata = max(2, n_strata)
    s = int(stratum) % n_strata

    if s == 0:
        u = rng.random()
        if u < 0.42:
            return m.astype(np.float32)
        if u < 0.72:
            return ndimage.binary_dilation(m, iterations=1).astype(np.float32)
        m = np.roll(m, [int(rng.integers(-2, 3)) for _ in range(3)], axis=(0, 1, 2))
        return m.astype(np.float32)

    hi_light = max(1, n_strata // 4)
    hi_mid = max(hi_light + 1, (2 * n_strata) // 3)
    hi_strong = max(hi_mid + 1, n_strata - 2)

    if s <= hi_light:
        for _ in range(int(rng.integers(1, 3))):
            m = _apply_op(m, int(rng.choice([1, 2, 3, 4, 6])), rng)
        return m.astype(np.float32)

    if s <= hi_mid:
        for _ in range(int(rng.integers(2, 4))):
            m = _apply_op(m, int(rng.integers(0, 9)), rng)
        return m.astype(np.float32)

    if s <= hi_strong:
        for _ in range(int(rng.integers(3, 6))):
            m = _apply_op(m, int(rng.integers(0, 9)), rng)
        m = _strip_boundary_band(m, rng, frac=float(rng.uniform(0.15, 0.45)))
        return m.astype(np.float32)

    if s == n_strata - 1:
        for _ in range(int(rng.integers(5, 9))):
            m = _apply_op(m, int(rng.integers(0, 9)), rng)
        m = _anisotropic_erode(m, rng, iters=int(rng.integers(2, 6)))
        m = _ghost_shift_or(m, rng)
        m = _random_halfspace_cut(m, rng)
        m = _strip_boundary_band(m, rng, frac=float(rng.uniform(0.2, 0.55)))
        return m.astype(np.float32)

    for _ in range(int(rng.integers(4, 7))):
        m = _apply_op(m, int(rng.integers(0, 9)), rng)
    m = _anisotropic_erode(m, rng, iters=int(rng.integers(1, 4)))
    m = _strip_boundary_band(m, rng, frac=float(rng.uniform(0.15, 0.4)))
    if rng.random() < 0.55:
        m = _ghost_shift_or(m, rng)
    return m.astype(np.float32)


def _apply_op(m: np.ndarray, op: int, rng: np.random.Generator) -> np.ndarray:
    if not m.any():
        return m
    if op == 0:
        return ndimage.binary_erosion(m, iterations=int(rng.integers(1, 5)))
    if op == 1:
        return ndimage.binary_dilation(m, iterations=int(rng.integers(1, 5)))
    if op == 2:
        return ndimage.binary_opening(m, iterations=int(rng.integers(1, 4)))
    if op == 3:
        return ndimage.binary_closing(m, iterations=int(rng.integers(1, 4)))
    if op == 4:
        return np.roll(m, [int(rng.integers(-10, 11)) for _ in range(3)], axis=(0, 1, 2))
    if op == 5:
        return _add_cavity(m, rng)
    if op == 6:
        return _add_island(m, rng)
    if op == 7:
        return _drop_random_cc(m, rng)
    if op == 8:
        return _keep_random_ccs(m, rng)
    return m


def _strip_boundary_band(m: np.ndarray, rng: np.random.Generator, frac: float) -> np.ndarray:
    k = int(rng.integers(1, 4))
    band = ndimage.binary_dilation(m, iterations=k) & ~ndimage.binary_erosion(m, iterations=k)
    if not band.any():
        return m
    out = m.copy()
    out[band & (rng.random(m.shape) < frac)] = False
    return out


def _anisotropic_erode(m: np.ndarray, rng: np.random.Generator, iters: int) -> np.ndarray:
    axis = int(rng.integers(0, 3))
    struct = np.zeros((3, 3, 3), dtype=bool)
    struct[1, 1, 1] = True
    side = [1, 1, 1]
    for d in (0, 2):
        side[axis] = d
        struct[tuple(side)] = True
    out = m.copy()
    for _ in range(max(1, iters)):
        out = ndimage.binary_erosion(out, structure=struct)
    return out


def _ghost_shift_or(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shifts = [int(rng.integers(-12, 13)) for _ in range(3)]
    return m | np.roll(m, shifts, axis=(0, 1, 2))


def _random_halfspace_cut(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    coords = np.argwhere(m)
    if len(coords) < 5:
        return m
    c = coords.mean(axis=0)
    axis = int(rng.integers(0, 3))
    thresh = int(np.clip(c[axis] + int(rng.integers(-6, 7)), 0, m.shape[axis] - 1))
    idx: list = [slice(None)] * 3
    idx[axis] = slice(thresh, None) if rng.random() < 0.5 else slice(0, thresh + 1)
    out = m.copy()
    out[tuple(idx)] = False
    return out


def _ball(shape: Tuple[int, int, int], center, radius: int) -> np.ndarray:
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2 <= radius**2


def _add_cavity(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    coords = np.argwhere(m)
    if len(coords) < 10:
        return m
    c = coords[int(rng.integers(0, len(coords)))]
    out = m.copy()
    out[_ball(m.shape, c, int(rng.integers(2, 8)))] = False
    return out


def _add_island(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    coords = np.argwhere(m)
    lo, hi = coords.min(0), coords.max(0) + 1
    for _ in range(25):
        c = [int(rng.integers(lo[d], hi[d])) for d in range(3)]
        ball = _ball(m.shape, c, int(rng.integers(1, 5)))
        if not m[ball].all():
            out = m.copy()
            out[ball] = True
            return out
    return m


def _drop_random_cc(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    lbl, n = ndimage.label(m)
    if n <= 1:
        return m
    out = m.copy()
    out[lbl == int(rng.integers(1, n + 1))] = False
    return out


def _keep_random_ccs(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    lbl, n = ndimage.label(m)
    if n <= 1:
        return m
    k = int(rng.integers(1, n))
    keep = rng.choice(np.arange(1, n + 1), size=k, replace=False)
    return np.isin(lbl, keep)
