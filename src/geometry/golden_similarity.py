"""Identity and translation/reflection-aware geometry separation for v1.2."""
from __future__ import annotations

import hashlib
from itertools import permutations, product

import numpy as np
from scipy import fft


def cube_group_operations(proper_only: bool = False):
    """Yield signed axis permutations, optionally restricting to 24 rotations."""
    for axes in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            inversions = sum(axes[i] > axes[j] for i in range(3)
                             for j in range(i + 1, 3))
            permutation_sign = -1 if inversions % 2 else 1
            if proper_only and permutation_sign * int(np.prod(signs)) != 1:
                continue
            yield axes, signs


def apply_cube_op(grid: np.ndarray, axes: tuple[int, int, int],
                  signs: tuple[int, int, int]) -> np.ndarray:
    out = np.transpose(grid, axes)
    flip_axes = tuple(i for i, sign in enumerate(signs) if sign < 0)
    return np.flip(out, axis=flip_axes) if flip_axes else out


def canonicalize(grid: np.ndarray) -> tuple[np.ndarray, str, str]:
    """Return origin-anchored 48-group representative and both SHA-256 hashes."""
    occ = np.asarray(grid)
    if (occ.ndim != 3 or len(set(occ.shape)) != 1 or not occ.size
            or not np.isin(occ, (0, 1)).all()):
        raise ValueError("grid must be a nonempty cubic binary array")
    occ = occ.astype(np.uint8, copy=False)
    prefix = f"v1|R={occ.shape[0]}|".encode("ascii")
    canonical_sha = "f" * 65
    canonical = occ
    for axes, signs in cube_group_operations():
        transformed = np.ascontiguousarray(apply_cube_op(occ, axes, signs))
        bits = np.packbits(transformed.ravel(order="C"), bitorder="little").tobytes()
        digest = hashlib.sha256(prefix + bits).hexdigest()
        if digest < canonical_sha:
            canonical_sha, canonical = digest, transformed
    voxel_sha = hashlib.sha256(prefix + np.packbits(
        occ.ravel(order="C"), bitorder="little").tobytes()).hexdigest()
    return canonical, voxel_sha, canonical_sha


def delta_nd(a: np.ndarray, b: np.ndarray) -> float:
    """Min-Hamming fraction over the 48 cube symmetries and cyclic shifts."""
    aa = np.asarray(a)
    bb = np.asarray(b)
    if (aa.shape != bb.shape or aa.ndim != 3 or not aa.size
            or len(set(aa.shape)) != 1):
        raise ValueError("grids must have the same nonempty cubic 3-D shape")
    if not np.isin(aa, (0, 1)).all() or not np.isin(bb, (0, 1)).all():
        raise ValueError("grids must be binary")
    aa_float = aa.astype(np.float64)
    fa = fft.rfftn(aa_float)
    n_a = int(aa.sum())
    n_b = int(bb.sum())
    # Repeated cube orientations are common for strut and TPMS grids. Keep
    # only distinct packed masks, and transform in bounded batches.
    seen = set()
    orientations = []
    for axes, signs in cube_group_operations():
        oriented = apply_cube_op(bb, axes, signs)
        packed = np.packbits(oriented.ravel(), bitorder="little").tobytes()
        if packed not in seen:
            seen.add(packed)
            orientations.append(oriented)
    best = 1.0
    conjugate = np.conj(fa)
    for start in range(0, len(orientations), 8):
        spectra = fft.rfftn(np.asarray(orientations[start:start + 8], dtype=np.float64),
                            axes=(-3, -2, -1))
        corr = fft.irfftn(spectra * conjugate[None, ...],
                          s=aa.shape, axes=(-3, -2, -1))
        overlaps = np.rint(np.max(corr, axis=(-3, -2, -1))).astype(int)
        distances = np.maximum(0.0, (n_a + n_b - 2 * overlaps) / aa.size)
        best = min(best, float(np.min(distances)))
        if best == 0.0:
            break
    return best
