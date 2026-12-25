"""Run the v1.2 geometry-only capacity/V4 probe (no FEA or GPU).

The probe is intentionally separate from legacy dataset generation. Example:
    python -m src.data.probe_golden_capacity --output outputs/phase0_capacity.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from math import ceil
from pathlib import Path

import numpy as np
import yaml
from scipy import fft

from src.geometry import golden_families as _golden_families
from src.geometry import golden_similarity as _golden_similarity
from src.geometry.golden_families import (
    EXCLUDED_FAMILIES,
    GOLDEN_FAMILIES,
    MASTER_SEED,
    RESOLUTION,
    sample_and_rasterize,
)
from src.geometry.golden_random_field import rasterize_random_field, sample_random_field
from src.geometry.golden_similarity import (
    apply_cube_op,
    canonicalize,
    cube_group_operations,
)
from src.validation import golden_geometry as _golden_geometry
from src.validation.golden_geometry import base_geometry_gates, v4_metrics, v4_pass

TAU_VALUES = (0.01, 0.02, 0.04)
ATTEMPTS_PER_SLOT = 10
CAPACITY_SCHEDULE = (5000, 10000, 20000, 40000)
EPS_INITIAL = (0.0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04)
EPS_MULTIPLIERS = (0.5, 0.75, 1.0, 1.5, 2.0)
_POPCOUNT = np.asarray([int(value).bit_count() for value in range(256)], dtype=np.uint8)


@dataclass
class Anchor:
    family_id: str
    density_bin: int
    rho: float
    canonical_hash: str
    packed: bytes
    raw_hash: str = ""
    # Stable slot index that produced this candidate. Checkpoints store this
    # (plus the hash) and regenerate the grid on resume, which keeps the state
    # file small instead of embedding a 32 KiB bit-packed grid per anchor.
    slot_index: int | None = None
    attempt_index: int = 0
    # Bitmask over the 228 separation indices (4 kinds x 3 tau x 19 eps) that
    # accepted this anchor. Used for checkpointing and resume.
    acceptance_mask: int = 0
    patch_histogram: np.ndarray | None = None
    voxel_count: int | None = None
    spectral_landmarks: np.ndarray | None = None
    acceptance_families: dict[str, str] = field(default_factory=dict)
    spectral_energy: float | None = None


@dataclass
class PreparedCandidate:
    grid: np.ndarray
    packed: bytes
    raw_packed: bytes
    raw_hash: str
    bits: np.ndarray
    voxel_count: int
    orbit_packs: np.ndarray
    orbit_packs_24: np.ndarray
    # A symmetry-invariant subset of Fourier magnitudes provides a cheap,
    # orientation-specific lower bound before exact cross-correlation.
    orbit_magnitudes: np.ndarray | None = None
    patch_histogram: np.ndarray | None = None
    # Oriented complex half-spectra, filled lazily only for the orientations
    # that survive the energy prefilter and need an inverse FFT.
    orbit_spectra: dict[int, np.ndarray] | None = None
    orbit_energy: np.ndarray | None = None


_GROUP_OPS = tuple(cube_group_operations())


def _patch_orbit_ids() -> np.ndarray:
    """Map each binary 2x2x2 neighbourhood to its 48-group orbit id."""
    ids = np.empty(256, dtype=np.uint8)
    for code in range(256):
        patch = np.zeros((2, 2, 2), dtype=np.uint8)
        for bit, coordinate in enumerate(np.ndindex(2, 2, 2)):
            patch[coordinate] = (code >> bit) & 1
        orbit_codes = []
        for axes, signs in _GROUP_OPS:
            transformed = apply_cube_op(patch, axes, signs)
            transformed_code = sum(
                int(transformed[coordinate]) << bit
                for bit, coordinate in enumerate(np.ndindex(2, 2, 2)))
            orbit_codes.append(transformed_code)
        ids[code] = min(orbit_codes)
    return ids


_PATCH_ORBIT_IDS = _patch_orbit_ids()


def _patch_histogram(grid: np.ndarray) -> np.ndarray:
    """Translation/cube-invariant 2x2x2 patch histogram (integer counts)."""
    occ = np.asarray(grid, dtype=np.uint8)
    codes = np.zeros(occ.shape, dtype=np.uint8)
    for bit, offset in enumerate(np.ndindex(2, 2, 2)):
        patch_corner = np.roll(occ, tuple(-v for v in offset), axis=(0, 1, 2))
        codes |= patch_corner << bit
    return np.bincount(_PATCH_ORBIT_IDS[codes].ravel(),
                       minlength=256).astype(np.int64)


@lru_cache(maxsize=4)
def _spectral_subset_indices(resolution: int) -> np.ndarray:
    """Select a cube-symmetry invariant low-frequency subset (~12% at 64³)."""
    folded_axis = np.minimum(np.arange(resolution),
                             resolution - np.arange(resolution))
    x, y, z = np.meshgrid(folded_axis, folded_axis, folded_axis,
                          indexing="ij")
    cutoff = int(0.4375 * resolution)
    return np.flatnonzero((x + y + z <= cutoff).ravel())


@lru_cache(maxsize=4)
def _orbit_frequency_indices(resolution: int) -> np.ndarray:
    """Precompute the exact gather indices for the spectral orientations."""
    selected = _spectral_subset_indices(resolution)
    coordinates = np.array(np.unravel_index(selected, (resolution,) * 3))
    maps = []
    for axes, signs in _GROUP_OPS:
        source = np.empty_like(coordinates)
        for axis, (original_axis, sign) in enumerate(zip(axes, signs, strict=True)):
            source[original_axis] = sign * coordinates[axis] % resolution
        maps.append(np.ravel_multi_index(source, (resolution,) * 3))
    return np.asarray(maps, dtype=np.int32)


def _derive_orbit_magnitudes(grid: np.ndarray, resolution: int) -> np.ndarray:
    """Gather only selected frequencies; avoid 48 full-array rearrangements."""
    base = np.abs(fft.fftn(np.asarray(grid, dtype=np.float64))).astype(np.float32)
    return base.ravel()[_orbit_frequency_indices(resolution)]


def _spectral_landmarks(grid: np.ndarray, resolution: int) -> np.ndarray:
    """Get magnitudes on the invariant subset for one anchor grid."""
    spectrum_magnitude = np.abs(
        fft.fftn(np.asarray(grid, dtype=np.float64))).astype(np.float32)
    return spectrum_magnitude.ravel()[_spectral_subset_indices(resolution)]


@lru_cache(maxsize=32)
def _spectrum(packed: bytes, resolution: int,
              axes: tuple[int, int, int],
              signs: tuple[int, int, int]) -> np.ndarray:
    shape = (resolution,) * 3
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8),
                         bitorder="little", count=int(np.prod(shape)))
    oriented = apply_cube_op(bits.reshape(shape), axes, signs)
    return fft.rfftn(np.asarray(oriented, dtype=np.float64))


class SeparationIndex:
    """Online exact delta_nd separation index with a density-window prefilter."""

    def __init__(self, resolution: int, tau: float,
                 pair_distance_cache: dict[tuple[str, str], float] | None = None,
                 pair_separated_bounds: dict[tuple[str, str], float] | None = None,
                 hamming_cache: dict[tuple[str, tuple[str, str]], float] | None = None
                 ) -> None:
        self.resolution = resolution
        self.tau = tau
        self.pair_distance_cache = pair_distance_cache if pair_distance_cache is not None else {}
        self.pair_separated_bounds = (pair_separated_bounds
                                      if pair_separated_bounds is not None else {})
        # Aligned canonical-grid Hamming is independent of tau and eps, so it
        # is memoized once per (candidate, anchor) instead of being recomputed
        # for every one of the 57 exact indices.
        self.hamming_cache = hamming_cache if hamming_cache is not None else {}
        self.by_density_bin: dict[int, list[Anchor]] = defaultdict(list)
        self.accepted_by_family: dict[str, int] = defaultdict(int)
        self.accepted_by_family_density: dict[tuple[str, int], int] = defaultdict(int)
        self.exact_duplicate_rejections = 0
        self.near_duplicate_rejections = 0
        self.pair_comparisons = 0
        self.exact_pair_distance_evaluations = 0
        self.pair_distance_cache_hits = 0
        self.minimum_raw_hamming_fraction: float | None = None
        self.minimum_full_delta_fraction: float | None = None

    @staticmethod
    def _bin(rho: float) -> int:
        return int(np.floor(100.0 * rho))

    def _candidate_anchors(self, rho: float):
        low = self._bin(max(0.0, rho - self.tau))
        high = self._bin(min(1.0, rho + self.tau))
        for key in range(low, high + 1):
            yield from self.by_density_bin.get(key, ())

    @staticmethod
    def prepare(canonical: np.ndarray, raw_grid: np.ndarray | None = None,
                *, exact_only: bool = False) -> PreparedCandidate:
        shape = canonical.shape
        packed = np.packbits(canonical.ravel(order="C"), bitorder="little").tobytes()
        raw = np.asarray(canonical if raw_grid is None else raw_grid, dtype=np.uint8)
        raw_packed = np.packbits(raw.ravel(order="C"), bitorder="little").tobytes()
        group_ops = tuple(cube_group_operations())
        orbit_packs = np.empty((0, 0), dtype=np.uint8) if exact_only else np.stack([
            np.packbits(np.ascontiguousarray(apply_cube_op(
                canonical, axes, signs)).ravel(), bitorder="little")
            for axes, signs in group_ops
        ])
        orbit_packs_24 = np.empty((0, 0), dtype=np.uint8) if exact_only else np.stack([
            np.packbits(np.ascontiguousarray(apply_cube_op(
                raw, axes, signs)).ravel(), bitorder="little")
            for axes, signs in cube_group_operations(proper_only=True)
        ])
        bits = np.frombuffer(packed, dtype=np.uint8)
        return PreparedCandidate(
            grid=np.asarray(canonical, dtype=np.uint8),
            packed=packed,
            raw_packed=raw_packed,
            raw_hash=hashlib.sha256(raw_packed).hexdigest(),
            bits=bits,
            voxel_count=int(np.unpackbits(bits, bitorder="little",
                                          count=int(np.prod(shape))).sum()),
            orbit_packs=orbit_packs,
            orbit_packs_24=orbit_packs_24,
        )

    def separated(self, candidate: PreparedCandidate, density_bin: int,
                  rho: float, canonical_hash: str) -> tuple[bool, Anchor | None]:
        shape = (self.resolution,) * 3
        n_a = candidate.voxel_count
        for anchor in self._candidate_anchors(rho):
            if abs(anchor.rho - rho) > self.tau:
                continue
            self.pair_comparisons += 1
            if anchor.canonical_hash == canonical_hash:
                self.exact_duplicate_rejections += 1
                return False, None
            pair_key = tuple(sorted((canonical_hash, anchor.canonical_hash)))
            if pair_key in self.pair_distance_cache:
                self.pair_distance_cache_hits += 1
                distance = self.pair_distance_cache[pair_key]
                if (self.minimum_full_delta_fraction is None
                        or distance < self.minimum_full_delta_fraction):
                    self.minimum_full_delta_fraction = distance
                if distance <= self.tau + 1e-12:
                    self.near_duplicate_rejections += 1
                    return False, None
                continue
            if self.pair_separated_bounds.get(pair_key, -1.0) >= self.tau:
                continue
            # A differing voxel can alter at most the eight 2x2x2 patches
            # that contain it. Each changed patch moves one histogram count,
            # changing the histogram L1 norm by at most two. The orbit-binned
            # histogram is invariant to translations and cube symmetries, so
            # ||h(a)-h(b)||_1 <= 16 * Hamming(a,b). This gives a cheap,
            # exact lower bound before computing any 3-D FFT correlations.
            if candidate.patch_histogram is None:
                candidate.patch_histogram = _patch_histogram(candidate.grid)
            if anchor.patch_histogram is None:
                bits = np.unpackbits(
                    np.frombuffer(anchor.packed, dtype=np.uint8),
                    bitorder="little", count=self.resolution ** 3)
                anchor.patch_histogram = _patch_histogram(
                    bits.reshape(shape))
            histogram_l1 = int(np.abs(
                candidate.patch_histogram - anchor.patch_histogram).sum())
            if histogram_l1 > 16.0 * self.tau * float(np.prod(shape)):
                self.pair_separated_bounds[pair_key] = max(
                    self.tau, self.pair_separated_bounds.get(pair_key, -1.0))
                continue
            # The aligned canonical grids are one legal orientation with zero
            # shift, so their Hamming fraction is an upper bound on delta_nd.
            # If it is already within tau, reject. One packed comparison is
            # enough; checking all 48 here costs much more and the exact metric
            # handles any better relative orientation when this bound fails.
            b_bits = np.frombuffer(anchor.packed, dtype=np.uint8)
            hammer_key = ("exact", pair_key)
            raw_fraction = self.hamming_cache.get(hammer_key)
            if raw_fraction is None:
                xor = np.bitwise_xor(candidate.bits, b_bits)
                if hasattr(np, "bitwise_count") and xor.size % 8 == 0:
                    differences = int(np.bitwise_count(xor.view(np.uint64)).sum())
                else:
                    differences = int(_POPCOUNT[xor].sum())
                raw_fraction = differences / float(np.prod(shape))
                self.hamming_cache[hammer_key] = raw_fraction
            if (self.minimum_raw_hamming_fraction is None
                    or raw_fraction < self.minimum_raw_hamming_fraction):
                self.minimum_raw_hamming_fraction = raw_fraction
            if raw_fraction <= self.tau:
                self.near_duplicate_rejections += 1
                return False, None
            if anchor.voxel_count is None:
                anchor.voxel_count = int(np.unpackbits(
                    b_bits, bitorder="little",
                    count=int(np.prod(shape))).sum())
            if candidate.orbit_magnitudes is None:
                candidate.orbit_magnitudes = _derive_orbit_magnitudes(
                    candidate.grid, self.resolution).astype(np.float64)
            if anchor.spectral_landmarks is None:
                anchor_bits = np.unpackbits(
                    b_bits, bitorder="little",
                    count=int(np.prod(shape))).reshape(shape)
                anchor.spectral_landmarks = _spectral_landmarks(
                    anchor_bits, self.resolution)
            n_voxels = float(np.prod(shape))
            # The selected frequencies form a cube-symmetry invariant set.
            # Their magnitude-difference energy is a lower bound on the full
            # Parseval energy for each orientation, so orientations exceeding
            # tau*V² can be skipped while ambiguous ones use exact FFT distance.
            if candidate.orbit_energy is None:
                candidate.orbit_energy = np.sum(
                    candidate.orbit_magnitudes ** 2, axis=1)
            if anchor.spectral_energy is None:
                anchor.spectral_energy = float(np.sum(
                    anchor.spectral_landmarks.astype(np.float64) ** 2))
            candidate_energy = candidate.orbit_energy
            anchor_energy = anchor.spectral_energy
            inner = candidate.orbit_magnitudes @ anchor.spectral_landmarks
            energies = candidate_energy + anchor_energy - 2.0 * inner
            # The magnitudes are cached in float32, but reductions use float64.
            # Keep a conservative roundoff margin proportional to the energy,
            # including when the true difference is near zero.
            margin = 8 * np.finfo(np.float32).eps * (candidate_energy + anchor_energy)
            needed = np.flatnonzero(
                energies <= self.tau * n_voxels * n_voxels + margin)
            if needed.size == 0:
                self.pair_separated_bounds[pair_key] = max(
                    self.tau, self.pair_separated_bounds.get(pair_key, -1.0))
                continue
            n_b = anchor.voxel_count
            distance = 1.0
            self.exact_pair_distance_evaluations += 1
            if candidate.orbit_spectra is None:
                candidate.orbit_spectra = {}
            conj_anchor = np.conj(_spectrum(
                anchor.packed, self.resolution, (0, 1, 2), (1, 1, 1)))[None, ...]
            for start in range(0, needed.size, 8):
                batch = needed[start:start + 8]
                spectra = []
                for index in batch:
                    spectrum = candidate.orbit_spectra.get(int(index))
                    if spectrum is None:
                        axes, signs = _GROUP_OPS[int(index)]
                        spectrum = fft.rfftn(np.asarray(apply_cube_op(
                            candidate.grid, axes, signs), dtype=np.float64))
                        candidate.orbit_spectra[int(index)] = spectrum
                    spectra.append(spectrum)
                correlations = fft.irfftn(
                    np.stack(spectra) * conj_anchor, s=shape, axes=(-3, -2, -1))
                overlaps = np.rint(np.max(correlations, axis=(-3, -2, -1))).astype(int)
                distances = np.maximum(0.0, (n_a + n_b - 2 * overlaps) / n_voxels)
                distance = min(distance, float(np.min(distances)))
                if distance <= self.tau + 1e-12:
                    break
            if distance <= self.tau + 1e-12:
                self.near_duplicate_rejections += 1
                return False, None
            if needed.size == len(_GROUP_OPS):
                self.pair_distance_cache[pair_key] = distance
                if (self.minimum_full_delta_fraction is None
                        or distance < self.minimum_full_delta_fraction):
                    self.minimum_full_delta_fraction = distance
            else:
                self.pair_separated_bounds[pair_key] = max(
                    self.tau, self.pair_separated_bounds.get(pair_key, -1.0))
        return True, Anchor(
            family_id="",
            density_bin=density_bin,
            rho=rho,
            canonical_hash=canonical_hash,
            packed=candidate.packed,
        )

    def add(self, anchor: Anchor, family_id: str) -> None:
        # Keep the generating family on the anchor: checkpoint restore uses it
        # to regenerate the exact grid. The accepting family is recorded
        # separately in accepted_by_family and acceptance_families.
        if anchor.patch_histogram is None:
            bits = np.unpackbits(
                np.frombuffer(anchor.packed, dtype=np.uint8),
                bitorder="little", count=self.resolution ** 3)
            anchor.patch_histogram = _patch_histogram(
                bits.reshape((self.resolution,) * 3))
        self.by_density_bin[self._bin(anchor.rho)].append(anchor)
        self.accepted_by_family[family_id] += 1
        self.accepted_by_family_density[family_id, anchor.density_bin] += 1


class HammingSeparationIndex:
    """Greedy no-translation twin audit for 24 or 48 cube orientations."""

    def __init__(self, resolution: int, tau: float, proper_only: bool,
                 hamming_cache: dict[tuple[str, tuple[str, str]], float] | None = None
                 ) -> None:
        self.resolution = resolution
        self.tau = tau
        self.proper_only = proper_only
        self.kind = "twin24" if proper_only else "twin48"
        # The zero-shift Hamming minimum is independent of tau and eps, so it is
        # memoized once per (candidate, anchor) instead of being recomputed for
        # every twin index sharing this metric.
        self.hamming_cache = hamming_cache if hamming_cache is not None else {}
        self.by_density_bin: dict[int, list[Anchor]] = defaultdict(list)
        self.accepted_by_family: dict[str, int] = defaultdict(int)
        self.rejections = 0

    @staticmethod
    def _bin(rho: float) -> int:
        return int(np.floor(100.0 * rho))

    def separated(self, candidate: PreparedCandidate, density_bin: int,
                  rho: float, canonical_hash: str) -> tuple[bool, Anchor | None]:
        low = self._bin(max(0.0, rho - self.tau))
        high = self._bin(min(1.0, rho + self.tau))
        orbit = candidate.orbit_packs_24 if self.proper_only else candidate.orbit_packs
        n_voxels = self.resolution ** 3
        for key in range(low, high + 1):
            for anchor in self.by_density_bin.get(key, ()):
                if abs(anchor.rho - rho) > self.tau:
                    continue
                pair_key = (self.kind, tuple(
                    sorted((candidate.raw_hash, anchor.raw_hash))))
                minimum = self.hamming_cache.get(pair_key)
                if minimum is None:
                    anchor_bits = np.frombuffer(anchor.packed, dtype=np.uint8)
                    xor = np.bitwise_xor(orbit, anchor_bits[None, :])
                    minimum = float(np.min(
                        _POPCOUNT[xor].sum(axis=1, dtype=np.uint64)
                    )) / n_voxels
                    self.hamming_cache[pair_key] = minimum
                if minimum <= self.tau + 1e-12:
                    self.rejections += 1
                    return False, None
        return True, Anchor(
            family_id="",
            density_bin=density_bin,
            rho=rho,
            canonical_hash=canonical_hash,
            packed=candidate.raw_packed,
            raw_hash=candidate.raw_hash,
        )

    def add(self, anchor: Anchor, family_id: str) -> None:
        # Keep the generating family on the anchor: checkpoint restore uses it
        # to regenerate the exact grid. The accepting family is recorded
        # separately in accepted_by_family and acceptance_families.
        if not anchor.raw_hash:
            anchor.raw_hash = hashlib.sha256(anchor.packed).hexdigest()
        self.by_density_bin[self._bin(anchor.rho)].append(anchor)
        self.accepted_by_family[family_id] += 1


def _eps_values() -> tuple[float, ...]:
    values = set(EPS_INITIAL)
    for base in EPS_INITIAL:
        for multiplier in EPS_MULTIPLIERS:
            values.add(float(np.clip(base * multiplier, 0.0, 0.04)))
    return tuple(sorted(values))


def _fixtures(resolution: int) -> dict[str, object]:
    # Both masks span Z³ before opening. A two-voxel feature is below the
    # intended three-voxel scale and must lose connectivity under B19.
    mid = resolution // 2
    thin = slice(mid - 1, mid + 1)
    half_width = max(2, resolution // 8)
    thick = slice(mid - half_width, mid + half_width)
    thin_wall = np.zeros((resolution,) * 3, dtype=np.uint8)
    thin_wall[:, :, thin] = 1
    thin_wall[thick, thick, :] = 1
    neck = np.zeros_like(thin_wall)
    neck[:, thin, thin] = 1
    neck[thick, :, thick] = 1
    neck[thick, thick, :] = 1
    report = {}
    for name, mask in (("thin_wall", thin_wall), ("thin_neck", neck)):
        metrics = v4_metrics(mask)
        base = base_geometry_gates(mask, float(mask.mean()))
        report[name] = {
            "metrics": metrics,
            "pre_opening_v1": base["v1"],
            "pre_opening_v2": base["v2"],
            "pre_opening_v3": base["v3"],
            "pre_opening_v6": base["v6"],
            "pass_at_0.04": v4_pass(metrics, 0.04),
            "expected_pass": False,
        }
    report["all_expected"] = all(
        all(item[f"pre_opening_v{i}"] for i in (1, 2, 3, 6))
        and item["pass_at_0.04"] is item["expected_pass"]
        for item in report.values()
    )
    return report


def _thin_feature_false_negative_report(
    fixture_report: dict[str, object], eps_open: float
) -> dict[str, object]:
    """Report how often known thin-feature failures pass the selected V4 rule."""
    fixtures = [
        (name, item)
        for name, item in fixture_report.items()
        if isinstance(item, dict) and item.get("expected_pass") is False
    ]
    outcomes = {
        name: bool(v4_pass(item["metrics"], eps_open))
        for name, item in fixtures
    }
    false_negatives = sum(outcomes.values())
    return {
        "eps_open": float(eps_open),
        "known_thin_feature_fixture_count": len(fixtures),
        "false_negative_count": false_negatives,
        "false_negative_rate": (false_negatives / len(fixtures)
                                 if fixtures else None),
        "passes_by_fixture": outcomes,
        "interpretation": (
            "fixture rate only; the two hand-built must-fail cases are not a "
            "statistical estimate of all thin-feature false negatives."
        ),
    }


def _parse_counts(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("counts must be comma-separated integers") from exc
    if len(values) < 2 or any(x <= 0 for x in values) or any(
        right != 2 * left for left, right in pairwise(values)
    ):
        raise argparse.ArgumentTypeError("counts must be positive doublings, e.g. 5000,10000")
    return values


def _index_id(kind: int, tau_index: int, eps_index: int, n_eps: int) -> int:
    """Stable id for one of the 3 kinds x 3 tau x n_eps separation indices."""
    return (kind * len(TAU_VALUES) + tau_index) * n_eps + eps_index


def _index_objects(eps_values: tuple[float, ...],
                   tau_indices: dict[float, list[SeparationIndex]],
                   twin_indices: dict[str, dict[float, list[HammingSeparationIndex]]]
                   ) -> dict[int, SeparationIndex | HammingSeparationIndex]:
    n_eps = len(eps_values)
    objects: dict[int, SeparationIndex | HammingSeparationIndex] = {}
    for tau_index, tau in enumerate(TAU_VALUES):
        for eps_index in range(n_eps):
            objects[_index_id(0, tau_index, eps_index, n_eps)] = tau_indices[tau][eps_index]
            objects[_index_id(1, tau_index, eps_index, n_eps)] = (
                twin_indices["24_rotation_hamming"][tau][eps_index])
            objects[_index_id(2, tau_index, eps_index, n_eps)] = (
                twin_indices["48_group_hamming"][tau][eps_index])
    return objects


def _candidate_anchor_memberships(
    anchors: dict[str, Anchor], active_mask: int, rho: float, tau: float,
    pass_anchors: dict[str, Anchor],
) -> list[tuple[Anchor, int]]:
    """Collect relevant accepted anchors once, merging their index masks."""
    result = []
    for key, anchor in anchors.items():
        if abs(anchor.rho - rho) <= tau:
            earlier = pass_anchors.get(key)
            mask = anchor.acceptance_mask
            if earlier is not None:
                mask |= earlier.acceptance_mask
            if mask & active_mask:
                result.append((anchor, mask & active_mask))
    for key, anchor in pass_anchors.items():
        membership = anchor.acceptance_mask & active_mask
        if membership and key not in anchors and abs(anchor.rho - rho) <= tau:
            result.append((anchor, membership))
    return result


def _batched_hamming_minima(
    candidate: PreparedCandidate,
    anchors: list[Anchor],
    proper_only: bool,
    hamming_cache: dict[tuple[str, tuple[str, str]], float],
    resolution: int,
) -> list[float]:
    """Compute cached 24/48-group zero-shift distances in vectorized chunks."""
    kind = "twin24" if proper_only else "twin48"
    orbit = candidate.orbit_packs_24 if proper_only else candidate.orbit_packs
    count_bits = getattr(np, "bitwise_count", None)
    use_words = count_bits is not None and orbit.shape[-1] % 8 == 0
    if use_words:
        orbit = orbit.view(np.uint64)
    n_voxels = resolution ** 3
    keys = [
        (kind, tuple(sorted((candidate.raw_hash, anchor.raw_hash))))
        for anchor in anchors
    ]
    distances: list[float | None] = [hamming_cache.get(key) for key in keys]
    missing = [i for i, distance in enumerate(distances) if distance is None]
    for start in range(0, len(missing), 8):
        batch_indices = missing[start:start + 8]
        anchor_bits = np.stack([
            np.frombuffer(anchors[i].packed, dtype=orbit.dtype)
            for i in batch_indices
        ])
        xor = np.bitwise_xor(anchor_bits[:, None, :], orbit[None, :, :])
        bit_counts = count_bits(xor) if use_words else _POPCOUNT[xor]
        counts = bit_counts.sum(axis=2, dtype=np.uint64)
        minima = counts.min(axis=1) / float(n_voxels)
        for anchor_index, distance in zip(batch_indices, minima, strict=True):
            value = float(distance)
            distances[anchor_index] = value
            hamming_cache[keys[anchor_index]] = value
    return [float(distance) for distance in distances]


def _state_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".ckpt.json.gz")


def _peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def _implementation_digest() -> tuple[str, list[str]]:
    """Hash the geometry and probe sources that define this capacity result."""
    paths = (
        Path(__file__).resolve(),
        Path(_golden_families.__file__).resolve(),
        Path(_golden_families.__file__).with_name("voxelize.py").resolve(),
        Path(_golden_families.__file__).with_name("golden_random_field.py").resolve(),
        Path(_golden_similarity.__file__).resolve(),
        Path(_golden_geometry.__file__).resolve(),
        Path(__file__).with_name("golden_capacity_replay.py").resolve(),
    )
    digest = hashlib.sha256()
    root = Path.cwd().resolve()
    relative_paths = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        relative_paths.append(relative)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest(), relative_paths


def _save_state(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    temporary.replace(path)


def _load_state(path: Path) -> dict[str, object]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _anchor_records(exact_anchors: dict[str, Anchor],
                    twin_anchors: dict[str, Anchor]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for canonical_hash, exact in exact_anchors.items():
        records.append({
            "kind": "exact",
            "hash": canonical_hash,
            "raw_hash": exact.raw_hash,
            "rho": float(exact.rho),
            "density_bin": int(exact.density_bin),
            "family": str(exact.family_id),
            "slot_index": (int(exact.slot_index)
                           if exact.slot_index is not None else -1),
            "attempt_index": exact.attempt_index,
            "acceptance_mask": int(exact.acceptance_mask),
            "acceptance_families": exact.acceptance_families,
        })
    for raw_hash, twin in twin_anchors.items():
        records.append({
            "kind": "twin",
            "hash": twin.canonical_hash,
            "raw_hash": raw_hash,
            "rho": float(twin.rho),
            "density_bin": int(twin.density_bin),
            "family": str(twin.family_id),
            "slot_index": (int(twin.slot_index)
                           if twin.slot_index is not None else -1),
            "attempt_index": twin.attempt_index,
            "acceptance_mask": int(twin.acceptance_mask),
            "acceptance_families": twin.acceptance_families,
        })
    return records


def _state_payload(completed_rounds: int, round_elapsed: float,
                   counts: tuple[int, ...], next_start: dict[str, int],
                   counters: dict[str, dict[str, object]],
                   snapshots: list[dict[str, object]],
                   family_orders: list[dict[str, object]],
                   exact_anchors: dict[str, Anchor],
                   twin_anchors: dict[str, Anchor],
                   probe_fingerprint: str,
                   replay_candidates: list[dict[str, object]],
                   separation_work: dict[float, dict[str, float | int | None]],
                   index_objects: dict[int, SeparationIndex | HammingSeparationIndex],
                   pass_anchors: tuple[dict[str, Anchor], dict[str, Anchor]],
                   ledger_size: int,
                   stopped_early: bool = False) -> dict[str, object]:
    return {
        "schema": 15,
        "probe_fingerprint": probe_fingerprint,
        "completed_rounds": completed_rounds,
        "stopped_early": stopped_early,
        "round_elapsed": round_elapsed,
        "counts": list(counts),
        "next_start": {family: int(next_start[family]) for family in next_start},
        "counters": counters,
        "snapshots": snapshots,
        "family_order_by_pass": family_orders,
        "anchors": _anchor_records(exact_anchors, twin_anchors),
        "pass_anchors": _anchor_records(*pass_anchors),
        "attempt_ledger_size": ledger_size,
        "ascending_replay_candidates": replay_candidates,
        "separation_work": separation_work,
        "index_rejections": {
            index_id: (
                {"exact_duplicate_rejections": index.exact_duplicate_rejections,
                 "near_duplicate_rejections": index.near_duplicate_rejections}
                if isinstance(index, SeparationIndex)
                else {"rejections": index.rejections}
            )
            for index_id, index in index_objects.items()
        },
    }


def _restore_anchors(
    records: list[dict[str, object]],
    objects: dict[int, SeparationIndex | HammingSeparationIndex],
    resolution: int,
    master_seed: int,
    n_eps: int,
    generate: Callable | None = None,
) -> tuple[dict[str, Anchor], dict[str, Anchor]]:
    # Regenerating is cheap relative to a capacity run and keeps checkpoints
    # small. The stored hash is verified so a code or seed change cannot
    # silently resume against different anchors.
    exact_anchors: dict[str, Anchor] = {}
    twin_anchors: dict[str, Anchor] = {}
    packed_cache: dict[tuple[str, int, int], tuple[bytes, bytes]] = {}
    for record in records:
        family = str(record["family"])
        rho = float(record["rho"])
        density_bin = int(record["density_bin"])
        canonical_hash = str(record["hash"])
        slot_index = int(record["slot_index"])
        if slot_index < 0:
            raise ValueError(f"anchor {canonical_hash} has no slot_index; "
                             "checkpoint predates schema 2")
        attempt_index = int(record["attempt_index"])
        key = (family, slot_index, attempt_index)
        if key not in packed_cache:
            _, grid, _ = (generate or sample_and_rasterize)(
                family, slot_index, attempt_index, resolution, master_seed)
            canonical, _, regenerated_hash = canonicalize(grid)
            if regenerated_hash != canonical_hash:
                raise RuntimeError(
                    f"checkpoint is stale: {family} slot {slot_index} hashes "
                    f"{regenerated_hash}, checkpoint has {canonical_hash}")
            canonical_packed = np.packbits(
                canonical.ravel(order="C"), bitorder="little").tobytes()
            raw_packed = np.packbits(
                np.asarray(grid, dtype=np.uint8).ravel(order="C"),
                bitorder="little").tobytes()
            if len(packed_cache) >= 64:
                del packed_cache[next(iter(packed_cache))]
            packed_cache[key] = (canonical_packed, raw_packed)
        canonical_packed, raw_packed = packed_cache[key]
        acceptance_mask = int(record["acceptance_mask"])
        acceptance_families = record.get("acceptance_families", {})
        if record["kind"] == "exact":
            exact = Anchor(
                family_id=family, density_bin=density_bin, rho=rho,
                canonical_hash=canonical_hash, packed=canonical_packed,
                slot_index=slot_index, attempt_index=attempt_index,
                acceptance_mask=acceptance_mask,
                acceptance_families=acceptance_families)
            exact_anchors[canonical_hash] = exact
            for index_id, index in objects.items():
                if index_id // (3 * n_eps) == 0 and acceptance_mask >> index_id & 1:
                    index.add(exact, str(record.get(
                        "acceptance_families", {}).get(str(index_id), family)))
        elif record["kind"] == "twin":
            regenerated_raw_hash = hashlib.sha256(raw_packed).hexdigest()
            if regenerated_raw_hash != str(record["raw_hash"]):
                raise RuntimeError(
                    f"checkpoint raw-grid mismatch for {family} slot {slot_index}")
            twin = Anchor(
                family_id=family, density_bin=density_bin, rho=rho,
                canonical_hash=canonical_hash, packed=raw_packed,
                raw_hash=hashlib.sha256(raw_packed).hexdigest(),
                slot_index=slot_index, attempt_index=attempt_index,
                acceptance_mask=acceptance_mask,
                acceptance_families=acceptance_families)
            twin_anchors[regenerated_raw_hash] = twin
            for index_id, index in objects.items():
                if (index_id // (3 * n_eps) in (1, 2)
                        and acceptance_mask >> index_id & 1):
                    index.add(twin, str(record.get(
                        "acceptance_families", {}).get(str(index_id), family)))
    return exact_anchors, twin_anchors


def run_probe(counts: tuple[int, ...], output: Path, resolution: int = RESOLUTION,
              master_seed: int = MASTER_SEED, checkpoint: Path | None = None,
              resume: bool = False, progress_every: int = 500,
              checkpoint_every: int = 1000, *, report_only: bool = False,
              screening: dict | None = None) -> dict[str, object]:
    if report_only and not resume:
        raise ValueError("report-only requires --resume")
    if resolution != RESOLUTION:
        raise ValueError("v1.2 production capacity probe is fixed at 64^3")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {output}")
    state_path = checkpoint if checkpoint is not None else _state_path(output)
    ledger_path = state_path.with_name(state_path.name + ".attempts.jsonl")
    families = GOLDEN_FAMILIES if screening is None else (*GOLDEN_FAMILIES, "sym_random_field")
    if screening is not None and not 0 <= screening["five_family_capacity"] < 2000:
        raise ValueError("random-field screening requires a converged five-family shortfall")

    def generate(family, slot, attempt, resolution, seed):
        if family != "sym_random_field":
            return sample_and_rasterize(family, slot, attempt, resolution, seed)
        settings = screening["random_field"]
        recipe = sample_random_field(slot, attempt, master_seed=seed,
            five_family_converged_capacity=screening["five_family_capacity"], release_floor=2000,
            max_frequency=settings["max_frequency"], mode_count=settings["mode_count"],
            translations=tuple(map(tuple, settings["translations"])))
        grid, metadata = rasterize_random_field(recipe, resolution)
        return recipe, grid, metadata

    eps_values = _eps_values()
    implementation_sha256, implementation_files = _implementation_digest()
    fingerprint_payload = {
        "algorithm": "phase0-capacity-v15-retry-passes",
        "resolution": resolution,
        "master_seed": master_seed,
        "implementation_sha256": implementation_sha256,
        "families": list(families),
        "random_field_screening": screening,
        "excluded_families": list(EXCLUDED_FAMILIES),
        "tau_values": list(TAU_VALUES),
        "eps_values": list(eps_values),
    }
    probe_fingerprint = hashlib.sha256(json.dumps(
        fingerprint_payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    candidate_fingerprint = probe_fingerprint
    n_eps = len(eps_values)
    pair_distance_cache: dict[tuple[str, str], float] = {}
    pair_separated_bounds: dict[tuple[str, str], float] = {}
    # One shared per-candidate Hamming memo. The zero-shift Hamming distance is
    # independent of tau and eps, so this collapses what the unshared code
    # recomputed 57x (exact prefilter) and 114x (twin audits) into 3 lookups.
    hamming_cache: dict[tuple[str, tuple[str, str]], float] = {}
    tau_indices = {tau: [SeparationIndex(
                         resolution, tau, pair_distance_cache, pair_separated_bounds,
                         hamming_cache)
                         for _ in eps_values]
                   for tau in TAU_VALUES}
    twin_indices = {
        method: {
            tau: [HammingSeparationIndex(
                resolution, tau, proper_only=(method == "24_rotation_hamming"),
                hamming_cache=hamming_cache)
                  for _ in eps_values]
            for tau in TAU_VALUES
        }
        for method in ("24_rotation_hamming", "48_group_hamming")
    }
    index_objects = _index_objects(eps_values, tau_indices, twin_indices)
    exact_anchors: dict[str, Anchor] = {}
    twin_anchors: dict[str, Anchor] = {}
    separation_work: dict[float, dict[str, float | int | None]] = {
        tau: {"unique_anchor_comparisons": 0,
              "exact_pair_distance_evaluations": 0,
              "pair_distance_cache_hits": 0,
              "minimum_raw_hamming_fraction": None,
              "minimum_full_delta_fraction": None}
        for tau in TAU_VALUES
    }
    replay_candidates: list[dict[str, object]] = []
    counters: dict[str, dict[str, object]] = {
        family: {
            "candidates": 0,
            "v1_pass": 0,
            "v2_pass": 0,
            "v3_pass": 0,
            "v6_pass": 0,
            "pre_v4_count": 0,
            "pre_v4_v6_count": 0,
            "v4_pass_by_eps": {str(eps): 0 for eps in eps_values},
            "v4_pre_v6_pass_by_eps": {str(eps): 0 for eps in eps_values},
            "by_density_bin": {
                str(bin_id): {"candidates": 0, "v1_pass": 0, "v2_pass": 0,
                              "v3_pass": 0, "v6_pass": 0, "v1_v2_v3_pass": 0,
                              "v1_v2_v3_v6_pass": 0,
                              "v4_pass_by_eps": {str(eps): 0 for eps in eps_values}}
                for bin_id in range(10)
            },
        }
        for family in families
    }
    snapshots: list[dict[str, object]] = []
    family_orders: list[dict[str, object]] = []
    next_start = dict.fromkeys(families, 0)
    pass_exact: dict[str, Anchor] = {}
    pass_twin: dict[str, Anchor] = {}
    saturated_at: dict[str, int | None] = dict.fromkeys(families)
    completed_rounds = 0
    stopped_early = False
    round_elapsed = 0.0
    probe_started = time.perf_counter()
    round_started = probe_started

    if resume:
        if not state_path.exists():
            raise FileNotFoundError(f"no checkpoint to resume from: {state_path}")
        state = _load_state(state_path)
        if int(state.get("schema", 0)) != 15:
            raise ValueError("checkpoint schema is not 15; start a fresh probe")
        if state.get("probe_fingerprint") != probe_fingerprint:
            # The known repaired December checkpoint is compatible with the
            # reporting-only path. Verify the unchanged geometry sources and
            # original fingerprint; never permit new candidate generation.
            legacy_sources = {
                _golden_families.__file__: "bc751f41e2253a4da0f41870a67246aa212274c3ebb916f2aac4aec1314733c5",
                _golden_similarity.__file__: "94bb3910954c8362c9bcd7727be1e05079ae38d854f20eff8211b282711977f8",
                _golden_geometry.__file__: "dd414658ed5ba6bc6dcf1ecdcb61b50ef732f1624dadbfa5266b03b76845e4c2",
            }
            compatible = (report_only and state.get("probe_fingerprint") ==
                          "d1390723d133a47aa2ee798801b146b9375e8e9b924c095c9c2e138810825acf"
                          and master_seed == MASTER_SEED
                          and all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
                                  for path, sha in legacy_sources.items()))
            if not compatible:
                # The completed DL-6 report is immutable historical evidence.
                # Once geometry changes, only reproduce the hash-pinned report;
                # never regenerate old anchors with the repaired rasterizer.
                historical = state_path.parent / "phase0_report.json"
                historical_hash = "dcc9c65216bf69e5dc7251b4ff3353ffce6c7c889cb7c3dce5d47daabf7c6a69"
                if (report_only and state.get("probe_fingerprint") ==
                        "d1390723d133a47aa2ee798801b146b9375e8e9b924c095c9c2e138810825acf"
                        and screening is None and master_seed == MASTER_SEED and list(counts) == state.get("counts")
                        and state.get("completed_rounds") == len(counts)
                        and ledger_path.stat().st_size == state.get("attempt_ledger_size")
                        and historical.is_file()):
                    content = historical.read_bytes()
                    if hashlib.sha256(content).hexdigest() == historical_hash:
                        output.parent.mkdir(parents=True, exist_ok=True)
                        with output.open("xb") as stream:
                            stream.write(content)
                        return json.loads(content)
                raise ValueError("checkpoint configuration differs from this run")
        candidate_fingerprint = state["probe_fingerprint"]
        saved_counts = [int(x) for x in state.get("counts", [])]
        if saved_counts != list(counts[:len(saved_counts)]):
            raise ValueError("checkpoint counts are not a prefix of the "
                             "requested doubling schedule")
        completed_rounds = int(state["completed_rounds"])
        stopped_early = bool(state.get("stopped_early", False))
        round_elapsed = float(state.get("round_elapsed", 0.0))
        next_start = {family: int(state["next_start"][family])
                      for family in families}
        counters = state["counters"]  # type: ignore[assignment]
        snapshots = state["snapshots"]  # type: ignore[assignment]
        family_orders = state["family_order_by_pass"]
        replay_candidates = state.get(
            "ascending_replay_candidates", [])  # type: ignore[assignment]
        if report_only:
            if saved_counts != list(counts) or not (completed_rounds == len(counts) or stopped_early):
                raise ValueError("report-only needs a completed candidate schedule")
            # Report counts are sufficient here. Rebuild memberships from the
            # saved acceptance masks without regenerating thousands of grids.
            for record in state["anchors"]:
                for index_id, index in index_objects.items():
                    kind = index_id // (3 * n_eps)
                    if ((kind == 0) != (record["kind"] == "exact")
                            or not int(record["acceptance_mask"]) >> index_id & 1):
                        continue
                    family = record.get("acceptance_families", {}).get(str(index_id), record["family"])
                    index.accepted_by_family[family] += 1
                    if kind == 0:
                        index.accepted_by_family_density[family, int(record["density_bin"])] += 1
            for family in families:
                for tau, indices in tau_indices.items():
                    for eps, index in zip(eps_values, indices, strict=True):
                        expected = snapshots[-1]["retained_by_tau_eps"][str(tau)][family][str(eps)]
                        if index.accepted_by_family.get(family, 0) != expected:
                            raise ValueError("checkpoint membership differs from saved snapshot")
        else:
            exact_anchors, twin_anchors = _restore_anchors(
                state["anchors"], index_objects, resolution, master_seed, n_eps, generate)
            pass_exact, pass_twin = _restore_anchors(
                state["pass_anchors"], {}, resolution, master_seed, n_eps, generate)
        separation_work = {tau: state["separation_work"][str(tau)] for tau in TAU_VALUES}
        for index_id, index in index_objects.items():
            for counter, value in state["index_rejections"][str(index_id)].items():
                setattr(index, counter, int(value))
        ledger_size = int(state["attempt_ledger_size"])
        if report_only:
            if ledger_path.stat().st_size != ledger_size:
                raise ValueError("report-only requires the exact checkpoint ledger")
        else:
            with ledger_path.open("r+b") as ledger:
                if ledger.seek(0, 2) < ledger_size:
                    raise ValueError("attempt ledger is shorter than the checkpoint")
                ledger.truncate(ledger_size)
        round_started = time.perf_counter() - round_elapsed
        print(f"[probe] resumed in round {completed_rounds + 1} "
              f"({len(state['anchors'])} anchors)", flush=True)
    else:
        if state_path.exists():
            raise FileExistsError(f"refusing to overwrite existing checkpoint: {state_path}")
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.touch(exist_ok=False)

    # Geometry fixtures are calibrated before candidate processing; they are
    # not FEA cases and do not enter any capacity count.
    fixture_report = _fixtures(resolution)

    def select_eps() -> tuple[list[float], float | None, list[float],
                              dict[float, int], float]:
        strut_families = [family for family in ("cubic_strut", "bcc_strut")
                          if family in families]

        def eligible_eps(eps: float) -> bool:
            if not fixture_report["all_expected"]:
                return False
            for family in strut_families:
                denom = int(counters[family]["pre_v4_v6_count"])
                passed = int(counters[family]["v4_pre_v6_pass_by_eps"][str(eps)])
                if not denom or passed / denom < 0.90:
                    return False
            return True

        eligible = [eps for eps in EPS_INITIAL if eligible_eps(eps)]
        if not eligible:
            return eligible, None, [], {}, 0.02
        initial_counts = {
            eps: sum(tau_indices[0.02][eps_values.index(eps)]
                     .accepted_by_family.get(family, 0)
                     for family in families)
            for eps in eligible
        }
        best_count = max(initial_counts.values())
        best_initial = min(eps for eps, value in initial_counts.items()
                           if value == best_count)
        refined = sorted({float(np.clip(best_initial * multiplier, 0.0, 0.04))
                          for multiplier in EPS_MULTIPLIERS})
        refined_counts = {
            eps: sum(tau_indices[0.02][eps_values.index(eps)]
                     .accepted_by_family.get(family, 0)
                     for family in families)
            for eps in refined
        }
        selected = min(
            (eps for eps in refined if eligible_eps(eps)),
            key=lambda eps: (-refined_counts[eps], eps),
        )
        return eligible, best_initial, refined, refined_counts, selected

    processed = 0
    last_progress = time.perf_counter()
    checkpoint_due = False
    order_rng = np.random.Generator(np.random.PCG64(master_seed + 6))
    for _ in family_orders:
        order_rng.permutation(families)
    slot_base = 0
    for round_index, stop_at in enumerate(counts):
        if stopped_early:
            break
        prior_count = counts[round_index - 1] if round_index else 0
        slot_count = ceil((stop_at - prior_count) / ATTEMPTS_PER_SLOT)
        first_slot = slot_base
        slot_base += slot_count
        if round_index < completed_rounds:
            continue
        start = min(next_start.values())
        round_processed = sum(next_start.values()) - prior_count * len(families)
        for candidate_index in range(start, stop_at):
            attempt_index, offset = divmod(candidate_index - prior_count, slot_count)
            slot_index = first_slot + offset
            pass_record = family_orders[-1] if family_orders else {}
            if (pass_record.get("round_index"), pass_record.get("attempt_index")) != (
                    round_index, attempt_index):
                pass_exact.clear()
                pass_twin.clear()
                pass_record = {
                    "round_index": round_index,
                    "attempt_index": attempt_index,
                    "family_order": order_rng.permutation(families).tolist(),
                }
                family_orders.append(pass_record)
            order = pass_record["family_order"]
            for family in order:
                if candidate_index < next_start[family]:
                    continue
                if checkpoint_due:
                    # Safe boundary: every earlier candidate is fully applied,
                    # so saving here cannot double count on resume.
                    now = time.perf_counter()
                    _save_state(state_path, _state_payload(
                        round_index, now - round_started, counts, next_start,
                        counters, snapshots, family_orders, exact_anchors,
                        twin_anchors, probe_fingerprint, replay_candidates,
                        separation_work, index_objects, (pass_exact, pass_twin),
                        ledger_path.stat().st_size))
                    print(f"[probe] mid-round checkpoint at round "
                          f"{round_index + 1}, candidate {candidate_index + 1}/{stop_at} "
                          f"({now - round_started:.0f}s in round)", flush=True)
                    checkpoint_due = False
                next_start[family] = candidate_index + 1
                counters[family]["candidates"] = int(counters[family]["candidates"]) + 1
                recipe, grid, _ = generate(
                    family, slot_index, attempt_index, resolution, master_seed)
                attempt_record = {
                    "round_index": round_index,
                    "candidate_index": candidate_index,
                    "seed": recipe.seed(master_seed),
                    "recipe": json.loads(recipe.canonical_json()),
                }
                with ledger_path.open("a", encoding="utf-8") as ledger:
                    ledger.write(json.dumps(attempt_record, separators=(",", ":")) + "\n")
                bin_counts = counters[family]["by_density_bin"][str(recipe.density_bin)]
                bin_counts["candidates"] += 1
                gates = base_geometry_gates(grid, recipe.target_density)
                for gate in ("v1", "v2", "v3", "v6"):
                    if gates[gate]:
                        bin_counts[f"{gate}_pass"] += 1
                        counters[family][f"{gate}_pass"] = int(
                            counters[family][f"{gate}_pass"]) + 1
                processed += 1
                round_processed += 1
                if checkpoint_every and processed % checkpoint_every == 0:
                    checkpoint_due = True
                if progress_every and processed % progress_every == 0:
                    now = time.perf_counter()
                    rate = round_processed / max(now - round_started, 1e-9)
                    print(f"[probe] round {round_index + 1}/{len(counts)} "
                          f"candidate {candidate_index + 1}/{stop_at} "
                          f"processed {round_processed} cells this doubling "
                          f"({rate:.1f}/s, {now - last_progress:.0f}s since last)",
                          flush=True)
                    last_progress = now
                if not (gates["v1"] and gates["v2"] and gates["v3"]):
                    continue
                bin_counts["v1_v2_v3_pass"] += 1
                counters[family]["pre_v4_count"] = int(counters[family]["pre_v4_count"]) + 1
                if not gates["v6"]:
                    continue
                bin_counts["v1_v2_v3_v6_pass"] += 1
                counters[family]["pre_v4_v6_count"] = int(
                    counters[family]["pre_v4_v6_count"]) + 1
                metrics = v4_metrics(grid)
                passing_eps = list(range(n_eps))
                while passing_eps and not v4_pass(metrics, eps_values[passing_eps[0]]):
                    passing_eps.pop(0)
                for eps_index in passing_eps:
                    eps = eps_values[eps_index]
                    counters[family]["v4_pass_by_eps"][str(eps)] += 1
                    counters[family]["v4_pre_v6_pass_by_eps"][str(eps)] += 1
                    bin_counts["v4_pass_by_eps"][str(eps)] += 1
                if not passing_eps:
                    continue
                canonical, _, canonical_hash = canonicalize(grid)
                v4_mask = sum(1 << eps_index for eps_index in passing_eps)
                replay_candidates.append({
                    "family": family,
                    "slot_index": slot_index,
                    "candidate_index": candidate_index,
                    "round_index": round_index,
                    "attempt_index": attempt_index,
                    "density_bin": recipe.density_bin,
                    "rho": float(gates["rho"]),
                    "canonical_hash": canonical_hash,
                    "v4_mask": v4_mask,
                })
                pair_distance_cache.clear()
                pair_separated_bounds.clear()
                hamming_cache.clear()
                prepared = SeparationIndex.prepare(canonical, raw_grid=grid)
                rho = float(gates["rho"])
                pass_exact_mask = 0
                pass_twin_mask = 0
                for tau_index, tau in enumerate(TAU_VALUES):
                    exact_membership_mask = sum(
                        1 << _index_id(0, tau_index, eps_index, n_eps)
                        for eps_index in passing_eps)
                    exact_blockers = _candidate_anchor_memberships(
                        exact_anchors, exact_membership_mask, rho, tau, pass_exact)
                    pass_exact_mask |= exact_membership_mask
                    exact_scratch = SeparationIndex(
                        resolution, tau, pair_distance_cache,
                        pair_separated_bounds, hamming_cache)
                    exact_rejected_mask = 0
                    exact_hash_rejected_mask = 0
                    for anchor, membership in exact_blockers:
                        if membership & ~exact_rejected_mask == 0:
                            continue
                        exact_scratch.by_density_bin = {
                            exact_scratch._bin(anchor.rho): [anchor]}
                        separated, _ = exact_scratch.separated(
                            prepared, recipe.density_bin, rho, canonical_hash)
                        if not separated:
                            exact_rejected_mask |= membership
                            if anchor.canonical_hash == canonical_hash:
                                exact_hash_rejected_mask |= membership
                    work = separation_work[tau]
                    work["unique_anchor_comparisons"] = int(
                        work["unique_anchor_comparisons"]) + exact_scratch.pair_comparisons
                    work["exact_pair_distance_evaluations"] = (
                        int(work["exact_pair_distance_evaluations"])
                        + exact_scratch.exact_pair_distance_evaluations)
                    work["pair_distance_cache_hits"] = (
                        int(work["pair_distance_cache_hits"])
                        + exact_scratch.pair_distance_cache_hits)
                    for name in ("minimum_raw_hamming_fraction",
                                 "minimum_full_delta_fraction"):
                        candidate_minimum = getattr(exact_scratch, name)
                        saved_minimum = work[name]
                        if candidate_minimum is not None and (
                                saved_minimum is None
                                or candidate_minimum < float(saved_minimum)):
                            work[name] = candidate_minimum
                    exact_anchor: Anchor | None = None
                    for eps_index in passing_eps:
                        index = tau_indices[tau][eps_index]
                        bit = 1 << _index_id(0, tau_index, eps_index, n_eps)
                        if exact_rejected_mask & bit:
                            if exact_hash_rejected_mask & bit:
                                index.exact_duplicate_rejections += 1
                            else:
                                index.near_duplicate_rejections += 1
                            continue
                        if exact_anchor is None:
                            exact_anchor = exact_anchors.get(canonical_hash)
                            if exact_anchor is None:
                                exact_anchor = Anchor(
                                    family_id=family,
                                    density_bin=recipe.density_bin,
                                    rho=rho,
                                    canonical_hash=canonical_hash,
                                    packed=prepared.packed,
                                    slot_index=slot_index,
                                    attempt_index=attempt_index,
                                )
                                exact_anchors[canonical_hash] = exact_anchor
                        exact_anchor.acceptance_mask |= bit
                        exact_anchor.acceptance_families[str(
                            _index_id(0, tau_index, eps_index, n_eps))] = family
                        index.add(exact_anchor, family)

                    for method, kind in (("24_rotation_hamming", 1),
                                         ("48_group_hamming", 2)):
                        twin_membership_mask = sum(
                            1 << _index_id(kind, tau_index, eps_index, n_eps)
                            for eps_index in passing_eps)
                        twin_blockers = _candidate_anchor_memberships(
                            twin_anchors, twin_membership_mask, rho, tau, pass_twin)
                        pass_twin_mask |= twin_membership_mask
                        twin_rejected_mask = 0
                        blocker_anchors = [anchor for anchor, _ in twin_blockers]
                        blocker_distances = _batched_hamming_minima(
                            prepared, blocker_anchors, proper_only=(kind == 1),
                            hamming_cache=hamming_cache, resolution=resolution)
                        for (_anchor, membership), distance in zip(
                                twin_blockers, blocker_distances, strict=True):
                            if membership & ~twin_rejected_mask == 0:
                                continue
                            if distance <= tau + 1e-12:
                                twin_rejected_mask |= membership
                        twin_anchor: Anchor | None = None
                        for eps_index in passing_eps:
                            twin_index = twin_indices[method][tau][eps_index]
                            bit = 1 << _index_id(kind, tau_index, eps_index, n_eps)
                            if twin_rejected_mask & bit:
                                twin_index.rejections += 1
                                continue
                            if twin_anchor is None:
                                twin_anchor = twin_anchors.get(prepared.raw_hash)
                                if twin_anchor is None:
                                    twin_anchor = Anchor(
                                        family_id=family,
                                        density_bin=recipe.density_bin,
                                        rho=rho,
                                        canonical_hash=canonical_hash,
                                        packed=prepared.raw_packed,
                                        raw_hash=prepared.raw_hash,
                                        slot_index=slot_index,
                                        attempt_index=attempt_index,
                                    )
                                    twin_anchors[prepared.raw_hash] = twin_anchor
                            twin_anchor.acceptance_mask |= bit
                            twin_anchor.acceptance_families[str(
                                _index_id(kind, tau_index, eps_index, n_eps))] = family
                            twin_index.add(twin_anchor, family)
                for pass_index, key, packed, raw_hash, mask in (
                    (pass_exact, canonical_hash, prepared.packed, "", pass_exact_mask),
                    (pass_twin, prepared.raw_hash, prepared.raw_packed,
                     prepared.raw_hash, pass_twin_mask),
                ):
                    earlier = pass_index.get(key)
                    if earlier is None:
                        earlier = Anchor(
                            family, recipe.density_bin, rho, canonical_hash, packed,
                            raw_hash=raw_hash, slot_index=slot_index,
                            attempt_index=attempt_index,
                        )
                        pass_index[key] = earlier
                    earlier.acceptance_mask |= mask
        # Retention snapshots at each cumulative candidate count.
        snapshot_counts = {
            str(tau): {
                family: {
                    str(eps): int(tau_indices[tau][idx].accepted_by_family.get(family, 0))
                    for idx, eps in enumerate(eps_values)
                }
                for family in families
            }
            for tau in TAU_VALUES
        }
        _, _, _, _, round_eps = select_eps()
        snapshots.append({
            "candidate_count_per_family": stop_at,
            "retained_by_tau_eps": snapshot_counts,
            "retained_by_bin_tau_eps": {
                str(tau): {family: {str(eps): {
                    str(b): int(tau_indices[tau][idx].accepted_by_family_density.get((family, b), 0))
                    for b in range(10)} for idx, eps in enumerate(eps_values)}
                    for family in families} for tau in TAU_VALUES},
            "eps_open_selected_at_doubling": round_eps,
            "elapsed_seconds": time.perf_counter() - round_started,
            "peak_rss_bytes_this_process": _peak_rss_bytes(),
            "retained_anchor_counts": {"exact": len(exact_anchors), "twin": len(twin_anchors)},
            "exact_fft_pairs_by_tau": {
                str(tau): work["exact_pair_distance_evaluations"]
                for tau, work in separation_work.items()
            },
        })
        converged_early = False
        if len(snapshots) > 1:
            previous = snapshots[-2]["retained_by_tau_eps"]["0.02"]
            current = snapshots[-1]["retained_by_tau_eps"]["0.02"]
            growth = []
            for family in families:
                before = int(previous[family][str(round_eps)])
                after = int(current[family][str(round_eps)])
                growth.append(0.0 if before == after == 0 else
                              (after - before) / before if before else float("inf"))
            converged_early = all(value < 0.05 for value in growth)
        _save_state(state_path, _state_payload(
            round_index + 1, 0.0, counts, next_start, counters, snapshots,
            family_orders, exact_anchors, twin_anchors, probe_fingerprint,
            replay_candidates, separation_work, index_objects, ({}, {}),
            ledger_path.stat().st_size, converged_early))
        print(f"[probe] checkpoint written after round {round_index + 1} "
              f"({state_path})", flush=True)
        round_started = time.perf_counter()
        checkpoint_due = False
        if converged_early:
            stopped_early = True
            print("[probe] all active families are below 5% growth; "
                  "stopping at the first converged doubling", flush=True)
            break
        if stop_at == counts[-1]:
            break

    # Initial sweep selects by unique retained capacity at tau=0.02. The
    # refined grid was included in the same stream so this selection is exact.
    eligible_eps, best_initial, refined, refined_counts, selected_eps = select_eps()

    # A selected threshold can differ from 0.04; derive saturation from its
    # observed doubling curve instead of treating unsaturated counts as final.
    selected_index = tau_indices[0.02][eps_values.index(selected_eps)]
    from src.data.golden_capacity_replay import replay

    selected_eps_bit = 1 << eps_values.index(selected_eps)
    ascending_records = sorted(
        (record for record in replay_candidates
         if int(record["v4_mask"]) & selected_eps_bit),
        key=lambda record: (int(record["candidate_index"]), str(record["family"])),
    )
    replay_path = state_path.with_name(
        f"{state_path.name}.replay-{snapshots[-1]['candidate_count_per_family']}.sqlite")
    ascending_index, replay_seconds = replay(
        ascending_records, resolution, master_seed, replay_path,
        f"{candidate_fingerprint}|{probe_fingerprint}|{selected_eps}",
        progress_every, checkpoint_every, generate=generate)
    ascending_counts = {
        family: int(ascending_index.accepted_by_family.get(family, 0))
        for family in families
    }
    round_robin_selected_counts = {
        family: int(selected_index.accepted_by_family.get(family, 0))
        for family in families
    }
    ascending_order_sensitivity = {
        "family_order": sorted(families),
        "candidate_order": "same retry pass and local slot order, ascending family ID within each slot",
        "tau_nd": 0.02,
        "eps_open": selected_eps,
        "retained_by_family": ascending_counts,
        "retained_total": sum(ascending_counts.values()),
        "round_robin_retained_by_family": round_robin_selected_counts,
        "round_robin_retained_total": sum(round_robin_selected_counts.values()),
        "difference_by_family": {
            family: ascending_counts[family] - round_robin_selected_counts[family]
            for family in families
        },
        "difference_total": sum(ascending_counts.values())
        - sum(round_robin_selected_counts.values()),
        "geometry_and_v4_passers_replayed": len(ascending_records),
    }
    selected_curve = []
    for snap in snapshots:
        selected_counts = {
            family: int(snap["retained_by_tau_eps"]["0.02"][family][str(selected_eps)])
            for family in families
        }
        selected_curve.append(selected_counts)
    selected_growth = {}
    for snap_i, snap in enumerate(snapshots):
        if snap_i == 0:
            continue
        snapshot_growth = {}
        for family in families:
            prev = selected_curve[snap_i - 1][family]
            current = selected_curve[snap_i][family]
            growth_value = (0.0 if prev == 0 and current == 0 else
                            (current - prev) / prev if prev else None)
            if (growth_value is not None and growth_value < 0.05
                    and saturated_at[family] is None):
                saturated_at[family] = snap["candidate_count_per_family"]
            selected_growth[f"{snap['candidate_count_per_family']}|{family}"] = growth_value
            snapshot_growth[family] = growth_value
        snap["selected_eps_growth_by_family"] = snapshot_growth
    capacities = {}
    capacity_by_bin = {}
    for family in families:
        convergence_count = saturated_at[family]
        if convergence_count is None:
            capacities[family] = int(selected_index.accepted_by_family.get(family, 0))
        else:
            converged_snapshot = next(
                snap for snap in snapshots
                if snap["candidate_count_per_family"] == convergence_count
            )
            capacities[family] = int(converged_snapshot[
                "retained_by_tau_eps"]["0.02"][family][str(selected_eps)])
            if "retained_by_bin_tau_eps" in converged_snapshot:
                capacity_by_bin[family] = converged_snapshot[
                    "retained_by_bin_tau_eps"]["0.02"][family][str(selected_eps)]
    converged = {family: saturated_at[family] is not None for family in families}
    contract_schedule = counts == CAPACITY_SCHEDULE
    capacity_is_converged = contract_schedule and all(converged.values())
    capacity_total = sum(min(capacities[f], 2000) for f in families
                         if converged[f])
    observed_counts = {family: int(selected_index.accepted_by_family.get(family, 0))
                       for family in families}
    observed_lower_bound = sum(min(observed_counts[f], 2000) for f in families)

    counts_by_family_tau_eps = {}
    for family in families:
        counts_by_family_tau_eps[family] = {
            str(tau): {
                str(eps): int(tau_indices[tau][idx].accepted_by_family.get(family, 0))
                for idx, eps in enumerate(eps_values)
            }
            for tau in TAU_VALUES
        }
    report: dict[str, object] = {
        "spec": "DATASET_SCOPE v1.2 Phase 0, geometry-only; no FEA",
        "candidate_stream_policy": {
            "attempts_per_slot": ATTEMPTS_PER_SLOT,
            "budget_unit": "generated candidates per family",
            "slot_cohort_rule": "ceil(new candidates per family / 10) fresh slots per doubling",
            "attempt_order": "retry pass, ascending family-local slot index, seeded family order",
            "density_bin_rule": "family-local slot index modulo 10",
            "density_seed_attempt_index": 0,
            "mode_index_rule": "(density bin + within-bin slot index + attempt index) modulo mode count",
            "recipe_seed_rule": "first 16 hex digits of SHA256(v1|family|slot_id|attempt|master_seed)",
            "family_order_seed": master_seed + 6,
            "slot_retirement": "keep slots through all scheduled geometry-only attempts",
            "attempt_ledger": str(ledger_path),
        },
        "resolution": resolution,
        "master_seed": master_seed,
        "probe_fingerprint": candidate_fingerprint,
        "report_implementation_fingerprint": probe_fingerprint,
        "replay_checkpoint": str(replay_path),
        "algorithm": fingerprint_payload["algorithm"],
        "implementation_sha256": implementation_sha256,
        "implementation_files": implementation_files,
        "families": list(families),
        "random_field_screening": screening,
        "excluded_families": list(EXCLUDED_FAMILIES),
        "family_exclusion_rationale": {
            "octet_truss": (
                "DL-4 2026-12-06: ~2% yield through V1-V3 plus V6 in the Phase 0 "
                "octet retry audit; excluded from the active release set so the "
                "all-families-converged gate remains reachable."
            )
        },
        "candidate_counts": [int(snap["candidate_count_per_family"])
                             for snap in snapshots],
        "candidate_count_schedule_requested": list(counts),
        "contract_capacity_schedule": contract_schedule,
        "family_order_by_pass": family_orders,
        "saturation_rule": "first doubling with <5% retained growth; cap 40,000",
        "family_saturated_at": saturated_at,
        "family_capacity_at_selected_eps_tau_0.02": capacities,
        "family_capacity_by_bin_at_saturation": capacity_by_bin,
        "family_observed_count_at_last_doubling": observed_counts,
        "family_converged": converged,
        "capacity_total_capped_2000_per_family": capacity_total,
        "observed_capacity_lower_bound_capped_2000_per_family": observed_lower_bound,
        "capacity_total_is_converged": capacity_is_converged,
        "release_floor_supported_by_geometry_probe": bool(
            capacity_is_converged and capacity_total >= 2000),
        "v4_initial_eps": list(EPS_INITIAL),
        "v4_refinement_multipliers": list(EPS_MULTIPLIERS),
        "v4_eligible_initial_eps": eligible_eps,
        "v4_best_initial_eps": best_initial,
        "v4_refined_eps": refined,
        "v4_refined_retained_counts_tau_0.02": refined_counts,
        "v4_selected_eps_open": selected_eps,
        "v4_fixture_report": fixture_report,
        "v4_thin_feature_false_negative_report": (
            _thin_feature_false_negative_report(fixture_report, selected_eps)
        ),
        "v4_evaluation_population": (
            "V1-V3 and V6 passers; V6 failures skip V4 because they cannot be retained."
        ),
        "eps_values_evaluated": list(eps_values),
        "tau_sensitivity": list(TAU_VALUES),
        "retained_by_family_tau_eps": counts_by_family_tau_eps,
        "twin_audit_retained_by_family_tau_eps": {
            method: {
                str(tau): {
                    str(eps): {
                        family: int(twin_indices[method][tau][idx]
                                    .accepted_by_family.get(family, 0))
                        for family in families
                    }
                    for idx, eps in enumerate(eps_values)
                }
                for tau in TAU_VALUES
            }
            for method in twin_indices
        },
        "twin_audit_rejections": {
            method: {
                str(tau): sum(index.rejections for index in indexes)
                for tau, indexes in by_tau.items()
            }
            for method, by_tau in twin_indices.items()
        },
        "candidate_gate_counts": counters,
        "round_snapshots": snapshots,
        "selected_eps_growth_by_doubling": selected_growth,
        "ascending_order_sensitivity": ascending_order_sensitivity,
        "retained_by_family_density_bin_tau_eps": {
            str(tau): {
                str(eps): {
                    family: {
                        str(bin_id): index.accepted_by_family_density.get(
                            (family, bin_id), 0)
                        for bin_id in range(10)
                    }
                    for family, index in (
                        (family, tau_indices[tau][idx]) for family in families
                    )
                }
                for idx, eps in enumerate(eps_values)
            }
            for tau in TAU_VALUES
        },
        "separation_stats_by_tau": {
            str(tau): {
                "exact_duplicate_rejections": sum(i.exact_duplicate_rejections
                                                   for i in indices),
                "near_duplicate_rejections": sum(i.near_duplicate_rejections
                                                   for i in indices),
                "unique_candidate_anchor_pairs": separation_work[tau][
                    "unique_anchor_comparisons"],
                "exact_pair_distance_evaluations": separation_work[tau][
                    "exact_pair_distance_evaluations"],
                "pair_distance_cache_hits": separation_work[tau][
                    "pair_distance_cache_hits"],
                "minimum_raw_hamming_fraction": separation_work[tau][
                    "minimum_raw_hamming_fraction"],
                "minimum_full_delta_fraction": separation_work[tau][
                    "minimum_full_delta_fraction"],
            } for tau, indices in tau_indices.items()
        },
        "pair_comparison_semantics": (
            "Unique candidate-anchor pairs after unioning membership across V4 "
            "indices; distance decisions are shared across indices with the "
            "same candidate and tau."
        ),
        "duration_seconds": time.perf_counter() - probe_started,
        "runtime": {
            "completed_round_seconds": sum(snap["elapsed_seconds"] for snap in snapshots),
            "ascending_replay_seconds": replay_seconds,
            "peak_rss_bytes_this_process": _peak_rss_bytes(),
        },
        "limitations": [
            "FEA, L5 cubic-symmetry eligibility, and Section 5.5 pilot acceptance are not evaluated in Phase 0.",
            "sym_random_field is not screened unless five-family converged capacity is below 2,000.",
            "Phase 0 capacity counts do not authorize production or release sizing until the later pilot is frozen.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=_parse_counts,
                        default=CAPACITY_SCHEDULE,
                        help="per-family cumulative candidate counts, doubled each round")
    parser.add_argument("--output", type=Path, required=True,
                        help="new JSON report path; existing files are never overwritten")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="checkpoint path (default: <output>.ckpt.json.gz)")
    parser.add_argument("--resume", action="store_true",
                        help="resume from the checkpoint, mid-round if needed")
    parser.add_argument("--progress-every", type=int, default=500,
                        help="print progress every N candidate cells (0 disables)")
    parser.add_argument("--checkpoint-every", type=int, default=1000,
                        help="write a resume-safe checkpoint every N cells (0 disables)")
    parser.add_argument("--report-only", action="store_true",
                        help="resume final reporting from a completed candidate checkpoint")
    parser.add_argument("--screen-from", type=Path,
                        help="converged five-family report below the release floor")
    parser.add_argument("--screen-config", type=Path, default=Path("configs/golden_phase1.yaml"))
    args = parser.parse_args()
    screening = None
    if args.screen_from is not None:
        content = args.screen_from.read_bytes()
        prior = json.loads(content)
        if (prior.get("families") != list(GOLDEN_FAMILIES)
                or not prior.get("capacity_total_is_converged")
                or prior.get("implementation_sha256") != _implementation_digest()[0]
                or prior.get("resolution") != RESOLUTION or prior.get("master_seed") != MASTER_SEED
                or not 0 <= prior["capacity_total_capped_2000_per_family"] < 2000):
            raise ValueError("screening requires current, converged five-family shortfall evidence")
        settings = yaml.safe_load(args.screen_config.read_text())["random_field"]
        screening = {"five_family_capacity": prior["capacity_total_capped_2000_per_family"],
                     "five_family_report_sha256": hashlib.sha256(content).hexdigest(),
                     "random_field": settings}
    report = run_probe(args.counts, args.output, checkpoint=args.checkpoint,
                       resume=args.resume, progress_every=args.progress_every,
                       checkpoint_every=args.checkpoint_every, report_only=args.report_only,
                       screening=screening)
    print(json.dumps({
        "report": str(args.output),
        "capacity_total": report["capacity_total_capped_2000_per_family"],
        "converged": report["capacity_total_is_converged"],
        "eps_open": report["v4_selected_eps_open"],
        "elapsed_seconds": report["duration_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
