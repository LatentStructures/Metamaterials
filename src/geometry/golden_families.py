"""Deterministic v1.2 recipe rasterizers used by the geometry-only pilot.

This module is intentionally separate from ``lattice_families``: the latter
implements the historical 32-cubed baseline and must not silently stand in for
the approved golden-data contract.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from src.geometry.voxelize import (
    grid_coords,
    periodic_axis_dist_sq,
    periodic_segment_dist_sq,
)

# Frozen canonical order. Never reorder or remove entries: ``stable_slot_id``
# and the per-family mode cycle both derive from these positions, so a reorder
# would silently regenerate every recipe in the dataset.
FAMILY_ORDER = (
    "cubic_strut",
    "octet_truss",
    "bcc_strut",
    "gyroid",
    "schwarz_p",
    "diamond_nodal",
)

# v1.2 DL-4 (2026-12-06): octet_truss is excluded from the active release set.
# The Phase 0 octet retry audit showed ~2% yield through V1-V3 plus V6 (all 25
# plain ``octet`` recipes in the 50-recipe audit were pinched), so the family
# cannot reach converged capacity without consuming the whole probe budget.
# It stays in FAMILY_ORDER so slot IDs remain stable and it can be re-enabled
# for a diagnostic replay.
EXCLUDED_FAMILIES = ("octet_truss",)

GOLDEN_FAMILIES = tuple(family for family in FAMILY_ORDER
                        if family not in EXCLUDED_FAMILIES)
RESOLUTION = 64
DENSITY_BINS = tuple((0.10 + 0.05 * i, 0.15 + 0.05 * i) for i in range(10))
MASTER_SEED = 20261108


@dataclass(frozen=True)
class Recipe:
    family_id: str
    slot_id: int
    attempt_index: int
    density_bin: int
    target_density: float
    mode: str
    m_ax: float = 1.0
    m_diag: float = 1.0
    f_ax: float = 1.0
    f_diag: float = 1.0
    sheet_offset_a: float = 0.0
    blend_weight: float = 0.0
    blend_other: str = ""

    def canonical_json(self) -> str:
        import json

        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)

    def seed(self, master_seed: int = MASTER_SEED) -> int:
        return _seed(self.family_id, self.slot_id, self.attempt_index, master_seed)


def _seed(family_id: str, slot_id: int, attempt_index: int,
          master_seed: int = MASTER_SEED) -> int:
    key = f"v1|{family_id}|{slot_id}|{attempt_index}|{master_seed}".encode()
    return int(hashlib.sha256(key).hexdigest()[:16], 16)


def sample_recipe(family_id: str, slot_index: int, attempt_index: int = 0,
                  master_seed: int = MASTER_SEED) -> Recipe:
    """Build one seed-stable recipe; ``slot_index`` cycles over 10 density bins."""
    if family_id not in FAMILY_ORDER:
        raise ValueError(f"unsupported v1.2 family {family_id!r}")
    if slot_index < 0 or attempt_index < 0:
        raise ValueError("slot_index and attempt_index must be nonnegative")
    stable_slot_id = FAMILY_ORDER.index(family_id) * 10_000_000 + slot_index
    rng_slot = np.random.Generator(np.random.PCG64(
        _seed(family_id, stable_slot_id, 0, master_seed)))
    rng = np.random.Generator(np.random.PCG64(
        _seed(family_id, stable_slot_id, attempt_index, master_seed)))
    density_bin = slot_index % len(DENSITY_BINS)
    low, high = DENSITY_BINS[density_bin]
    target = float(rng_slot.uniform(low, high))
    modes = {
        "cubic_strut": ("axial", "hybrid_cbcc"),
        "octet_truss": ("octet", "hybrid_octet_axial"),
        "bcc_strut": ("bcc", "hybrid_bcc_cubic"),
        "gyroid": ("sheet", "network", "blend_sheet", "blend_network"),
        "schwarz_p": ("sheet", "network", "blend_sheet", "blend_network"),
        "diamond_nodal": ("sheet", "network"),
    }[family_id]
    # Advance the mode across repeated draws in *each* density bin.
    mode = modes[(density_bin + slot_index // len(DENSITY_BINS) + attempt_index) % len(modes)]
    # Attempt zero shares the density seed. Consume its first draw so shape
    # parameters are independent of requested density.
    if attempt_index == 0:
        rng.uniform(low, high)
    m_ax = float(rng.uniform(0.7, 1.3))
    m_diag = float(rng.uniform(0.7, 1.3))
    f_ax = float(rng.uniform(1.0, 1.6))
    f_diag = float(rng.uniform(1.0, 1.6))
    offset = float(rng.uniform(0.0, 0.5)) if "sheet" in mode else 0.0
    blend_other = ""
    blend_weight = 0.0
    if mode.startswith("blend_"):
        blend_other = "schwarz_p" if family_id == "gyroid" else "gyroid"
        blend_weight = float(rng.uniform(0.05, 0.95))
    # Stable unique slot IDs are family-major, then density-bin and within-bin.
    return Recipe(
        family_id=family_id,
        slot_id=stable_slot_id,
        attempt_index=attempt_index,
        density_bin=density_bin,
        target_density=target,
        mode=mode,
        m_ax=m_ax,
        m_diag=m_diag,
        f_ax=f_ax,
        f_diag=f_diag,
        sheet_offset_a=offset,
        blend_weight=blend_weight,
        blend_other=blend_other,
    )


def _closest_threshold(field: np.ndarray, density: float) -> tuple[float, np.ndarray]:
    """Order-statistic threshold with ties included and lower-density tie break."""
    flat = np.asarray(field, dtype=np.float64).ravel()
    n = len(flat)
    target_count = density * n
    if not n or not np.isfinite(flat).all() or not 0 < density <= 1:
        raise ValueError("expected finite field and positive density at most one")
    ordered = np.sort(flat, kind="stable")
    # Included occupancy is monotone in the threshold index. Binary-search
    # the *achievable* counts, including the numerical tie tolerance.
    def included(index: int) -> int:
        return int(np.searchsorted(ordered, ordered[index] + 1e-12, side="right"))

    left, right = 0, n - 1
    while left < right:
        middle = (left + right) // 2
        if included(middle) < target_count:
            left = middle + 1
        else:
            right = middle
    choices = {left, max(0, left - 1)}
    best = min(choices, key=lambda i: (abs(included(i) - target_count), included(i), i))
    threshold = ordered[best]
    occ = np.asarray(field <= threshold + 1e-12, dtype=np.uint8)
    return float(threshold), occ


@lru_cache(maxsize=4)
def _coordinates(resolution: int) -> np.ndarray:
    c = grid_coords(resolution)
    x, y, z = np.meshgrid(c, c, c, indexing="ij")
    return np.stack((x.ravel(), y.ravel(), z.ravel()), axis=1)


def _node_distance_sq(points: np.ndarray, nodes: list[np.ndarray]) -> np.ndarray:
    out = np.full(points.shape[0], np.inf, dtype=np.float64)
    for node in nodes:
        delta = np.abs(points - node)
        delta = np.minimum(delta, 1.0 - delta)
        out = np.minimum(out, np.einsum("ij,ij->i", delta, delta))
    return out


def _segment_distance_sq(points: np.ndarray,
                         segments: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    out = np.full(points.shape[0], np.inf, dtype=np.float64)
    for a, b in segments:
        out = np.minimum(out, periodic_segment_dist_sq(points, a, b))
    return out


def _strut_layout(family: str, mode: str):
    axial = mode in {"axial", "hybrid_cbcc", "hybrid_octet_axial", "hybrid_bcc_cubic"}
    diagonal = mode != "axial"
    axial_axes = [0, 1, 2] if axial else []
    diagonal_segments: list[tuple[np.ndarray, np.ndarray]] = []
    if family == "cubic_strut" and diagonal:
        centre = np.full(3, 0.5)
        diagonal_segments = [(centre, np.asarray(corner, dtype=float))
                             for corner in product((0.0, 1.0), repeat=3)]
        nodes = [np.zeros(3), centre]
    elif family == "octet_truss":
        # FCC points and all nearest-neighbour chords within the unit cell.
        half = (0.0, 0.5, 1.0)
        points_fcc = [np.asarray(p, dtype=float) for p in product(half, repeat=3)
                      if sum(round(v * 2) for v in p) % 2 == 0]
        for i, a in enumerate(points_fcc):
            for b in points_fcc[i + 1:]:
                if abs(float(np.dot(b - a, b - a)) - 0.5) < 1e-12:
                    diagonal_segments.append((a, b))
        nodes = [np.mod(p, 1.0) for p in points_fcc]
    elif family == "bcc_strut" or (family == "cubic_strut" and not diagonal):
        if family == "bcc_strut":
            centre = np.full(3, 0.5)
            diagonal_segments = [(centre, np.asarray(corner, dtype=float))
                                 for corner in product((0.0, 1.0), repeat=3)]
            nodes = [np.zeros(3), centre]
        else:
            nodes = [np.zeros(3)]
    else:
        nodes = [np.zeros(3)]
    # Axial rings are represented analytically rather than as long segments.
    return axial_axes, diagonal_segments, nodes


@lru_cache(maxsize=24)
def _strut_components(family: str, mode: str, resolution: int
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pts = _coordinates(resolution)
    axial_axes, diag_segments, nodes = _strut_layout(family, mode)
    axial_sq = np.full(len(pts), np.inf, dtype=np.float64)
    if axial_axes:
        for axis in axial_axes:
            axial_sq = np.minimum(axial_sq, periodic_axis_dist_sq(pts, axis))
    diag_sq = (_segment_distance_sq(pts, diag_segments) if diag_segments
               else np.full(len(pts), np.inf, dtype=np.float64))
    diagonal_node_sq = _node_distance_sq(pts, nodes)
    axial_node_sq = _node_distance_sq(pts, [np.zeros(3)]) if axial_axes else axial_sq
    shape = (resolution,) * 3
    return tuple(component.reshape(shape) for component in
                 (axial_sq, diag_sq, axial_node_sq, diagonal_node_sq))


def _strut_field(recipe: Recipe, resolution: int) -> np.ndarray:
    axial_sq, diag_sq, axial_node_sq, diagonal_node_sq = _strut_components(
        recipe.family_id, recipe.mode, resolution)
    fields: list[np.ndarray] = []
    if np.isfinite(axial_sq).any():
        fields.append(np.minimum(np.sqrt(axial_sq) / recipe.m_ax,
                                 np.sqrt(axial_node_sq) / (recipe.m_ax * recipe.f_ax)))
    if recipe.mode != "axial":
        fields.append(np.minimum(np.sqrt(diag_sq) / recipe.m_diag,
                                 np.sqrt(diagonal_node_sq) / (recipe.m_diag * recipe.f_diag)))
    if not fields:
        raise ValueError(f"recipe has no struts: {recipe}")
    return np.minimum.reduce(fields).reshape((resolution,) * 3)


@lru_cache(maxsize=12)
def _tpms_field(family: str, resolution: int) -> np.ndarray:
    c = grid_coords(resolution)
    x, y, z = np.meshgrid(2 * np.pi * c, 2 * np.pi * c, 2 * np.pi * c,
                          indexing="ij")
    if family == "gyroid":
        return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    if family == "schwarz_p":
        return np.cos(x) + np.cos(y) + np.cos(z)
    if family == "diamond_nodal":
        return np.cos(x) * np.cos(y) * np.cos(z) - np.sin(x) * np.sin(y) * np.sin(z)
    raise ValueError(f"not a TPMS field family: {family}")


def rasterize_recipe(recipe: Recipe, resolution: int = RESOLUTION
                     ) -> tuple[np.ndarray, dict[str, float | str]]:
    """Rasterize a recipe at voxel centres and solve its density threshold."""
    if resolution <= 0 or resolution % 4:
        raise ValueError("v1.2 resolution must be positive and divisible by four")
    if recipe.family_id in {"cubic_strut", "octet_truss", "bcc_strut"}:
        field = _strut_field(recipe, resolution)
        threshold, occ = _closest_threshold(field, recipe.target_density)
        metadata: dict[str, float | str] = {"scale_threshold": threshold}
    else:
        field = _tpms_field(recipe.family_id, resolution)
        if recipe.blend_other:
            other = _tpms_field(recipe.blend_other, resolution)
            field = (1.0 - recipe.blend_weight) * field + recipe.blend_weight * other
        sigma = float(np.std(field, dtype=np.float64))
        c = recipe.sheet_offset_a * sigma
        metric = np.abs(field - c) if recipe.mode.endswith("sheet") else field
        threshold, occ = _closest_threshold(metric, recipe.target_density)
        metadata = {"scale_threshold": threshold, "sheet_offset": c,
                    "blend_weight": recipe.blend_weight,
                    "blend_other": recipe.blend_other}
    achieved = float(np.mean(occ, dtype=np.float64))
    metadata["achieved_density"] = achieved
    metadata["density_error"] = abs(achieved - recipe.target_density)
    return occ, metadata


def sample_and_rasterize(family_id: str, slot_index: int, attempt_index: int = 0,
                         resolution: int = RESOLUTION,
                         master_seed: int = MASTER_SEED
                         ) -> tuple[Recipe, np.ndarray, dict[str, float | str]]:
    recipe = sample_recipe(family_id, slot_index, attempt_index, master_seed)
    grid, metadata = rasterize_recipe(recipe, resolution)
    return recipe, grid, metadata

