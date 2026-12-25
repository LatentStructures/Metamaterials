"""Conditional v1.2 random-field candidate, available only on a shortfall."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from src.geometry.golden_families import DENSITY_BINS, FAMILY_ORDER, _closest_threshold
from src.geometry.golden_similarity import apply_cube_op, cube_group_operations
from src.geometry.voxelize import grid_coords


@dataclass(frozen=True)
class RandomFieldRecipe:
    family_id: str
    slot_id: int
    attempt_index: int
    density_bin: int
    target_density: float
    modes: tuple[tuple[int, int, int], ...]
    coefficients: tuple[tuple[float, float], ...]
    translations: tuple[tuple[int, int, int], ...]

    def seed(self, master_seed: int) -> int:
        key = f"v1|{self.family_id}|{self.slot_id}|{self.attempt_index}|{master_seed}".encode()
        return int(hashlib.sha256(key).hexdigest()[:16], 16)

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)


def sample_random_field(
    slot_index: int, attempt_index: int, *, master_seed: int,
    five_family_converged_capacity: int, release_floor: int,
    max_frequency: int, mode_count: int,
    translations: tuple[tuple[int, int, int], ...],
) -> RandomFieldRecipe:
    """Sample and store Fourier coefficients explicitly for deterministic replay."""
    if not 0 <= five_family_converged_capacity < release_floor:
        raise ValueError("random-field screening requires a converged capacity shortfall")
    if slot_index < 0 or attempt_index < 0 or max_frequency < 1 or mode_count < 1:
        raise ValueError("invalid slot or Fourier sampling settings")
    if not translations or (0, 0, 0) not in translations:
        raise ValueError("translations must include the identity")
    family = "sym_random_field"
    slot_id = len(FAMILY_ORDER) * 10_000_000 + slot_index

    def rng(attempt: int) -> np.random.Generator:
        key = f"v1|{family}|{slot_id}|{attempt}|{master_seed}".encode()
        seed = int(hashlib.sha256(key).hexdigest()[:16], 16)
        return np.random.Generator(np.random.PCG64(seed))

    density_bin = slot_index % len(DENSITY_BINS)
    target = float(rng(0).uniform(*DENSITY_BINS[density_bin]))
    random = rng(attempt_index)
    if attempt_index == 0:
        random.uniform(*DENSITY_BINS[density_bin])
    frequencies = np.indices((2 * max_frequency + 1,) * 3).reshape(3, -1).T
    frequencies -= max_frequency
    # Keep one representative of each ±k pair for a real Fourier series.
    nonzero = frequencies[np.any(frequencies != 0, axis=1)]
    first_nonzero = np.argmax(nonzero != 0, axis=1)
    unique = nonzero[nonzero[np.arange(len(nonzero)), first_nonzero] > 0]
    if mode_count > len(unique):
        raise ValueError("mode_count exceeds the available nonzero frequencies")
    selected = unique[random.choice(len(unique), mode_count, replace=False)]
    coefficients = random.normal(size=(mode_count, 2))
    return RandomFieldRecipe(
        family, slot_id, attempt_index, density_bin, target,
        tuple(tuple(map(int, row)) for row in selected),
        tuple(tuple(map(float, row)) for row in coefficients),
        translations,
    )


def rasterize_random_field(
    recipe: RandomFieldRecipe, resolution: int
) -> tuple[np.ndarray, dict[str, float]]:
    """Project the real field onto an origin-centred cubic translation group."""
    if resolution <= 0 or resolution % 4:
        raise ValueError("resolution must be positive and divisible by four")
    shifts = {tuple(value % resolution for value in shift) for shift in recipe.translations}
    operations = tuple(cube_group_operations())
    if (0, 0, 0) not in shifts:
        raise ValueError("translation group must contain the identity")
    for shift in shifts:
        for other in shifts:
            if tuple((a + b) % resolution for a, b in zip(shift, other, strict=True)) not in shifts:
                raise ValueError("translation set must be closed under addition")
        for axes, signs in operations:
            if tuple(sign * shift[axis] % resolution
                     for axis, sign in zip(axes, signs, strict=True)) not in shifts:
                raise ValueError("translation set must be cubic-invariant")
    coordinates = np.meshgrid(2 * np.pi * grid_coords(resolution),
                              2 * np.pi * grid_coords(resolution),
                              2 * np.pi * grid_coords(resolution), indexing="ij", sparse=True)
    field = np.zeros((resolution,) * 3)
    for mode, (cosine, sine) in zip(recipe.modes, recipe.coefficients, strict=True):
        phase = sum(k * x for k, x in zip(mode, coordinates, strict=True))
        field += cosine * np.cos(phase) + sine * np.sin(phase)
    projected = np.zeros_like(field)
    for axes, signs in operations:
        oriented = apply_cube_op(field, axes, signs)
        for shift in sorted(shifts):
            projected += np.roll(oriented, shift, axis=(0, 1, 2))
    projected /= len(operations) * len(shifts)
    threshold, occ = _closest_threshold(projected, recipe.target_density)
    rho = float(occ.mean())
    return occ, {"scale_threshold": threshold, "achieved_density": rho,
                 "density_error": abs(rho - recipe.target_density)}
