"""Reusable v1.2 geometry acceptance and ordered separation checks."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from src.data.probe_golden_capacity import Anchor, SeparationIndex
from src.geometry.golden_similarity import canonicalize, delta_nd
from src.validation.golden_geometry import base_geometry_gates, v4_metrics, v4_pass


@dataclass(frozen=True)
class GeometryRecord:
    sample_id: str
    canonical_hash: str
    grid: np.ndarray
    rho: float

    @cached_property
    def separation_anchor(self) -> Anchor:
        packed = np.packbits(self.grid.ravel(), bitorder="little").tobytes()
        return Anchor("", 0, self.rho, self.canonical_hash, packed)


def check_geometry(
    grid: np.ndarray, family: str, *, requested_density: float | None,
    eps_open: float, tau: float, blockers: Iterable[GeometryRecord],
) -> tuple[GeometryRecord, dict[str, object]]:
    """Evaluate all geometry filters and the cross-family separation rule.

    The caller supplies accepted cells and earlier geometry-passers of the
    current pass in attempt order. A generated-cell evaluation may omit the
    requested density.
    """
    canonical, voxel_hash, canonical_hash = canonicalize(grid)
    rho = float(np.mean(grid))
    sample_id = hashlib.sha256(f"{canonical_hash}|{family}".encode()).hexdigest()[:32]
    record = GeometryRecord(sample_id, canonical_hash, np.asarray(grid, dtype=np.uint8).copy(), rho)
    gates = base_geometry_gates(grid, rho if requested_density is None else requested_density)
    metrics = v4_metrics(grid)
    gates.update(metrics)
    gates["v4"] = bool(v4_pass(metrics, eps_open))
    gates["v5"] = True
    gates["voxel_sha256"] = voxel_hash
    gates["canonical_hash"] = canonical_hash
    gates["separated"] = True
    gates["blocker"] = None
    gates["raw_hamming"] = None
    gates["delta_nd"] = None
    # Invalid geometries never participate in separation. Reuse the proven
    # Phase 0 patch/Fourier bounds for valid cells, computing an exact metric
    # only for the first blocker. V5 has precedence over near duplicates.
    if all(gates[f"v{i}"] for i in (1, 2, 3, 4, 6)):
        candidates = [other for other in blockers if abs(rho - other.rho) <= tau]
        exact = next((other for other in candidates if other.canonical_hash == canonical_hash), None)
        if exact is not None:
            gates.update(v5=False, separated=False, blocker=exact.sample_id,
                         raw_hamming=float(np.mean(grid != exact.grid)), delta_nd=0.0)
        elif candidates:
            prepared = SeparationIndex.prepare(canonical, exact_only=True)
            index = SeparationIndex(grid.shape[0], tau)
            for other in candidates:
                anchor = other.separation_anchor
                index.by_density_bin = {index._bin(other.rho): [anchor]}
                separated, _ = index.separated(prepared, 0, rho, canonical_hash)
                if not separated:
                    gates.update(separated=False, blocker=other.sample_id,
                                 raw_hamming=float(np.mean(grid != other.grid)),
                                 delta_nd=delta_nd(canonical, other.grid))
                    break
    gates["geometry_pass"] = all(gates[f"v{i}"] for i in range(1, 7))
    return record, gates
