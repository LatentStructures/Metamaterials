"""Periodic geometry-only acceptance checks for the approved v1.2 dataset."""
from __future__ import annotations

from itertools import combinations, product
from math import gcd

import numpy as np
from scipy import ndimage

_AXES = (0, 1, 2)
_OFFSETS_26 = tuple(o for o in product((-1, 0, 1), repeat=3) if o != (0, 0, 0))
_OFFSETS_26_HALF = tuple(o for o in _OFFSETS_26 if next(v for v in o if v) > 0)
_OFFSETS_6 = tuple(o for o in _OFFSETS_26 if sum(abs(v) for v in o) == 1)
_OFFSETS_6_HALF = tuple(o for o in _OFFSETS_6 if next(v for v in o if v) > 0)
_UNIT_CYCLES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


class _WeightedDisjointSet:
    """Union-find with integer cell-offset potentials on periodic edges."""

    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int32)
        self.rank = np.zeros(size, dtype=np.uint8)
        self.weight = np.zeros((size, 3), dtype=np.int64)

    def find(self, item: int) -> tuple[int, tuple[int, int, int]]:
        parent = int(self.parent[item])
        if parent == item:
            return item, (0, 0, 0)
        root, parent_offset = self.find(parent)
        self.weight[item] += np.asarray(parent_offset, dtype=np.int64)
        self.parent[item] = root
        return root, tuple(int(x) for x in self.weight[item])

    def add_edge(self, left: int, right: int,
                 offset: tuple[int, int, int]
                 ) -> tuple[int, int, int] | None:
        root_l, pot_l = self.find(left)
        root_r, pot_r = self.find(right)
        relation = tuple(pot_l[i] + offset[i] - pot_r[i] for i in range(3))
        if root_l == root_r:
            return relation if any(relation) else None
        if self.rank[root_l] >= self.rank[root_r]:
            self.parent[root_r] = root_l
            self.weight[root_r] = np.asarray(relation, dtype=np.int64)
            if self.rank[root_l] == self.rank[root_r]:
                self.rank[root_l] += 1
        else:
            self.parent[root_l] = root_r
            self.weight[root_l] = -np.asarray(relation, dtype=np.int64)
        return None


def _finite_labels(occ: np.ndarray, connectivity: int
                   ) -> tuple[np.ndarray, int, np.ndarray]:
    """Label non-periodic components once for reuse by torus routines."""
    structure = ndimage.generate_binary_structure(3, 1 if connectivity == 6 else 3)
    labels, n_labels = ndimage.label(occ, structure=structure)
    return labels, n_labels, structure


def periodic_component_labels(mask: np.ndarray, connectivity: int,
                              finite: tuple[np.ndarray, int] | None = None
                              ) -> tuple[np.ndarray, int]:
    """Label components on the 3-torus with 6- or 26-neighbour adjacency."""
    occ = np.asarray(mask, dtype=bool)
    if occ.ndim != 3 or len(set(occ.shape)) != 1:
        raise ValueError("mask must be a cubic 3-D array")
    if connectivity not in (6, 26):
        raise ValueError("connectivity must be 6 or 26")
    if finite is None:
        finite = _finite_labels(occ, connectivity)[:2]
    labels, n_labels = finite
    if n_labels == 0:
        return np.zeros(occ.shape, dtype=np.int32), 0
    parent = np.arange(n_labels + 1, dtype=np.int32)

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = int(parent[root])
        while parent[x] != x:
            nxt = int(parent[x])
            parent[x] = root
            x = nxt
        return root

    offsets = _OFFSETS_6_HALF if connectivity == 6 else _OFFSETS_26_HALF
    for offset in offsets:
        shifted = np.roll(labels, offset, axis=_AXES)
        wrap = np.zeros(occ.shape, dtype=bool)
        for axis, direction in enumerate(offset):
            if direction:
                boundary = 0 if direction > 0 else -1
                sl = [slice(None)] * 3
                sl[axis] = boundary
                wrap[tuple(sl)] = True
        overlap = wrap & occ & (shifted > 0) & (labels != shifted)
        if not overlap.any():
            continue
        # Pack the label pair into one int64 and unique on the flat array.
        # ``np.unique(..., axis=0)`` row-sorts a structured array and showed up
        # as a top cost; the packed form has the same lexicographic order with a
        # much cheaper 1-D sort.
        stride = n_labels + 1
        packed_pairs = np.unique(labels[overlap].astype(np.int64) * stride
                                 + shifted[overlap])
        for packed in packed_pairs:
            left, right = int(packed // stride), int(packed % stride)
            a, b = find(left), find(right)
            if a != b:
                parent[a] = b
    roots = np.zeros(n_labels + 1, dtype=np.int32)
    for label in range(1, n_labels + 1):
        roots[label] = find(label)
    merged = roots[labels]
    ids = np.unique(merged[occ])
    remap = np.zeros(n_labels + 1, dtype=np.int32)
    remap[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return remap[merged], len(ids)


def winding_translations(mask: np.ndarray, connectivity: int = 26,
                         component_labels: np.ndarray | None = None,
                         n_components: int | None = None,
                         finite: tuple[np.ndarray, int] | None = None
                         ) -> dict[int, set[tuple[int, int, int]]]:
    """Find integer cycle vectors using weighted unions across periodic edges.

    Nonperiodic connected components are unioned with their cell-offset
    relation. Edges that close a cycle emit an integer translation generator.
    This avoids labeling a 3x3x3 tiled volume for every phase and preserves
    multi-cell generators that a fixed finite cover can miss.
    """
    occ = np.asarray(mask, dtype=bool)
    if connectivity not in (6, 26):
        raise ValueError("connectivity must be 6 or 26")
    if finite is None:
        finite = _finite_labels(occ, connectivity)[:2]
    finite_labels, n_finite = finite
    if component_labels is None or n_components is None:
        component_labels, n_components = periodic_component_labels(
            occ, connectivity, finite=finite)
    component_labels = np.asarray(component_labels)
    if not n_components:
        return {}
    r = occ.shape[0]
    result = {component: set() for component in range(1, n_components + 1)}
    if n_finite == 0:
        return result

    flat_finite = finite_labels.ravel()
    _, first_indices = np.unique(flat_finite, return_index=True)
    finite_to_periodic = np.zeros(n_finite + 1, dtype=np.int32)
    finite_to_periodic[flat_finite[first_indices]] = component_labels.ravel()[first_indices]
    dsu = _WeightedDisjointSet(n_finite + 1)
    cycle_sources: list[tuple[int, tuple[int, int, int]]] = []
    offsets = _OFFSETS_6_HALF if connectivity == 6 else _OFFSETS_26_HALF

    for offset in offsets:
        neighbor = np.roll(finite_labels, tuple(-x for x in offset), axis=_AXES)
        wrap = np.zeros(occ.shape, dtype=bool)
        boundary_axes: list[tuple[int, int]] = []
        for axis, direction in enumerate(offset):
            if direction:
                boundary = -1 if direction > 0 else 0
                sl = [slice(None)] * 3
                sl[axis] = boundary
                wrap[tuple(sl)] = True
                boundary_axes.append((axis, direction))
        active = wrap & (finite_labels > 0) & (neighbor > 0)
        if not active.any():
            continue
        coordinates = np.nonzero(active)
        left_labels = finite_labels[active].astype(np.int64)
        right_labels = neighbor[active].astype(np.int64)
        # Pack (left, right, offset) into one int64 and unique on the flat
        # array. ``np.unique(..., axis=0)`` row-sorts a structured array and
        # dominated the V6/V4 profile; the packed form has the same
        # lexicographic order with a much cheaper 1-D sort.
        stride = n_finite + 1
        # Encoded shift 0 is 1 per axis, so start from the all-zero offset.
        offset_code = np.full(len(left_labels), 13, dtype=np.int64)
        for axis, direction in boundary_axes:
            boundary = r - 1 if direction > 0 else 0
            weight = 9 // (3 ** axis)
            offset_code += np.where(
                coordinates[axis] == boundary, direction, 0) * weight
        packed_edges = (left_labels * stride + right_labels) * 27 + offset_code
        for packed in np.unique(packed_edges):
            offset = int(packed % 27)
            left_right = int(packed // 27)
            left = left_right // stride
            right = left_right % stride
            shift = (offset // 9 - 1, (offset // 3) % 3 - 1, offset % 3 - 1)
            cycle = dsu.add_edge(left, right, shift)
            if cycle is not None:
                cycle_sources.append((left, cycle))

    for source, cycle in cycle_sources:
        root, _ = dsu.find(source)
        component = int(finite_to_periodic[source])
        if component and root >= 0 and any(cycle):
            result[component].add(cycle)
    return result


def full_integer_lattice(vectors: set[tuple[int, int, int]]) -> bool:
    """Whether cycle generators span all of Z^3 (gcd of 3-minors is one)."""
    nonzero = sorted({tuple(int(x) for x in vector)
                      for vector in vectors if any(vector)})
    if len(nonzero) < 3:
        return False
    divisor = 0
    for first, second, third in combinations(nonzero, 3):
        determinant = (
            first[0] * (second[1] * third[2] - second[2] * third[1])
            - first[1] * (second[0] * third[2] - second[2] * third[0])
            + first[2] * (second[0] * third[1] - second[1] * third[0])
        )
        divisor = gcd(divisor, abs(determinant))
        if divisor == 1:
            return True
    return False


def pinch_count(mask: np.ndarray) -> int:
    """Count 2x2x1 checkerboards and opposite-corner 2x2x2 pinch motifs."""
    occ = np.asarray(mask, dtype=bool)
    checks = 0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        a = occ
        b = np.roll(occ, -1, axis=i)
        c = np.roll(occ, -1, axis=j)
        d = np.roll(b, -1, axis=j)
        checks += int(np.count_nonzero((a == d) & (b == c) & (a != b)))

    corners = [tuple(v) for v in product((0, 1), repeat=3)]
    opposite_pairs = []
    seen: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
    for corner in corners:
        opposite = tuple(1 - v for v in corner)
        pair = tuple(sorted((corner, opposite)))
        if pair not in seen:
            seen.add(pair)
            opposite_pairs.append(pair)
    values = [np.roll(occ, tuple(-v for v in corner), axis=_AXES) for corner in corners]
    total = np.add.reduce(values)
    opposite = np.zeros(occ.shape, dtype=bool)
    for a, b in opposite_pairs:
        opposite |= values[corners.index(a)] & values[corners.index(b)]
    solid_pinch = (total == 2) & opposite
    void_opposite = np.zeros(occ.shape, dtype=bool)
    for a, b in opposite_pairs:
        void_opposite |= (~values[corners.index(a)]) & (~values[corners.index(b)])
    void_pinch = (total == 6) & void_opposite
    return checks + int(np.count_nonzero(solid_pinch | void_pinch))


def base_geometry_gates(mask: np.ndarray, requested_density: float
                        ) -> dict[str, object]:
    """Evaluate V1, V2, V3 and V6; V4/V5 are handled by the probe driver."""
    occ = np.asarray(mask, dtype=bool)
    rho = float(np.mean(occ, dtype=np.float64))
    v1 = 0.09 <= rho <= 0.61 and abs(rho - requested_density) <= 0.01
    solid26_finite = _finite_labels(occ, 26)[:2]
    solid26, n26 = periodic_component_labels(occ, 26, finite=solid26_finite)
    cycles26 = winding_translations(occ, 26, solid26, n26, finite=solid26_finite)
    v2 = n26 == 1 and full_integer_lattice(cycles26.get(1, set()))
    void = ~occ
    void6_finite = _finite_labels(void, 6)[:2]
    void_labels, n_void = periodic_component_labels(void, 6, finite=void6_finite)
    void_cycles = winding_translations(void, 6, void_labels, n_void,
                                       finite=void6_finite)
    v3 = all(void_cycles.get(component, set()) for component in range(1, n_void + 1))
    solid6_finite = _finite_labels(occ, 6)[:2]
    solid6, n6 = periodic_component_labels(occ, 6, finite=solid6_finite)
    cycles6 = winding_translations(occ, 6, solid6, n6, finite=solid6_finite)
    pinches = pinch_count(occ)
    v6 = n6 == 1 and full_integer_lattice(cycles6.get(1, set())) and pinches == 0
    return {
        "rho": rho,
        "v1": bool(v1),
        "v2": bool(v2),
        "v3": bool(v3),
        "v6": bool(v6),
        "n_solid26": n26,
        "n_solid6": n6,
        "n_void6": n_void,
        "solid26_cycles": sorted(cycles26.get(1, set())),
        "solid6_cycles": sorted(cycles6.get(1, set())),
        "void_cycle_counts": [len(void_cycles.get(i, set())) for i in range(1, n_void + 1)],
        "pinch_count": pinches,
    }


_V4_BALL = np.fromfunction(
    lambda i, j, k: ((i - 1) ** 2 + (j - 1) ** 2 + (k - 1) ** 2) <= 2,
    (3, 3, 3), dtype=int,
).astype(bool)


def v4_metrics(mask: np.ndarray) -> dict[str, object]:
    """Compute periodic B19 opening loss and opened-solid V2 topology once."""
    occ = np.asarray(mask, dtype=bool)
    pad = 2
    sl = tuple(slice(pad, -pad) for _ in range(3))
    out: dict[str, object] = {}
    for label, phase in (("solid", occ), ("void", ~occ)):
        padded = np.pad(phase, pad, mode="wrap")
        opened = ndimage.binary_opening(padded, structure=_V4_BALL)[sl]
        denom = int(np.count_nonzero(phase))
        removed = int(denom - np.count_nonzero(opened))
        out[f"{label}_removed_fraction"] = removed / denom if denom else 1.0
        if label == "solid":
            finite = _finite_labels(opened, 26)[:2]
            comps, n = periodic_component_labels(opened, 26, finite=finite)
            cycles = winding_translations(opened, 26, comps, n,
                                          finite=finite) if n else {}
            out["opened_solid_v2"] = bool(
                n == 1 and full_integer_lattice(cycles.get(1, set())))
    return out


def v4_pass(metrics: dict[str, object], eps_open: float) -> bool:
    return bool(
        float(metrics["solid_removed_fraction"]) <= eps_open
        and float(metrics["void_removed_fraction"]) <= eps_open
        and metrics["opened_solid_v2"]
    )

