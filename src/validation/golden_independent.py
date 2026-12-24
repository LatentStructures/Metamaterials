"""Independent periodic graph and morphology checks for sampled release audits."""
from __future__ import annotations

from collections import deque
from itertools import combinations, product
from math import gcd

import numpy as np


def components(mask: np.ndarray, connectivity: int) -> list[set[tuple[int, int, int]]]:
    """Traverse the wrapped voxel graph, tracking lifted lattice coordinates."""
    size = mask.shape[0]
    offsets = [d for d in product((-1, 0, 1), repeat=3) if any(d)
               and (connectivity == 26 or sum(map(abs, d)) == 1)]
    seen = {}
    result = []
    for raw in np.argwhere(mask):
        start = tuple(map(int, raw))
        if start in seen:
            continue
        seen[start] = start
        queue = deque([start])
        cycles = set()
        while queue:
            node = queue.popleft()
            lifted = seen[node]
            for offset in offsets:
                neighbour = tuple((v + d) % size for v, d in zip(node, offset, strict=True))
                if not mask[neighbour]:
                    continue
                position = tuple(v + d for v, d in zip(lifted, offset, strict=True))
                if neighbour not in seen:
                    seen[neighbour] = position
                    queue.append(neighbour)
                else:
                    cycle = tuple((a - b) // size for a, b in zip(position, seen[neighbour], strict=True))
                    if any(cycle):
                        cycles.add(cycle)
        result.append(cycles)
    return result


def spans_lattice(cycles: set[tuple[int, int, int]]) -> bool:
    determinant_gcd = 0
    for a, b, c in combinations(cycles, 3):
        det = (a[0] * (b[1] * c[2] - b[2] * c[1])
               - a[1] * (b[0] * c[2] - b[2] * c[0])
               + a[2] * (b[0] * c[1] - b[1] * c[0]))
        determinant_gcd = gcd(determinant_gcd, abs(det))
        if determinant_gcd == 1:
            return True
    return False


def opening(mask: np.ndarray) -> np.ndarray:
    offsets = [d for d in product((-1, 0, 1), repeat=3) if sum(v*v for v in d) <= 2]
    eroded = np.logical_and.reduce([np.roll(mask, d, axis=(0, 1, 2)) for d in offsets])
    return np.logical_or.reduce([np.roll(eroded, d, axis=(0, 1, 2)) for d in offsets])


def has_pinch(mask: np.ndarray) -> bool:
    for axes in combinations(range(3), 2):
        a, b = axes
        code = (mask.astype(np.uint8) + 2*np.roll(mask, -1, a)
                + 4*np.roll(mask, -1, b) + 8*np.roll(mask, (-1, -1), axes))
        if np.isin(code, (6, 9)).any():
            return True
    corners = list(product((0, 1), repeat=3))
    code = sum((np.roll(mask, tuple(-v for v in d), (0, 1, 2)).astype(np.uint8) << i)
               for i, d in enumerate(corners))
    motifs = [(1 << i) | (1 << (7-i)) for i in range(4)]
    return bool(np.isin(code, motifs + [255 ^ m for m in motifs]).any())


def independent_gates(grid: np.ndarray, requested: float, eps_open: float) -> dict[str, bool]:
    mask = np.asarray(grid, dtype=bool)
    rho = float(mask.mean())
    solid26 = components(mask, 26)
    solid6 = components(mask, 6)
    void6 = components(~mask, 6)
    opened_solid = opening(mask)
    opened_void = opening(~mask)
    opened_components = components(opened_solid, 26)
    solid_count = int(mask.sum())
    void_count = mask.size - solid_count
    solid_loss = (solid_count - int(opened_solid.sum())) / solid_count if solid_count else 1.0
    void_loss = (void_count - int(opened_void.sum())) / void_count if void_count else 1.0
    return {'v1': 0.09 <= rho <= 0.61 and abs(rho-requested) <= 0.01,
            'v2': len(solid26) == 1 and spans_lattice(solid26[0]),
            'v3': all(bool(cycles) for cycles in void6),
            'v4': bool(max(solid_loss, void_loss) <= eps_open and len(opened_components) == 1
                       and spans_lattice(opened_components[0])),
            'v6': len(solid6) == 1 and spans_lattice(solid6[0]) and not has_pinch(mask)}
