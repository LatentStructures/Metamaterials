"""Independent periodic hex8 assembly for diagnosing solver discrepancies.

This reference uses explicit trilinear shape functions, Gauss quadrature
and periodic integer node indices. Positive void contrast enables an
FFT-preconditioned, fully integrated reference for diagnosing interface errors.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context

import numpy as np
from scipy import fft, sparse
from scipy.sparse.linalg import LinearOperator, cg

from src.fea.property_extraction import voigt_isotropic
from src.voigt import VOIGT_PAIRS


def reference_hex8(grid: np.ndarray, *, E: float, nu: float,
                   relative_tolerance: float, max_iterations: int,
                   void_ratio: float = 0.0) -> tuple[np.ndarray, list[float]]:
    grid = np.asarray(grid)
    if grid.ndim != 3 or len(set(grid.shape)) != 1 or not grid.any() or not np.isin(grid, (0, 1)).all():
        raise ValueError('expected nonempty cubic binary grid')
    if not 0 <= void_ratio <= 1:
        raise ValueError('void contrast must lie in [0, 1]')
    n = grid.shape[0]
    corners = np.array(list(product((0, 1), repeat=3)))
    signs = 2 * corners - 1
    material = voigt_isotropic(E, nu)
    ke = np.zeros((24, 24))
    coupling = np.zeros((24, 6))
    for point in product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3):
        factors = (1 + signs * point) / 2
        gradient = np.column_stack([n * signs[:, axis] * np.prod(factors[:, [i for i in range(3) if i != axis]], axis=1)
                                    for axis in range(3)])
        B = np.zeros((6, 24))
        for row, (i, j) in enumerate(VOIGT_PAIRS):
            B[row, i::3] = gradient[:, j]
            if i != j:
                B[row, j::3] = gradient[:, i]
        weight = 1 / (8 * n**3)
        ke += weight * B.T @ material @ B
        coupling += weight * B.T @ material
    contrast = np.where(grid, 1.0, void_ratio)
    occupied = np.argwhere(contrast > 0)
    weights = contrast[tuple(occupied.T)]
    coordinates = (occupied[:, None, :] + corners) % n
    indices = np.ravel_multi_index(coordinates.reshape(-1, 3).T, grid.shape)
    nodes, inverse = np.unique(indices, return_inverse=True)
    dofs = (3 * inverse.reshape(-1, 8, 1) + np.arange(3)).reshape(-1, 24)
    size = 3 * len(nodes)
    matrix = sparse.csr_matrix((size, size))
    rhs = np.zeros((size, 6))
    for start in range(0, len(dofs), 4096):
        block = dofs[start:start + 4096]
        row = np.broadcast_to(block[:, :, None], (len(block), 24, 24)).ravel()
        col = np.broadcast_to(block[:, None, :], (len(block), 24, 24)).ravel()
        weight = weights[start:start + len(block)]
        values = (weight[:, None, None] * ke).ravel()
        matrix += sparse.coo_matrix((values, (row, col)), shape=(size, size)).tocsr()
        np.add.at(rhs, block, -weight[:, None, None] * coupling)
    if void_ratio > 0:
        # Full periodic grid, mean-zero gauge and FFT inverse Laplacian.
        # Unlike the forward-difference solver, this operator uses all eight
        # Gauss points of the trilinear element.
        rhs = (rhs.reshape(-1, 3, 6) - rhs.reshape(-1, 3, 6).mean(axis=0)).reshape(size, 6)
        frequencies = 4 * n**2 * np.sin(np.pi * fft.fftfreq(n))**2
        laplace = (frequencies[:, None, None] + frequencies[None, :, None]
                   + frequencies[None, None, :n // 2 + 1])
        inverse_laplace = np.zeros_like(laplace)
        np.divide(1, laplace, out=inverse_laplace, where=laplace > 0)

        def precondition(x):
            field = x.reshape(n, n, n, 3)
            spectrum = fft.rfftn(field, axes=(0, 1, 2))
            return fft.irfftn(spectrum * inverse_laplace[..., None], s=(n, n, n),
                              axes=(0, 1, 2)).ravel()

        preconditioner = LinearOperator(matrix.shape, matvec=precondition)
    else:
        # Fix one periodic vertex's three translations; strains are gauge invariant.
        matrix = matrix[3:, 3:]
        rhs = rhs[3:]
        diagonal = matrix.diagonal()
        preconditioner = LinearOperator(matrix.shape, matvec=lambda x: x / diagonal)
    C = contrast.mean() * material
    residuals = []
    for case in range(6):
        force = rhs[:, case]
        norm = np.linalg.norm(force)
        if norm <= np.finfo(float).eps * np.linalg.norm(ke) * n:
            residuals.append(0.0)
            continue
        solution, info = cg(matrix, force, rtol=relative_tolerance, atol=0,
                            maxiter=max_iterations, M=preconditioner)
        residual = float(np.linalg.norm(matrix @ solution - force) / norm)
        if info != 0 or residual > relative_tolerance:
            raise RuntimeError(f'independent hex8 case {case} failed: residual {residual}')
        residuals.append(residual)
        C[:, case] -= rhs.T @ solution
    return C, residuals


def compare_saved_cell(task: tuple) -> dict:
    import time
    from dataclasses import asdict

    from src.fea.golden_properties import tensor_errors
    from src.geometry.golden_similarity import canonicalize

    row, root, config, void_ratio = task
    grid = np.load(root / row['grid'], allow_pickle=False)
    _, raw, canonical = canonicalize(grid)
    if (raw, canonical) != (row['geometry']['voxel_sha256'], row['geometry']['canonical_hash']):
        raise ValueError('reference grid identity mismatch')
    started = time.monotonic()
    C, residuals = reference_hex8(grid, **config['base_material'],
        relative_tolerance=config['cross_check']['relative_tolerance'],
        max_iterations=config['cross_check']['max_iterations'], void_ratio=void_ratio)
    errors = tensor_errors(C, np.asarray(row['solver']['stiffness']))
    return {'sample_id': row['sample_id'], 'family': row['family'], 'errors': asdict(errors),
            'max_invariant': errors.max_invariant, 'residuals': residuals,
            'elapsed_seconds': time.monotonic() - started}


def main() -> None:
    import argparse
    import json
    import os
    import time
    from pathlib import Path

    import yaml

    from src.data.golden_production import digest, implementation_digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-dir', type=Path, required=True)
    parser.add_argument('--samples', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--void-ratio', type=float, default=0.0)
    parser.add_argument('--config', type=Path, default=Path('configs/golden_local_smoke.yaml'))
    args = parser.parse_args()
    report = json.loads((args.pilot_dir / 'pilot.json').read_text())
    rows = {row['sample_id']: row for family in report['details'].values() for row in family['solves']
            if row['converged'] and row['cubic']}
    if args.output.exists() or len(set(args.samples)) != len(args.samples):
        raise ValueError('output must be new and sample IDs distinct')
    config = yaml.safe_load(args.config.read_text())
    threads = str(config['solver']['threads_per_worker'])
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = threads
    source_hash = implementation_digest()
    started = time.monotonic()
    tasks = [(rows[sample_id], args.pilot_dir, config, args.void_ratio) for sample_id in args.samples]
    with ProcessPoolExecutor(max_workers=config['solver']['workers'], mp_context=get_context('spawn')) as pool:
        results = []
        for result in pool.map(compare_saved_cell, tasks):
            results.append(result)
            print(f'{result["family"]} {result["sample_id"]}: max invariant {result["max_invariant"]:.3g}', flush=True)
    if source_hash != implementation_digest():
        raise RuntimeError('implementation changed during diagnostic')
    with args.output.open('x') as stream:
        json.dump({'purpose': 'same-discretisation diagnostic', 'qualification_eligible': False,
                   'void_ratio': args.void_ratio, 'implementation_sha256': source_hash,
                   'pilot_sha256': digest(args.pilot_dir / 'pilot.json'), 'config_sha256': digest(args.config),
                   'wall_seconds': time.monotonic() - started, 'cells': results}, stream, indent=2)



if __name__ == '__main__':
    main()
