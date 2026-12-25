"""Parallel 64³ numerical smoke fixtures for the local pre-release workflow."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

from src.data.golden_production import implementation_digest
from src.fea.golden_benchmarks import (
    solid_cube_report,
    symmetry_actions,
    symmetry_fixture,
)
from src.fea.golden_properties import tensor_errors
from src.validation.golden_labels import cubic_residuals


def solve_fixture(family: str, config: dict) -> dict:
    from src.fea.golden_hex8 import homogenize_hex8

    started = time.monotonic()
    resolution = config['resolution']
    bench = config['benchmarks']
    material = config['base_material']
    solver = config['solver']
    cube = family == 'solid_cube'
    if cube:
        grid = np.ones((resolution,) * 3, dtype=np.uint8)
        actions = []
    else:
        grid = symmetry_fixture(family, resolution=resolution, density=bench['symmetry_density'],
                                seed=config['master_seed'])
        actions = symmetry_actions(grid, translated=family in ('gyroid', 'diamond_nodal'))
    result = homogenize_hex8(grid, **material, relative_tolerance=solver['relative_tolerance'],
                             max_iterations=solver['max_iterations'],
                             near_tolerance_factor=solver['near_tolerance_factor'],
                             homogeneous_benchmark=cube)
    if result.stiffness is None:
        checks = {'passed': False, 'reason': 'solver failure'}
    elif cube:
        checks = solid_cube_report(result.stiffness, **material, tolerance=bench['cube_tolerance'])
    else:
        try:
            tensor_errors(result.stiffness, result.stiffness)
            residuals = cubic_residuals(result.stiffness)
            checks = {'passed': max(residuals.values()) <= bench['cubic_tolerance'],
                      'residuals': residuals, 'affine_actions': len(actions)}
        except ValueError as exc:
            checks = {'passed': False, 'reason': str(exc)}
    record = asdict(result)
    record.pop('stiffness')
    return {'family': family, 'checks': checks, 'solver': record, 'worker_pid': os.getpid(),
            'wall_seconds': time.monotonic() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/golden_local_smoke.yaml'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config.get('local_smoke') is not True or config.get('pre_release') is not True or config['resolution'] != 64:
        raise ValueError('requires the 64³ local smoke configuration')
    if args.output.exists():
        raise FileExistsError(args.output)
    solver = config['solver']
    threads = str(solver['threads_per_worker'])
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = threads
    families = ['solid_cube', *config['families']]
    started = time.monotonic()
    identity = implementation_digest()
    results = {}
    with ProcessPoolExecutor(max_workers=solver['workers'], mp_context=get_context('spawn')) as pool:
        futures = {pool.submit(solve_fixture, family, config): family for family in families}
        for future in as_completed(futures):
            row = future.result()
            family = futures[future]
            results[family] = row
            print(f'{family}: {"PASS" if row["checks"]["passed"] else "FAIL"} '
                  f'({row["wall_seconds"]:.2f} s, worker {row["worker_pid"]})', flush=True)
    report = {'purpose': 'local numerical smoke test', 'release_eligible': False, 'config': config,
              'implementation_sha256': identity, 'wall_seconds': time.monotonic() - started,
              'workers': solver['workers'], 'threads_per_worker': solver['threads_per_worker'],
              'passed': all(row['checks']['passed'] for row in results.values()),
              'fixtures': [results[family] for family in families]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
