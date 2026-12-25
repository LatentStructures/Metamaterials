"""Explicit Phase 1 solver qualification entry point.

Invoke individual suites only when authorised. The draft config has no
production-frozen pilot values.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

from src.data.golden_production import generate, implementation_digest
from src.fea.golden_benchmarks import (
    compare_solvers,
    laminate_reference_report,
    refinement_report,
    scaling_report,
    solid_cube_report,
    symmetry_actions,
    symmetry_report,
)
from src.fea.golden_fft import homogenize_fft
from src.fea.golden_hex8 import homogenize_hex8
from src.fea.golden_properties import kelvin_matrix
from src.fea.golden_reference_hex8 import reference_hex8
from src.geometry.golden_similarity import canonicalize
from src.validation.golden_labels import cubic_residuals


def run_scaling_family(task: tuple[str, dict]) -> tuple[dict, list]:
    family, config = task
    solver = config['solver']
    bench = config['benchmarks']
    log = []

    def solve(grid):
        result = homogenize_hex8(grid, **config['base_material'],
            relative_tolerance=solver['relative_tolerance'], max_iterations=solver['max_iterations'],
            near_tolerance_factor=solver['near_tolerance_factor'])
        record = asdict(result)
        record.pop('stiffness')
        log.append({'solver': 'hex8', 'family': family, **record})
        return result.stiffness

    return scaling_report(resolution=config['resolution'], densities=bench['scaling_densities'],
        seed=config['master_seed'], solve=solve, bcc_exponent_tolerance=bench['bcc_exponent_tolerance'],
        analytic_relative_tolerance=bench['scaling_analytic_relative_tolerance'], families=(family,)), log


def run_laminate_axis(task: tuple[int, dict]) -> tuple[dict, dict]:
    axis, config = task
    resolution = config['resolution']
    settings = config['benchmarks']['laminate']
    material = config['base_material']
    solver = config['solver']
    scales = np.full((resolution,) * 3, settings['phase_scale'])
    layers = round(resolution * settings['fraction'])
    if not 0 < layers < resolution:
        raise ValueError('laminate needs both phases')
    indices = [slice(None)] * 3
    indices[axis] = slice(0, layers)
    scales[tuple(indices)] = 1.0
    result = homogenize_hex8(np.ones_like(scales, dtype=np.uint8), **material,
        relative_tolerance=solver['relative_tolerance'], max_iterations=solver['max_iterations'],
        near_tolerance_factor=solver['near_tolerance_factor'], benchmark_material_scale=scales)
    report = (laminate_reference_report(result.stiffness, **material, phase_scale=settings['phase_scale'],
        fraction=layers / resolution, axis=axis, tolerance=settings['tolerance'])
        if result.stiffness is not None else {'passed': False, 'reason': 'solver failure'})
    log = asdict(result)
    log.pop('stiffness')
    return report, log


def run_cross_check_cell(task: tuple[tuple, dict]) -> tuple[dict, list]:
    cell, config = task
    material, solver, cross = config['base_material'], config['solver'], config['cross_check']
    method = cross.get('method', 'forward_difference_fft')
    solve_log = []

    def solve(grid):
        result = homogenize_hex8(grid, **material, relative_tolerance=solver['relative_tolerance'],
            max_iterations=solver['max_iterations'], near_tolerance_factor=solver['near_tolerance_factor'])
        record = asdict(result)
        record.pop('stiffness')
        solve_log.append({'solver': 'hex8', **record})
        return result.stiffness

    def solve_independent(grid: np.ndarray, void_ratio: float) -> np.ndarray | None:
        if method == "solid_hex8":
            started = time.monotonic()
            try:
                C, residuals = reference_hex8(grid, **material, void_ratio=void_ratio,
                    relative_tolerance=cross["relative_tolerance"], max_iterations=cross["max_iterations"])
            except RuntimeError as exc:
                solve_log.append({"solver": "independent_hex8", "void_ratio": void_ratio,
                                  "status": "failed", "reason": str(exc)})
                return None
            solve_log.append({"solver": "independent_hex8", "void_ratio": void_ratio,
                              "residuals": residuals, "elapsed_seconds": time.monotonic() - started})
            return C
        result = homogenize_fft(grid, **material, void_ratio=void_ratio,
            relative_tolerance=cross["relative_tolerance"], max_iterations=cross["max_iterations"])
        record = asdict(result)
        record.pop("stiffness")
        solve_log.append({"solver": "fft", "void_ratio": void_ratio, **record})
        return result.stiffness

    report = compare_solvers([cell], solve_hex8=solve, solve_fft=solve_independent,
        families=[cell[1]], minimum_cells=1, void_ratio=cross['void_ratio'],
        sensitivity_ratio=cross['sensitivity_void_ratio'],
        tolerance=cross['same_discretisation_error'] if method == 'solid_hex8' else cross['different_discretisation_error'],
        solve_solid_reference=(lambda grid: solve_independent(grid, 0.0)) if method == 'solid_hex8' else None)
    for record in solve_log:
        record['sample_id'] = cell[0]
    return report, solve_log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/golden_phase1.yaml"))
    parser.add_argument("--suite", required=True, choices=(
        "cube", "laminate", "symmetry", "scaling", "cross-check", "refinement"))
    parser.add_argument("--cells", type=Path, help="JSON list of sample_id, family, grid (NPY path)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = yaml.safe_load(args.config.read_text())
    source_hash = implementation_digest()
    resolution = config["resolution"]
    material = config["base_material"]
    solver = config["solver"]
    threads = solver.get("threads_per_worker")
    if threads is not None and any(os.environ.get(key) != str(threads) for key in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("start qualification with configured OMP, OpenBLAS and MKL thread counts")
    bench = config["benchmarks"]
    cross = config["cross_check"]
    method = cross.get("method", "forward_difference_fft")
    if method not in {"solid_hex8", "forward_difference_fft"}:
        raise ValueError("unknown independent comparison method")
    solve_log = []
    cell_evidence = []

    def solve(grid: np.ndarray, *, cube: bool = False) -> np.ndarray | None:
        result = homogenize_hex8(
            grid, **material, relative_tolerance=solver["relative_tolerance"],
            max_iterations=solver["max_iterations"],
            near_tolerance_factor=solver["near_tolerance_factor"],
            homogeneous_benchmark=cube,
        )
        record = asdict(result)
        record.pop("stiffness")
        solve_log.append({"solver": "hex8", **record})
        return result.stiffness


    if args.suite == "cube":
        C = solve(np.ones((resolution,) * 3, dtype=np.uint8), cube=True)
        report = (solid_cube_report(C, **material, tolerance=bench["cube_tolerance"])
                  if C is not None else {"passed": False, "reason": "solver failure"})
    elif args.suite == "laminate":
        tasks = [(axis, config) for axis in (0, 1)]
        if (solver.get('workers') or 1) > 1:
            with ProcessPoolExecutor(max_workers=min(2, solver['workers']), mp_context=get_context('spawn')) as pool:
                results = list(pool.map(run_laminate_axis, tasks))
        else:
            results = [run_laminate_axis(task) for task in tasks]
        report = {"axes": {axis: item[0] for axis, item in zip(('x', 'y'), results, strict=True)},
                  "passed": all(item[0]['passed'] for item in results)}
        if report['passed']:
            permutation = [1, 0, 2, 4, 3, 5]
            x = np.asarray(results[0][0]['computed'])[np.ix_(permutation, permutation)]
            y = np.asarray(results[1][0]['computed'])
            rotation_error = float(np.linalg.norm(kelvin_matrix(x) - kelvin_matrix(y)) / np.linalg.norm(kelvin_matrix(x)))
            report['rotation_error'] = rotation_error
            report['passed'] = rotation_error <= bench['laminate']['tolerance']
        solve_log.extend(item[1] for item in results)
    elif args.suite == "symmetry":
        report = symmetry_report(
            resolution=resolution, density=bench["symmetry_density"],
            seed=config["master_seed"], tolerance=bench["cubic_tolerance"], solve=solve,
        )
        if "sym_random_field" in (config.get("families") or []):
            # Use a generated random-field fixture with its recorded affine
            # shift group, instead of assuming geometry symmetry.
            _, grid, _ = generate(config, "sym_random_field", 4, 0)
            actions = symmetry_actions(grid, translated=True,
                allowed_shifts=config["random_field"]["translations"])
            C = solve(grid)
            residuals = cubic_residuals(C) if C is not None else None
            passed = residuals is not None and max(residuals.values()) <= bench["cubic_tolerance"]
            report["families"]["sym_random_field"] = {"actions": actions, "residuals": residuals, "passed": passed}
            report["passed"] = report["passed"] and passed
    elif args.suite == "scaling":
        tasks = [(family, config) for family in ('cubic_strut', 'bcc_strut', 'octet_truss')]
        report = {}
        if (solver.get('workers') or 1) > 1:
            with ProcessPoolExecutor(max_workers=solver['workers'], mp_context=get_context('spawn')) as pool:
                for family_report, log in pool.map(run_scaling_family, tasks):
                    report.update(family_report)
                    solve_log.extend(log)
        else:
            for task in tasks:
                family_report, log = run_scaling_family(task)
                report.update(family_report)
                solve_log.extend(log)
    else:
        if args.cells is None:
            parser.error("--cells is required for cross-check and refinement")
        cells = []
        for row in json.loads(args.cells.read_text()):
            grid = np.load(args.cells.parent / row["grid"], allow_pickle=False)
            if grid.shape != (resolution,) * 3:
                raise ValueError("pilot grids must match the configured resolution")
            _, raw_hash, canonical_hash = canonicalize(grid)
            if (row["canonical_hash"], row["voxel_sha256"]) != (canonical_hash, raw_hash):
                raise ValueError("benchmark grid identity mismatch")
            cell_evidence.append({key: row[key] for key in
                                  ("sample_id", "family", "canonical_hash", "voxel_sha256")})
            cells.append((row["sample_id"], row["family"], grid))
        if args.suite == "cross-check":
            if len(cells) < cross['minimum_cells'] or len({cell[0] for cell in cells}) != len(cells):
                raise ValueError('cross-check requires distinct cells and configured sample minimum')
            tasks = [(cell, config) for cell in cells]
            if (solver.get('workers') or 1) > 1:
                with ProcessPoolExecutor(max_workers=min(len(tasks), solver['workers']), mp_context=get_context('spawn')) as pool:
                    results = list(pool.map(run_cross_check_cell, tasks))
            else:
                results = [run_cross_check_cell(task) for task in tasks]
            report = results[0][0] | {'passed': all(item[0]['passed'] for item in results),
                                     'cells': [row for item, _ in results for row in item['cells']]}
            solve_log.extend(record for _, log in results for record in log)
        else:
            report = refinement_report(
                [(key, grid) for key, _, grid in cells], solve=solve,
                minimum_cells=bench["refinement_cells"],
                warning_threshold=bench["refinement_warning"],
                hs_clamp=tuple(config["hs_slack_clamp"]),
            )
    if source_hash != implementation_digest():
        raise RuntimeError("implementation changed during benchmark campaign")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump({"suite": args.suite, "config": config, "report": report,
                   "solver_runs": solve_log, "cells": cell_evidence,
                   "implementation_sha256": source_hash},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
