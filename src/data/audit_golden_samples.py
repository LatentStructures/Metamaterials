"""Explicit sampled independent geometry, repeatability and solver cross-check audits."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from src.data.golden_production import generate, solve
from src.evaluation_golden import LabelledCell, held_out_targets, lookup_report
from src.fea.golden_benchmarks import independent_comparison
from src.fea.golden_properties import GoldenProperties, tensor_errors
from src.validation.golden_independent import independent_gates


def stored_rows(root: Path):
    manifest = pd.read_parquet(root / 'manifest.parquet').set_index('sample_id')
    for split in ('train', 'val', 'test'):
        with h5py.File(root / f'dataset_{split}.h5', 'r') as file:
            for i, sample_id in enumerate(file['sample_id'].asstr()[:]):
                yield sample_id, split, i, manifest.loc[sample_id]


def pick_rows(rows, count: int, seed: int, *, stratified: bool):
    if len(rows) < count:
        raise ValueError('not enough accepted rows')
    rng = np.random.default_rng(seed)
    randomized = [rows[i] for i in rng.permutation(len(rows))]
    if not stratified:
        return randomized[:count]
    groups = defaultdict(deque)
    for item in randomized:
        groups[item[3].family].append(item)
    picked = []
    while len(picked) < count:
        for family in sorted(groups):
            if groups[family]:
                picked.append(groups[family].popleft())
            if len(picked) == count:
                break
    return picked


def evaluation_lookup(root: Path, config: dict, rows) -> dict:
    """Run the actual held-out lookup pipeline with the stored split labels."""
    cells = {'train': [], 'test': []}
    for sample_id, split, index, row in rows:
        if split not in cells:
            continue
        with h5py.File(root / f'dataset_{split}.h5', 'r') as file:
            cells[split].append(LabelledCell(sample_id, row.family, int(row.density_bin),
                file['voxels'][index], file['stiffness_tensor'][index],
                GoldenProperties(**json.loads(row.properties))))
    targets, mean, std = held_out_targets(cells['train'], cells['test'],
        include_nu=config['include_nu'], hard_fraction=config['evaluation']['hard_fraction'])
    normal = json.loads((root / 'normalization.json').read_text())
    if not np.allclose(mean, normal['mean'], rtol=1e-9, atol=1e-12) or not np.allclose(std, normal['std'], rtol=1e-9, atol=1e-12):
        raise ValueError('held-out evaluation normalization differs from stored training statistics')
    return lookup_report(cells['train'], targets, replicates=config['evaluation']['bootstrap_replicates'],
        seed=config['master_seed'] + 5, leakage_relative_E=config['evaluation']['leakage_relative_E'],
        leakage_density=config['evaluation']['leakage_density'])


def run_audit(root: Path, config: dict, suite: str) -> dict:
    rows = list(stored_rows(root))
    count = {'geometry': int(np.ceil(0.05*len(rows))), 'repeatability': 100,
             'cross-check': 10, 'reproduction': 30, 'evaluation': 20}[suite]
    seed = config['master_seed'] + (2 if suite == 'geometry' else 4)
    if suite == 'evaluation':
        lookup = evaluation_lookup(root, config, rows)
        rows = [row for row in rows if row[1] == 'test']
    chosen = pick_rows(rows, count, seed, stratified=suite != 'geometry')
    results = []
    single = config | {'solver': config['solver'] | {'workers': 1, 'threads_per_worker': 1}}
    for selection_index, (sample_id, split, index, row) in enumerate(chosen):
        with h5py.File(root / f'dataset_{split}.h5', 'r') as file:
            grid, reference = file['voxels'][index], file['stiffness_tensor'][index]
        recipe = json.loads(row.parameter_json)
        result = {'sample_id': sample_id, 'family': row.family, 'passed': False}
        if suite == 'reproduction':
            result['batch'] = selection_index // 10 + 1
        if suite == 'geometry':
            gates = independent_gates(grid, recipe['target_density'], config['eps_open'])
            result.update({'checks': gates, 'passed': all(gates.values())})
        else:
            if suite == 'cross-check':
                cross = config['cross_check']
                if cross.get('method') == 'solid_hex8':
                    from src.fea.golden_reference_hex8 import reference_hex8

                    try:
                        tensors = [reference_hex8(grid, **config['base_material'], void_ratio=ratio,
                            relative_tolerance=cross['relative_tolerance'], max_iterations=cross['max_iterations'])
                            for ratio in (0.0, cross['void_ratio'], cross['sensitivity_void_ratio'])]
                        result.update(independent_comparison(reference, *(tensor for tensor, _ in tensors),
                                                             tolerance=cross['same_discretisation_error']))
                        result['residuals'] = [residuals for _, residuals in tensors]
                    except RuntimeError as exc:
                        result['reason'] = str(exc)
                    results.append(result)
                    continue
                from src.fea.golden_fft import homogenize_fft
                comparison = homogenize_fft(grid, **config['base_material'], void_ratio=cross['void_ratio'],
                    relative_tolerance=cross['relative_tolerance'], max_iterations=cross['max_iterations']).stiffness
                frobenius_tol = invariant_tol = cross['different_discretisation_error']
            else:
                if suite == 'reproduction':
                    _, regenerated, _ = generate(config, row.family, int(row.slot), int(row.attempt))
                    if not np.array_equal(grid, regenerated):
                        results.append(result | {'reason': 'bitwise geometry mismatch'})
                        continue
                solved = solve(grid, single)
                comparison = solved['stiffness']
                result['solver'] = solved
                frobenius_tol, invariant_tol = 1e-6, 1e-4
            if comparison is not None:
                errors = tensor_errors(np.asarray(comparison), reference)
                result.update({'errors': asdict(errors), 'max_invariant': errors.max_invariant,
                               'passed': errors.frobenius <= frobenius_tol and errors.max_invariant <= invariant_tol})
        results.append(result)
    report = {'suite': suite, 'sample_count': len(results), 'passed': all(row['passed'] for row in results), 'cells': results}
    if suite == 'evaluation':
        report['lookup'] = lookup
    if suite == 'reproduction':
        report['batches'] = [{'batch': batch, 'count': sum(row['batch'] == batch for row in results),
                              'passed': all(row['passed'] for row in results if row['batch'] == batch)} for batch in (1, 2, 3)]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--suite', choices=('geometry', 'repeatability', 'cross-check', 'reproduction', 'evaluation'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = yaml.safe_load((args.root / 'config_frozen.yaml').read_text())
    with args.output.open('x') as stream:
        json.dump(run_audit(args.root, config, args.suite), stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
