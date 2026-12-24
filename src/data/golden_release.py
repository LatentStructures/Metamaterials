"""Golden dataset split, export, read-back and evidence staging."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.data.golden_production import digest, quotas, unpack
from src.evaluation_golden import LabelledCell, held_out_targets, lookup_report
from src.fea.golden_properties import GoldenProperties
from src.geometry.golden_similarity import canonicalize


def split_rows(rows: list[dict], seed: int) -> dict[str, list[int]]:
    """Stratified, globally balanced 80/10/10 allocation."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row['family'], min(4, row['density_bin'] // 2))].append(i)
    rng = np.random.default_rng(seed)
    result = {name: [] for name in ('train', 'val', 'test')}
    fractions = np.array([0.8, 0.1, 0.1])
    for group in sorted(groups):
        indices = rng.permutation(groups[group]).tolist()
        allocation = np.floor(len(indices) * fractions).astype(int)
        remaining = len(indices) - sum(allocation)
        for _ in range(remaining):
            deficit = fractions * (sum(map(len, result.values())) + len(indices)) - np.array(list(map(len, result.values()))) - allocation
            allocation[np.argmax(deficit)] += 1
        start = 0
        for name, count in zip(result, allocation, strict=True):
            result[name].extend(indices[start:start + count])
            start += count
    if any(abs(len(indices) / len(rows) - fraction) > 0.01 for indices, fraction in zip(result.values(), fractions, strict=True)):
        raise ValueError('split fraction outside tolerance')
    return result


def export(db: sqlite3.Connection, config: dict, output: Path, *, config_file: Path,
           code_revision: str, environment_file: Path, pre_release: bool = False) -> None:
    """Write an auditable staging directory. Release gates are evaluated separately."""
    entries = [(json.loads(row), blob) for row, blob in db.execute('SELECT payload, grid FROM attempts ORDER BY id')]
    ledger = [row for row, _ in entries]
    accepted = [(row, blob) for row, blob in entries if row['outcome'] == 'accepted']
    rows = [row for row, _ in accepted]
    if pre_release != config.get('pre_release', False):
        raise ValueError('pre-release export mode must match config')
    if pre_release and output.resolve() == Path('data/golden').resolve():
        raise ValueError('pre-release export requires a separate staging path')
    if len(rows) < (10 if pre_release else 2000):
        raise ValueError('insufficient accepted cells for requested export')
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('duplicate sample ID')
    cells = []
    for row, blob in accepted:
        grid = unpack(blob, config['resolution'])
        _, raw_hash, canonical_hash = canonicalize(grid)
        if (raw_hash, canonical_hash) != (row['geometry']['voxel_sha256'], row['geometry']['canonical_hash']):
            raise ValueError('journal grid identity mismatch')
        cells.append(LabelledCell(row['sample_id'], row['family'], row['density_bin'], grid,
                                  np.asarray(row['stiffness']), GoldenProperties(**row['properties'])))
    if len({row['geometry']['canonical_hash'] for row in rows}) != len(rows):
        raise ValueError('canonical duplicate')
    splits = split_rows(rows, config['master_seed'])
    train = [cells[i] for i in splits['train']]
    test = [cells[i] for i in splits['test']]
    targets, mean, std = held_out_targets(train, test, include_nu=config['include_nu'], hard_fraction=0.25)
    hard = {target.cell.sample_id for target in targets if target.hard}
    raw_keys = [*asdict(train[0].properties), 'rho']
    raw = np.array([[*(asdict(c.properties).values()), c.rho] for c in train])
    raw_std = raw.std(axis=0)
    if np.any(raw_std == 0) or not np.isfinite(raw_std).all():
        raise ValueError('invalid raw label normalization')
    feature_order = ['log10_E_Hill', 'rho'] + (['nu_Hill'] if config['include_nu'] else []) + ['log10_A']
    train_hash = hashlib.sha256('\n'.join(sorted(c.sample_id for c in train)).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'qa').mkdir()
    (output / 'config_frozen.yaml').write_bytes(config_file.read_bytes())
    (output / 'environment.lock').write_bytes(environment_file.read_bytes())
    normalization = {'feature_order': feature_order, 'mean': mean.tolist(), 'std': std.tolist(),
                     'raw_order': raw_keys, 'raw_mean': raw.mean(axis=0).tolist(), 'raw_std': raw_std.tolist(), 'train_hash': train_hash}
    (output / 'normalization.json').write_text(json.dumps(normalization, indent=2))
    split_manifest = []
    for name, indices in splits.items():
        with h5py.File(output / f'dataset_{name}.h5', 'x') as h5:
            n = len(indices)
            grids = h5.create_dataset('voxels', (n, 64, 64, 64), dtype='u1', chunks=(1, 64, 64, 64), compression='gzip')
            tensors = h5.create_dataset('stiffness_tensor', (n, 6, 6), dtype='f8')
            conditioning = h5.create_dataset('conditioning_vector', (n, len(feature_order)), dtype='f8')
            directional = h5.create_dataset('directional_constants', (n, 3), dtype='f8')
            strings = {key: h5.create_dataset(key, (n,), dtype=h5py.string_dtype('utf-8'))
                       for key in ('sample_id', 'voxel_sha256', 'family_id', 'parameter_json')}
            h5.attrs.update({'schema_version': '1.2', 'release_id': config.get('release_id', 'golden-v1.2'),
                             'split': name, 'resolution': 64, 'axis_order': 'xyz', 'voigt_order': '11,22,33,23,13,12',
                             'shear_convention': 'engineering', 'E_s': 1.0, 'nu_s': 0.3,
                             'solver_id': 'golden_hex8', 'config_hash': digest(config_file), 'code_revision': code_revision})
            for j, i in enumerate(indices):
                cell, row = cells[i], rows[i]
                grids[j], tensors[j] = cell.grid, cell.stiffness
                conditioning[j] = cell.properties.conditioning(cell.rho, include_nu=config['include_nu'])
                directional[j] = [cell.properties.E100, cell.properties.E111, cell.properties.nu100]
                values = [cell.sample_id, row['geometry']['voxel_sha256'], cell.family, row['parameter_json']]
                for key, value in zip(strings, values, strict=True):
                    strings[key][j] = value
                split_manifest.append({'sample_id': cell.sample_id, 'group_id': cell.sample_id,
                                       'split': name, 'hard': cell.sample_id in hard})
    def table(records):
        return pd.DataFrame([{key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value
                              for key, value in row.items()} for row in records])
    table(ledger).to_parquet(output / 'ledger.parquet', index=False)
    table(rows).to_parquet(output / 'manifest.parquet', index=False)
    pd.DataFrame(split_manifest).to_parquet(output / 'splits.parquet', index=False)
    report = lookup_report(train, targets, replicates=2000, seed=config['master_seed'] + 5,
                           leakage_relative_E=0.02, leakage_density=0.01)
    (output / 'qa' / 'lookup.json').write_text(json.dumps(report, indent=2))
    coverage = Counter((row['family'], row['density_bin']) for row in rows)
    outcomes = Counter(row['outcome'] for row in ledger)
    by_family = {}
    capacity = config['observed_capacity'] if pre_release else config['capacity']
    planned = quotas(config['target_cells'], capacity, config['master_seed'])
    rng = np.random.default_rng(config['master_seed'] + 5)
    for family in config['families']:
        family_rows = [row for row in rows if row['family'] == family]
        family_attempts = [row for row in ledger if row['family'] == family]
        intervals = {}
        if family_rows:
            for key in ('nu_Hill', 'nu100', 'A'):
                values = np.array([row['properties'][key] for row in family_rows])
                draws = rng.choice(values, (2000, len(values)), replace=True)
                limits = np.quantile(np.ptp(draws, axis=1), [0.025, 0.975])
                intervals[key] = {'min': float(values.min()), 'max': float(values.max()),
                                  'span_ci95': limits.tolist()}
        by_family[family] = {'accepted': len(family_rows), 'attempts': len(family_attempts),
                             'planned_quota': planned[family], 'unfilled_quota': max(0, planned[family] - len(family_rows)),
                             'unsupported_bins': sorted(set(range(10)) - set(config['supported_bins'][family])),
                             'attempts_by_bin': {str(b): sum(row['density_bin'] == b for row in family_attempts) for b in range(10)},
                             'v3_failures_by_bin': {str(b): sum(row['density_bin'] == b and row['geometry'].get('v3') is False
                                                            for row in family_attempts) for b in range(10)},
                             'coverage_by_bin': {str(b): coverage[family, b] for b in range(10)},
                             'outcomes': dict(Counter(row['outcome'] for row in family_attempts)),
                             'property_ranges': intervals}
    accepted_ids = {row['sample_id'] for row in rows}
    blocked_by_failed = sum(row['outcome'] == 'rejected_near_duplicate'
                            and row['geometry'].get('blocker') not in accepted_ids for row in ledger)
    coverage_report = {'pre_release': pre_release, 'families': by_family, 'outcomes': dict(outcomes),
                       'L7_warnings': sum(row.get('label_diagnostics', {}).get('L7_warning', False) for row in rows),
                       'blocked_by_failed_or_unretained_anchor': blocked_by_failed,
                       'eps_open': config['eps_open'], 'hs_slack': config['hs_slack'],
                       'observed_capacity': config.get('observed_capacity'), 'converged_capacity': config.get('capacity'),
                       'supported_bins': config['supported_bins']}
    if not pre_release:
        phase0_path = Path(config['phase0_evidence']['report_path'])
        if digest(phase0_path) != config['phase0_evidence']['sha256']:
            raise ValueError('capacity report identity mismatch during export')
        (output / 'qa' / 'phase0_capacity.json').write_bytes(phase0_path.read_bytes())
        coverage_report['capacity_report'] = 'phase0_capacity.json'
    (output / 'qa' / 'coverage.json').write_text(json.dumps(coverage_report, indent=2))
    heading = ('# Local diagnostic dataset — qualification pending' if config.get('local_smoke') else
               '# Experimental pre-release data card' if pre_release else '# Golden v1.2 staging data card')
    (output / 'data_card.md').write_text(f'{heading}\n\nQualification pending.\n\n'
        f'Accepted cells: {len(rows)}\n\nAttempt outcomes: {dict(outcomes)}\n\nCoverage: {dict(coverage)}\n\n'
        'Stiffness is dimensionless relative to E_s=1. Poisson ratios depend on nu_s=0.3.\n')
    audit_loadability(output)


def audit_loadability(root: Path) -> None:
    manifest = pd.read_parquet(root / 'manifest.parquet')
    ledger = pd.read_parquet(root / 'ledger.parquet')
    splits = pd.read_parquet(root / 'splits.parquet')
    expected = set(manifest.sample_id)
    manifest_by_id = manifest.set_index('sample_id')
    accepted_ids = ledger.loc[ledger.outcome == 'accepted', 'sample_id']
    if len(expected) != len(manifest) or len(accepted_ids) != len(expected) or expected != set(accepted_ids):
        raise ValueError('manifest/ledger mismatch')
    if len(splits) != len(expected) or set(splits.sample_id) != expected:
        raise ValueError('split manifest mismatch')
    seen = set()
    for name in ('train', 'val', 'test'):
        with h5py.File(root / f'dataset_{name}.h5', 'r') as h5:
            ids = h5['sample_id'].asstr()[:].tolist()
            if len(ids) != len(set(ids)) or seen.intersection(ids) or set(ids) != set(splits.loc[splits.split == name, 'sample_id']):
                raise ValueError('HDF5 ID mismatch')
            if h5['voxels'].shape != (len(ids), 64, 64, 64) or h5['voxels'].dtype != np.uint8:
                raise ValueError('invalid voxel schema')
            if h5['stiffness_tensor'].shape != (len(ids), 6, 6) or h5['stiffness_tensor'].dtype != np.float64:
                raise ValueError('invalid stiffness schema')
            if h5.attrs.get('config_hash') != digest(root / 'config_frozen.yaml'):
                raise ValueError('HDF5 configuration hash mismatch')
            for i, sample_id in enumerate(ids):
                row = manifest_by_id.loc[sample_id]
                grid = h5['voxels'][i]
                if not np.isin(grid, (0, 1)).all():
                    raise ValueError('nonbinary exported voxel grid')
                _, raw, canonical = canonicalize(grid)
                geometry = json.loads(row['geometry'])
                if (raw, canonical) != (geometry['voxel_sha256'], geometry['canonical_hash']):
                    raise ValueError('HDF5 voxel identity mismatch')
                if h5['voxel_sha256'].asstr()[i] != raw:
                    raise ValueError('HDF5 voxel hash field mismatch')
                if not np.array_equal(h5['stiffness_tensor'][i], json.loads(row['stiffness'])):
                    raise ValueError('HDF5 stiffness mismatch')
            seen.update(ids)
    if seen != expected:
        raise ValueError('HDF5 reconciliation failure')
