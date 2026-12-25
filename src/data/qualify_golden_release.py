"""Audit staged golden files and seal only with all required evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from src.data.golden_production import digest
from src.data.golden_release import audit_loadability
from src.fea.golden_properties import golden_properties
from src.validation.golden_acceptance import check_geometry
from src.validation.golden_labels import LabelLimits, PropertyRecord, validate_labels


def audit(root: Path) -> dict:
    config = yaml.safe_load((root / 'config_frozen.yaml').read_text())
    audit_loadability(root)
    manifest = pd.read_parquet(root / 'manifest.parquet').set_index('sample_id')
    split_table = pd.read_parquet(root / 'splits.parquet')
    normalization = json.loads((root / 'normalization.json').read_text())
    train_ids = sorted(split_table.loc[split_table.split == 'train', 'sample_id'])
    train_hash = hashlib.sha256('\n'.join(train_ids).encode()).hexdigest()
    if train_hash != normalization['train_hash'] or not (split_table['group_id'] == split_table['sample_id']).all():
        raise ValueError('split or normalization provenance mismatch')
    for name, fraction in [('train', .8), ('val', .1), ('test', .1)]:
        if abs((split_table.split == name).mean() - fraction) > .01:
            raise ValueError('split fraction outside tolerance')
    with h5py.File(root / 'dataset_train.h5', 'r') as file:
        conditioning = file['conditioning_vector'][:]
    for key, value in [('mean', conditioning.mean(axis=0)), ('std', conditioning.std(axis=0))]:
        if not np.allclose(value, normalization[key], rtol=1e-9, atol=1e-12):
            raise ValueError('training normalization mismatch')
    accepted = []
    properties = []
    # L8 is directional relative to the candidate, so replay acceptance in
    # the original durable attempt order rather than in split order.
    ledger = pd.read_parquet(root / 'ledger.parquet')
    order = ledger.loc[ledger.outcome == 'accepted', 'sample_id'].tolist()
    with ExitStack() as stack:
        files = {name: stack.enter_context(h5py.File(root / f'dataset_{name}.h5', 'r'))
                 for name in ('train', 'val', 'test')}
        locations = {}
        for name, h5 in files.items():
            if h5.attrs['config_hash'] != digest(root / 'config_frozen.yaml'):
                raise ValueError('configuration hash mismatch')
            locations.update({key: (name, index) for index, key in enumerate(h5['sample_id'].asstr()[:])})
        for sample_id in order:
            name, index = locations[sample_id]
            h5 = files[name]
            row = manifest.loc[sample_id]
            grid = h5['voxels'][index]
            C = h5['stiffness_tensor'][index]
            recipe = json.loads(row.parameter_json)
            record, checks = check_geometry(grid, row.family, requested_density=recipe['target_density'],
                eps_open=config['eps_open'], tau=config['tau_nd'], blockers=accepted)
            if (record.sample_id != sample_id or not checks['geometry_pass'] or not checks['separated']
                    or checks['voxel_sha256'] != h5['voxel_sha256'].asstr()[index]):
                raise ValueError(f'geometry/identity audit failed for {sample_id}')
            solver = json.loads(row.solver)
            cases = solver['load_cases']
            if len(cases) != 6 or any(case['status'] != 'converged' or case['relative_residual'] is None
                                      or case['relative_residual'] > config['solver']['relative_tolerance'] for case in cases):
                raise ValueError(f'invalid solver convergence record for {sample_id}')
            stored = json.loads(row.properties) | {'rho': float(row.rho)}
            result = validate_labels(C, record.rho, stored, properties,
                **config['base_material'], hs_slack=config['hs_slack'], limits=LabelLimits(**config['labels']))
            if not result.accepted:
                raise ValueError(f'label audit failed for {sample_id}')
            p = golden_properties(C)
            if not np.allclose(h5['conditioning_vector'][index], p.conditioning(record.rho, include_nu=config['include_nu']), rtol=1e-9, atol=0):
                raise ValueError('conditioning mismatch')
            if not np.allclose(h5['directional_constants'][index], [p.E100, p.E111, p.nu100], rtol=1e-9, atol=0):
                raise ValueError('directional label mismatch')
            accepted.append(record)
            properties.append(PropertyRecord(sample_id, record.rho, p))
    return {'geometry_and_identity_recomputed': True, 'labels_recomputed': True,
            'split_and_train_normalization_checked': True, 'file_reconciliation_passed': True,
            'local_loadability_passed': True, 'accepted_cells': len(accepted)}


def checksum_entries(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.name != 'checksums.sha256'}


def seal(root: Path, evidence: Path) -> None:
    config = yaml.safe_load((root / "config_frozen.yaml").read_text())
    if config.get("pre_release") or config.get("qualification_status") != "frozen":
        raise ValueError("only a qualified frozen dataset can be sealed as a golden release")
    external = json.loads(evidence.read_text())
    if (root / 'checksums.sha256').exists():
        raise FileExistsError('release already sealed')
    before = checksum_entries(root)
    identity = hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()
    if external.get('staging_sha256') != identity:
        raise ValueError('qualification evidence does not identify these staging files')
    for gate in range(1, 13):
        report = external.get('gates', {}).get(f'G{gate}', {})
        if report.get('passed') is not True or not report.get('report'):
            raise ValueError(f'G{gate} evidence missing')
        path = evidence.parent / report['report']
        if digest(path) != report.get('sha256'):
            raise ValueError(f'G{gate} evidence hash mismatch')
    for name in ('LICENSE_DATA', 'LICENSE_CODE', 'CITATION.cff', 'eval', 'qa'):
        if not (root / name).exists():
            raise ValueError(f'release artifact missing: {name}')
    audit(root)
    if checksum_entries(root) != before:
        raise ValueError('staging changed during audit')
    with (root / 'checksums.sha256').open('x') as stream:
        for path, sha in before.items():
            stream.write(f'{sha}  {path}\n')
    for path in sorted(root.rglob('*'), key=lambda p: len(p.parts), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    root.chmod(0o555)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--seal-with', type=Path)
    parser.add_argument('--identity', action='store_true')
    args = parser.parse_args()
    if args.seal_with:
        seal(args.root, args.seal_with)
    elif args.identity:
        print(hashlib.sha256(json.dumps(checksum_entries(args.root), sort_keys=True).encode()).hexdigest())
    else:
        print(json.dumps(audit(args.root), indent=2))


if __name__ == '__main__':
    main()
