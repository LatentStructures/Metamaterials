"""Run a journaled integrated pilot and report measured time projection."""
from __future__ import annotations

import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import h5py
import numpy as np
import yaml

from src.data.golden_pilot import runtime_projection
from src.data.golden_production import (
    digest,
    implementation_digest,
    open_journal,
    run,
    unpack,
    validate_config,
)
from src.geometry.golden_similarity import canonicalize


def readback(db, path: Path, resolution: int) -> int:
    entries = [(json.loads(value), blob) for value, blob in db.execute('SELECT payload, grid FROM attempts ORDER BY id')]
    accepted = [(row, blob) for row, blob in entries if row['outcome'] == 'accepted']
    temporary = path.with_suffix('.tmp.h5')
    with h5py.File(temporary, 'w') as file:
        file.create_dataset('sample_id', data=[row['sample_id'] for row, _ in accepted], dtype=h5py.string_dtype())
        grids = file.create_dataset('voxels', (len(accepted), resolution, resolution, resolution), dtype='u1')
        tensors = file.create_dataset('stiffness_tensor', (len(accepted), 6, 6), dtype='f8')
        for i, (row, blob) in enumerate(accepted):
            grids[i], tensors[i] = unpack(blob, resolution), row['stiffness']
    with h5py.File(temporary, 'r') as file:
        for i, (row, _) in enumerate(accepted):
            _, raw, canonical = canonicalize(file['voxels'][i])
            if (raw, canonical) != (row['geometry']['voxel_sha256'], row['geometry']['canonical_hash']):
                raise ValueError('dry-run grid readback mismatch')
            if file['sample_id'].asstr()[i] != row['sample_id'] or not np.array_equal(file['stiffness_tensor'][i], row['stiffness']):
                raise ValueError('dry-run readback mismatch')
    temporary.replace(path)
    return len(accepted)


def execute_stage(config, path, identity, resume, limit):
    start = time.monotonic()
    with closing(open_journal(path, identity, resume)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS elapsed (seconds REAL NOT NULL)')
        db.commit()
        try:
            run(config, db, pilot=False, attempt_limit=limit)
        finally:
            with db:
                db.execute('INSERT INTO elapsed VALUES (?)', (time.monotonic() - start,))


def replay_signature(records):
    """Compare the complete deterministic ledger, excluding measured timings."""
    signature = []
    for record in records:
        row = {key: value for key, value in record.items()
               if key not in ('elapsed_seconds', 'geometry_seconds')}
        if 'solver' in row:
            row['solver'] = {key: value for key, value in row['solver'].items()
                             if key != 'elapsed_seconds'}
        signature.append(row)
    return signature


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--pre-release', action='store_true')
    parser.add_argument('--attempts', type=int, default=200)
    parser.add_argument('--local-smoke', action='store_true', help='allow diagnostic-only local fixture configuration')
    parser.add_argument('--verify-replay', action='store_true', help='compare with an independent uninterrupted run')
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    config = yaml.safe_load(args.config.read_text())
    if args.local_smoke != config.get('local_smoke', False):
        raise ValueError('explicit local smoke flag must match config')
    if args.pre_release != config.get('pre_release', False):
        raise ValueError('explicit pre-release flag must match config')
    if args.attempts < 2 or (not args.pre_release and args.attempts != 200):
        raise ValueError('qualified dry run requires 200 attempts')
    validate_config(config, pilot=False, allow_pre_release=args.pre_release)
    identity = f'integrated-dry-run|{digest(args.config)}|{implementation_digest()}|{args.attempts}'
    execute_stage(config, args.journal, identity, args.resume, args.attempts // 2)
    execute_stage(config, args.journal, identity, True, args.attempts)
    with closing(open_journal(args.journal, identity, True)) as db:
        rows = [json.loads(value) for value, in db.execute('SELECT payload FROM attempts ORDER BY id')]
        elapsed = db.execute('SELECT sum(seconds) FROM elapsed').fetchone()[0]
        accepted = readback(db, args.report.with_suffix('.h5'), config['resolution'])
    replay_equal = None
    if args.verify_replay:
        reference_path = args.journal.with_name(args.journal.stem + '.reference.sqlite')
        execute_stage(config, reference_path, identity, reference_path.exists(), args.attempts)
        with closing(open_journal(reference_path, identity, True)) as db:
            reference = [json.loads(value) for value, in db.execute('SELECT payload FROM attempts ORDER BY id')]
        replay_equal = replay_signature(rows) == replay_signature(reference)
    rng = np.random.default_rng(config['master_seed'] + 1)
    rates = np.array([])
    if rows:
        group_seconds = np.zeros(10000)
        group_accepted = np.zeros(10000)
        seconds = sum(r['elapsed_seconds'] for r in rows)
        scale = elapsed / seconds if seconds else 1.0
        for family in config['families']:
            group = [r for r in rows if r['family'] == family]
            if not group:
                continue
            indices = rng.integers(len(group), size=(10000, len(group)))
            costs = np.array([r['elapsed_seconds'] for r in group])
            accepted_values = np.array([r['outcome'] == 'accepted' for r in group])
            group_seconds += costs[indices].sum(axis=1) * scale
            group_accepted += accepted_values[indices].sum(axis=1)
        valid = group_seconds > 0
        rates = 3600 * group_accepted[valid] / group_seconds[valid]
    capacity = config['observed_capacity'] if args.pre_release else config['capacity']
    projection = runtime_projection(rows, elapsed, capacity, config['master_seed']) if rows else None
    result = {'attempts': len(rows), 'accepted': accepted, 'elapsed_seconds': elapsed,
              'pre_release': args.pre_release, 'local_smoke': args.local_smoke, 'target_reached': accepted == config['target_cells'], 'config_sha256': digest(args.config),
              'implementation_sha256': implementation_digest(), 'runtime_projection': projection,
              'accepted_per_hour_ci': np.quantile(rates, [0.025, 0.5, 0.975]).tolist() if rates.size else None,
              'complete': (len(rows) == args.attempts or (args.local_smoke and accepted == config['target_cells'])) and accepted > 0 and (replay_equal is True or (args.pre_release and replay_equal is None)),
              'readback_passed': True, 'resume_equivalent': replay_equal,
              'limitations': 'Throughput pooled by family; hard process termination may omit unrecorded wall time.'}
    with args.report.open('x') as stream:
        json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
