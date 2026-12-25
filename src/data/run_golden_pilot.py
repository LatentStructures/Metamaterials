"""Collect the stratified geometry and FEA pilot evidence after Phase 0."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

from src.data.golden_pilot import (
    included_family,
    nu_span,
    select_pilot_cells,
    supported_bins,
)
from src.data.golden_production import (
    canonical_json,
    generate,
    implementation_digest,
    solve,
)
from src.data.prepare_golden_pilot import verify_phase0_evidence
from src.fea.golden_properties import golden_properties
from src.geometry.golden_similarity import canonicalize
from src.validation.golden_acceptance import GeometryRecord, check_geometry
from src.validation.golden_labels import LabelLimits, validate_labels


def _checkpoint_row(db: sqlite3.Connection, row: dict) -> None:
    with db:
        db.execute("INSERT OR REPLACE INTO attempts VALUES (?, ?)",
                   (row['sequence'], canonical_json(row)))


def run_pilot(config: dict, output: Path, *, resume: bool = False) -> dict:
    if (config['resolution'] != 64 or config['eps_open'] is None or config['tau_nd'] != 0.02
            or config['base_material'] != {'E': 1.0, 'nu': 0.3}):
        raise ValueError('requires resolved Phase 0 resolution and eps_open')
    families = config['families'] or config['active_families']
    provisional = config.get('pre_release', False)
    capacity = config['observed_capacity'] if provisional else config['capacity']
    by_bin = config['observed_by_bin'] if provisional else config['capacity_by_bin']
    if not capacity or not by_bin or not config.get('phase0_evidence'):
        raise ValueError('requires Phase 0 evidence per family and bin')
    if not provisional and not config['phase0_evidence']['converged']:
        raise ValueError('qualified pilot requires converged capacity')
    verify_phase0_evidence(config)
    budget = config.get('pilot', {'recipes_per_bin': 100, 'solves_per_family': 30})
    if not provisional and budget != {'recipes_per_bin': 100, 'solves_per_family': 30}:
        raise ValueError('qualified pilot requires contract sample counts')
    checkpoint = output / 'pilot_checkpoint.sqlite'
    config_hash = hashlib.sha256(canonical_json(config).encode()).hexdigest()
    code_hash = implementation_digest()
    identity = f'{config_hash}|{code_hash}'
    if resume:
        if not checkpoint.is_file() or (output / 'pilot.json').exists():
            raise ValueError('missing pilot checkpoint or campaign already completed')
    else:
        output.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect(checkpoint)) as db:
        db.execute('PRAGMA synchronous=FULL')
        if not resume:
            with db:
                db.execute('CREATE TABLE metadata (identity TEXT NOT NULL)')
                db.execute('CREATE TABLE attempts (sequence INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
                db.execute('INSERT INTO metadata VALUES (?)', (identity,))
        elif db.execute('SELECT identity FROM metadata').fetchone() != (identity,):
            raise ValueError('pilot checkpoint identity mismatch')
        return _run_campaign(config, output, db, families, provisional, capacity, by_bin,
                             budget, config_hash, code_hash)


def _run_campaign(config, output, db, families, provisional, capacity, by_bin,
                  budget, config_hash, code_hash):
    blockers = []
    rows = {family: [] for family in families}
    regeneration = dict.fromkeys(families, True)
    for sequence, payload in db.execute('SELECT sequence, payload FROM attempts ORDER BY sequence'):
        row = json.loads(payload)
        if sequence != sum(map(len, rows.values())) or row['sequence'] != sequence:
            raise ValueError('pilot checkpoint attempt order is not contiguous')
        rows[row['family']].append(row)
        regeneration[row['family']] &= row['regenerated']
        if row['geometry']['geometry_pass']:
            grid = np.load(output / row['grid'], allow_pickle=False)
            _, raw, canonical = canonicalize(grid)
            if (raw, canonical) != (row['geometry']['voxel_sha256'], row['geometry']['canonical_hash']):
                raise ValueError('pilot checkpoint grid identity mismatch')
            blockers.append(GeometryRecord(row['sample_id'], canonical, grid, row['geometry']['rho']))
    completed = sum(map(len, rows.values()))
    rng = np.random.default_rng(config['master_seed'] + 6)
    order = rng.permutation(families)
    for slot in range(10 * budget['recipes_per_bin']):
        for family_index, family in enumerate(order):
            sequence = slot * len(order) + family_index
            if sequence < completed:
                continue
            recipe, grid, _ = generate(config, family, slot, 0)
            replay, second, _ = generate(config, family, slot, 0)
            regenerated = bool(recipe == replay and np.array_equal(grid, second))
            regeneration[family] &= regenerated
            record, gates = check_geometry(grid, family, requested_density=recipe.target_density,
                eps_open=config['eps_open'], tau=config['tau_nd'], blockers=blockers)
            seed = int(hashlib.sha256(f"v1|{family}|{recipe.slot_id}|0|{config['master_seed']}".encode()).hexdigest()[:16], 16)
            row = {'family': str(family), 'recipe': json.loads(recipe.canonical_json()), 'seed': seed,
                   'slot': slot, 'sequence': sequence, 'sample_id': record.sample_id, 'geometry': gates,
                   'regenerated': regenerated}
            rows[family].append(row)
            if gates['geometry_pass']:
                path = f"{record.sample_id}.npy"
                temporary = output / f'{record.sample_id}.tmp.npy'
                with temporary.open('wb') as stream:
                    np.save(stream, grid, allow_pickle=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(output / path)
                row['grid'] = path
                blockers.append(record)
            _checkpoint_row(db, row)
    selections = [row for family in families for row in select_pilot_cells(rows[family], budget['solves_per_family'], spread=provisional)]
    threads = str(config['solver']['threads_per_worker'])
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = threads
    futures = []
    with ProcessPoolExecutor(max_workers=config['solver']['workers'], mp_context=get_context('spawn')) as pool:
        pending = [row for row in selections if 'solver' not in row]
        for row in pending:
            grid = np.load(output / row['grid'], allow_pickle=False)
            futures.append(pool.submit(solve, grid, config))
        for row, future in zip(pending, futures, strict=True):
            row['solver'] = future.result()
            row['converged'] = row['solver']['stiffness'] is not None
            row['cubic'] = False
            if row['converged']:
                C = np.asarray(row['solver']['stiffness'])
                try:
                    stored = asdict(golden_properties(C)) | {'rho': row['geometry']['rho']}
                except ValueError:
                    stored = {}
                label = validate_labels(C, row['geometry']['rho'], stored, [],
                    **config['base_material'], hs_slack=config['hs_slack_clamp'][0],
                    limits=LabelLimits(**config['labels']))
                row['label_checks'] = label.checks
                row['residuals'] = label.diagnostics.get('cubic_residuals')
                row['cubic'] = label.accepted
                if row['cubic']:
                    row['nu_Hill'] = label.properties.nu_Hill
                    row['nu100'] = label.properties.nu100
            _checkpoint_row(db, row)
    report = {}
    kept = []
    for family in families:
        eligible = [r for r in rows[family] if r['geometry']['geometry_pass'] and r['geometry']['separated']]
        chosen = [r for r in selections if r['family'] == family]
        counts = Counter(r['recipe']['density_bin'] for r in eligible)
        bins = supported_bins(counts, {int(k): v for k, v in by_bin[family].items()})
        included = bool(bins) and included_family(regenerated=regeneration[family], geometry_unique=len(eligible),
            solved=len(chosen), converged=sum(r['converged'] for r in chosen),
            cubic=sum(r['cubic'] for r in chosen), capacity=capacity[family])
        if provisional:
            # A bounded experiment can identify promising families but cannot
            # certify the release inclusion rule.
            bins = sorted(b for b in counts if int(by_bin[family].get(str(b), 0)) >= 1)
            included = bool(bins and regeneration[family] and any(r['cubic'] for r in chosen))
        if included:
            kept.append(family)
        report[family] = {'included': included, 'geometry_unique': len(eligible), 'supported_bins': bins,
                          'regenerated': regeneration[family], 'solves': chosen, 'counts': dict(counts)}
    selected_cells = [r for r in selections if r['family'] in kept and r['cubic'] and 'nu_Hill' in r]
    values = [r['nu_Hill'] for r in selected_cells]
    nu_by_family = {}
    for family in families:
        selected = [r for r in selections if r['family'] == family and r['cubic'] and 'nu_Hill' in r]
        if selected:
            nu_by_family[family] = {'Hill': nu_span([r['nu_Hill'] for r in selected], config['master_seed'],
                                                    strata=[(family, r['recipe']['density_bin']) for r in selected]),
                                    'directional': nu_span([r['nu100'] for r in selected], config['master_seed'],
                                                           strata=[(family, r['recipe']['density_bin']) for r in selected])}
    result = {'pre_release': provisional, 'release_eligible': False, 'phase0_evidence': config['phase0_evidence'],
              'families': kept, 'details': report, 'nu_by_family': nu_by_family,
              'config_sha256': config_hash, 'implementation_sha256': code_hash,
              'local_smoke': config.get('local_smoke', False), 'workers': config['solver']['workers'],
              'threads_per_worker': config['solver']['threads_per_worker'],
              'nu': nu_span(values, config['master_seed'],
                            strata=[(r['family'], r['recipe']['density_bin']) for r in selected_cells]) if values else None,
              'nu_decision_limitation': 'Empirical span bootstrap cannot estimate unseen extremes; provisional sample does not authorize demotion.'}
    (output / 'attempts.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
    (output / 'cells.json').write_text(json.dumps([{'sample_id': r['sample_id'], 'family': r['family'], 'grid': r['grid'],
         'canonical_hash': r['geometry']['canonical_hash'], 'voxel_sha256': r['geometry']['voxel_sha256']}
        for r in selections if r['family'] in kept and r['cubic']], indent=2))
    temporary = output / 'pilot.tmp.json'
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
    temporary.replace(output / 'pilot.json')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run_pilot(yaml.safe_load(args.config.read_text()), args.output, resume=args.resume)


if __name__ == '__main__':
    main()
