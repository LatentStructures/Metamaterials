"""Focused tests for provisional safeguards and independent geometry code."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.golden_pilot import runtime_projection, select_pilot_cells
from src.data.golden_production import validate_config
from src.data.prepare_golden_pilot import prepare, verify_phase0_evidence
from src.data.select_golden_benchmarks import select
from src.validation.golden_geometry import base_geometry_gates, v4_metrics, v4_pass
from src.validation.golden_independent import independent_gates


def test_provisional_configuration_cannot_authorize_release():
    config = yaml.safe_load(Path('configs/golden_pre_release_pilot.yaml').read_text())
    config.update({'target_cells': 20, 'hs_slack': 0.04, 'include_nu': True,
                   'supported_bins': {f: list(range(10)) for f in config['families']}})
    validate_config(config, pilot=False, allow_pre_release=True)
    with pytest.raises(ValueError, match='provisional evidence'):
        validate_config(config, pilot=False)


def test_unconverged_report_cannot_prepare_qualified_pilot():
    with pytest.raises(ValueError, match='converged capacity'):
        prepare({'master_seed': 1}, {'resolution': 64, 'master_seed': 1, 'capacity_total_is_converged': False},
                report_hash='x', workers=1, threads=1, recipes_per_bin=100, solves_per_family=30, pre_release=False)


def test_benchmark_selection_covers_families():
    rows = [{'family': f, 'sample_id': f'{f}{i}'} for f in ('a', 'b') for i in range(3)]
    assert [r['family'] for r in select(rows, 4, ['a', 'b'])] == ['a', 'b', 'a', 'b']


def test_independent_geometry_agrees_on_periodic_cross():
    grid = np.zeros((8, 8, 8), np.uint8)
    grid[:, :3, :3] = 1
    grid[:3, :, :3] = 1
    grid[:3, :3, :] = 1
    rho = float(grid.mean())
    primary = base_geometry_gates(grid, rho)
    primary['v4'] = v4_pass(v4_metrics(grid), 0.04)
    independent = independent_gates(grid, rho, 0.04)
    assert independent == {key: primary[key] for key in independent}


def test_runtime_projection_cannot_use_successful_family_to_hide_failed_family():
    rows = [{'family': 'a', 'outcome': 'accepted', 'elapsed_seconds': 1.0}] * 5
    rows += [{'family': 'b', 'outcome': 'rejected_solver', 'elapsed_seconds': 1.0}] * 5
    result = runtime_projection(rows, 10.0, {'a': 100, 'b': 100}, 42, replicates=100)
    assert result['target_at_97_5_percent_within_120h'] < 2
    rows = [row | {'outcome': 'accepted'} for row in rows]
    result = runtime_projection(rows, 10.0, {'a': 100, 'b': 100}, 42, replicates=100)
    assert result['target_at_97_5_percent_within_120h'] == 180


def test_runtime_projection_retains_smaller_jointly_feasible_target():
    from src.data.golden_production import quota_order

    capacity = {'a': 1, 'b': 10}
    seed = next(seed for seed in range(20) if next(quota_order(capacity, seed)) == 'a')
    rows = [{'family': 'a', 'outcome': 'accepted', 'elapsed_seconds': 1.0}]
    rows += [{'family': 'b', 'outcome': 'accepted', 'elapsed_seconds': 1.0}] * 50
    rows += [{'family': 'b', 'outcome': 'rejected_solver', 'elapsed_seconds': 1.0}] * 950
    result = runtime_projection(rows, 1001.0, capacity, seed, replicates=500)
    assert result['time_limited_target'] == 9
    assert result['target_at_97_5_percent_within_120h'] == 1
    assert result['success_probability'] == 1.0


def test_dry_run_batch_boundary_preserves_blocker_order(monkeypatch):
    import sqlite3
    from concurrent.futures import Future
    from types import SimpleNamespace

    from src.data import golden_production as production
    from src.data.run_golden_dry_run import replay_signature
    from src.fea.golden_properties import golden_properties
    from src.fea.property_extraction import voigt_isotropic
    from src.validation.golden_acceptance import GeometryRecord

    config = yaml.safe_load(Path('configs/golden_local_dataset_smoke.yaml').read_text())
    family = 'cubic_strut'
    config.update(resolution=2, families=[family], target_cells=3, observed_capacity={family: 10})
    config['solver']['workers'] = 3
    stiffness = voigt_isotropic(0.25, 0.3)

    def generate(config, family, slot, attempt):
        grid = np.zeros((2, 2, 2), dtype=np.uint8)
        grid.flat[:slot] = 1
        recipe = SimpleNamespace(target_density=0.25, density_bin=slot, slot_id=slot,
                                 canonical_json=lambda: str(slot))
        return recipe, grid, {}

    def geometry(grid, family, *, blockers, **kwargs):
        slot = int(grid.sum())
        record = GeometryRecord(str(slot), str(slot), grid, 0.25)
        gates = {'geometry_pass': True, 'separated': slot < 2, 'canonical_hash': str(slot)}
        if slot == 2:
            gates['blocker'] = blockers[0].sample_id
        return record, gates

    class ImmediatePool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future

    monkeypatch.setattr(production, 'ProcessPoolExecutor', ImmediatePool)
    monkeypatch.setattr(production, 'generate', generate)
    monkeypatch.setattr(production, 'check_geometry', geometry)
    monkeypatch.setattr(production, 'solve', lambda grid, config: {
        'stiffness': stiffness.tolist() if grid.any() else None, 'elapsed_seconds': 0.0})
    monkeypatch.setattr(production, 'validate_labels', lambda *args, **kwargs: SimpleNamespace(
        accepted=True, checks={}, diagnostics={}, properties=golden_properties(stiffness), stiffness=stiffness))

    def journal_rows(limits):
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE attempts (id INTEGER PRIMARY KEY, payload TEXT, grid BLOB)')
            for limit in limits:
                production.run(config, db, pilot=False, attempt_limit=limit)
            return [json.loads(row) for row, in db.execute('SELECT payload FROM attempts ORDER BY id')]

    resumed = journal_rows([2, 3])
    uninterrupted = journal_rows([3])
    assert resumed[-1]['geometry']['blocker'] == '0'
    assert replay_signature(resumed) == replay_signature(uninterrupted)


def test_small_pilot_spreads_solve_selection_across_density_bins():
    rows = [{'geometry': {'geometry_pass': True, 'separated': True},
             'recipe': {'density_bin': b, 'mode': 'sheet'}, 'seed': b} for b in range(10)]
    selected = select_pilot_cells(rows, 3, spread=True)
    assert [r['recipe']['density_bin'] for r in selected] == [0, 4, 9]


def test_phase0_evidence_hash_and_decisions_are_checked(tmp_path):
    draft = yaml.safe_load(Path('configs/golden_phase1.yaml').read_text())
    family = 'cubic_strut'
    report = {'resolution': 64, 'master_seed': draft['master_seed'],
              'capacity_total_is_converged': False, 'candidate_counts': [100, 200],
              'v4_selected_eps_open': 0.04, 'families': [family],
              'family_observed_count_at_last_doubling': {family: 10},
              'retained_by_family_density_bin_tau_eps': {'0.02': {'0.04': {family: {'0': 10}}}}}
    path = tmp_path / 'phase0.json'
    path.write_text(json.dumps(report))
    config = prepare(draft, report, report_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                     workers=1, threads=1, recipes_per_bin=1, solves_per_family=1,
                     pre_release=True, report_path=path)
    verify_phase0_evidence(config)
    with pytest.raises(ValueError, match='decisions differ'):
        verify_phase0_evidence(config | {'observed_capacity': {family: 100}})
    path.write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        verify_phase0_evidence(config)


def test_pilot_sqlite_resume_preserves_completed_geometry(tmp_path, monkeypatch):
    from src.data import run_golden_pilot as pilot
    from src.geometry.golden_families import sample_recipe
    from src.validation.golden_acceptance import GeometryRecord

    config = yaml.safe_load(Path('configs/golden_pre_release_pilot.yaml').read_text())
    config['families'] = ['cubic_strut']
    config['pilot'] = {'recipes_per_bin': 1, 'solves_per_family': 1}
    monkeypatch.setattr(pilot, 'verify_phase0_evidence', lambda config: None)
    calls = []
    def generate(config, family, slot, attempt):
        calls.append(slot)
        if slot == 1 and len(calls) == 3:
            raise RuntimeError('interruption')
        return sample_recipe(family, slot, attempt), np.zeros((4, 4, 4), np.uint8), {}

    def geometry(grid, family, **kwargs):
        return GeometryRecord('rejected', 'hash', grid, 0.0), {'geometry_pass': False, 'separated': True}

    monkeypatch.setattr(pilot, 'generate', generate)
    monkeypatch.setattr(pilot, 'check_geometry', geometry)
    output = tmp_path / 'pilot'
    with pytest.raises(RuntimeError, match='interruption'):
        pilot.run_pilot(config, output)
    summary = pilot.run_pilot(config, output, resume=True)
    assert calls.count(0) == 2
    assert calls.count(1) == 3
    assert summary['families'] == []
    rows = json.loads((output / 'attempts.json').read_text())['cubic_strut']
    assert [row['sequence'] for row in rows] == list(range(10))


def test_local_provisional_config_matches_retained_report():
    config = yaml.safe_load(Path('configs/golden_pre_release_pilot.yaml').read_text())
    if not Path(config['phase0_evidence']['report_path']).is_file():
        pytest.skip('local Phase 0 evidence is absent in a clean checkout')
    verify_phase0_evidence(config)


def test_local_smoke_profile_cannot_freeze_production():
    from src.data.finalize_golden_pilot import finalize

    config = yaml.safe_load(Path('configs/golden_local_smoke.yaml').read_text())
    assert config['resolution'] == 64
    assert config['solver']['workers'] > 1
    assert config['solver']['threads_per_worker'] == 1
    assert config['pilot'] == {'recipes_per_bin': 1, 'solves_per_family': 1}
    with pytest.raises(ValueError, match='local smoke evidence'):
        finalize(config, {}, {})


def test_diagnostic_export_rejects_corrupted_stiffness(tmp_path):
    import sqlite3
    from dataclasses import asdict

    import h5py

    from src.data.golden_production import pack
    from src.data.golden_release import audit_loadability, export
    from src.fea.golden_properties import golden_properties
    from src.fea.property_extraction import voigt_isotropic
    from src.geometry.golden_similarity import canonicalize

    config_file = Path('configs/golden_local_dataset_smoke.yaml')
    config = yaml.safe_load(config_file.read_text())
    environment = tmp_path / 'environment.lock'
    environment.write_text('synthetic regression fixture')
    rng = np.random.default_rng(9)
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE attempts (id INTEGER PRIMARY KEY, payload TEXT, grid BLOB)')
        for index in range(10):
            grid = (rng.random((64, 64, 64)) < (0.15 + 0.02 * index)).astype(np.uint8)
            _, raw, canonical = canonicalize(grid)
            C = voigt_isotropic(0.05 + 0.005 * index, 0.2 + 0.005 * index)
            C[3:, 3:] *= 1 + 0.03 * index
            row = {'sample_id': f'fixture-{index}', 'family': config['families'][index % 5],
                   'density_bin': index, 'outcome': 'accepted', 'rho': float(grid.mean()),
                   'parameter_json': '{}', 'geometry': {'voxel_sha256': raw, 'canonical_hash': canonical},
                   'properties': asdict(golden_properties(C)), 'stiffness': C.tolist()}
            db.execute('INSERT INTO attempts VALUES (?, ?, ?)', (index, json.dumps(row), pack(grid)))
        root = tmp_path / 'diagnostic'
        export(db, config, root, config_file=config_file, code_revision='synthetic-test',
               environment_file=environment, pre_release=True)
    audit_loadability(root)
    from src.data.audit_golden_samples import evaluation_lookup, stored_rows

    lookup = evaluation_lookup(root, config, list(stored_rows(root)))
    assert lookup == json.loads((root / 'qa' / 'lookup.json').read_text())
    with h5py.File(root / 'dataset_train.h5', 'r+') as file:
        file['stiffness_tensor'][0, 0, 0] += 0.01
    with pytest.raises(ValueError, match='stiffness mismatch'):
        audit_loadability(root)


def test_production_slot_cursor_resume_and_quota_stop():
    from src.data.golden_production import SlotSchedule

    config = {'master_seed': 42, 'target_cells': 4, 'families': ['a', 'b'],
              'supported_bins': {'a': [0, 1], 'b': [2, 3]}}
    desired = {'a': 2, 'b': 2}
    schedule = SlotSchedule(config, [], desired, False)
    rows = []
    for _ in range(20):
        item = schedule.peek()
        if item is None:
            break
        resumed = SlotSchedule(config, rows, desired, False)
        assert resumed.peek() == item
        assert schedule.peek() == item
        schedule.consume()
        family, slot, retry, pass_id = item
        outcome = 'accepted' if retry >= 1 else 'rejected_geometry'
        row = {'family': family, 'slot': slot, 'attempt': retry, 'pass': pass_id, 'outcome': outcome}
        rows.append(row)
        schedule.commit(row)
    assert schedule.counts == desired
    assert schedule.peek() is None
    assert SlotSchedule(config, rows, desired, False).peek() is None


def test_qualified_solver_gate_requires_laminate_and_reports_scaling_failures():
    from src.data.finalize_golden_pilot import finalize
    from src.data.golden_production import canonical_json, implementation_digest

    config = yaml.safe_load(Path('configs/golden_phase1.yaml').read_text())
    config['phase0_evidence'] = {'converged': True}
    pilot = {'pre_release': False, 'phase0_evidence': config['phase0_evidence'], 'families': ['cubic_strut'],
             'nu': {'include_nu': True}, 'config_sha256': hashlib.sha256(canonical_json(config).encode()).hexdigest(),
             'implementation_sha256': implementation_digest()}
    contrast = {key: {} for key in ('errors', 'nominal_void_errors', 'sensitivity_void_errors', 'void_sensitivity')}
    scaling = {family: {'complete': False, 'passed': False, 'cells': [
        {'requested_density': d, 'rho': d, 'v2': True, 'v6': False, 'pinch_count': 1,
         'radius_voxels': 2, 'E100': None, 'E_Hill': None} for d in config['benchmarks']['scaling_densities']]}
        for family in ('cubic_strut', 'bcc_strut', 'octet_truss')}
    axes = {axis: {'passed': True, 'max_entry_error': 1e-10} for axis in ('x', 'y')}
    reports = {'cube': {'passed': True}, 'symmetry': {'passed': True},
               'cross-check': {'passed': True, 'method': 'solid_hex8', 'tolerance': 1e-4, 'cells': [contrast] * 10},
               'scaling': scaling, 'laminate': {'passed': True, 'axes': axes, 'rotation_error': 1e-10},
               'refinement': {'complete': False, 'cells': [{}] * 20, 'hs_slack': None}}
    with pytest.raises(ValueError, match='refinement calibration incomplete'):
        finalize(config, pilot, reports)
    reports['laminate']['rotation_error'] = 1e-2
    with pytest.raises(ValueError, match='laminate and axis-rotation'):
        finalize(config, pilot, reports)


def test_dry_run_replay_compares_geometry_and_labels_excluding_timings():
    from copy import deepcopy

    from src.data.run_golden_dry_run import replay_signature

    row = {'geometry': {'voxel_sha256': 'a'}, 'labels': {'L4': True},
           'elapsed_seconds': 2, 'geometry_seconds': 1,
           'solver': {'elapsed_seconds': 1, 'stiffness': [[1]]}}
    replay = deepcopy(row)
    replay['elapsed_seconds'] = 4
    replay['geometry_seconds'] = 2
    replay['solver']['elapsed_seconds'] = 2
    assert replay_signature([row]) == replay_signature([replay])
    replay['geometry']['voxel_sha256'] = 'b'
    assert replay_signature([row]) != replay_signature([replay])
    replay['geometry']['voxel_sha256'] = 'a'
    replay['labels']['L4'] = False
    assert replay_signature([row]) != replay_signature([replay])


def test_qualified_freeze_cli_reconciles_full_synthetic_evidence(tmp_path, monkeypatch):
    import sys

    from src.data import finalize_golden_pilot as finalizer
    from src.data.generate_golden import verify_production_evidence
    from src.data.golden_production import canonical_json, digest, implementation_digest
    from src.data.probe_golden_capacity import _implementation_digest
    from src.fea.property_extraction import voigt_isotropic

    draft = yaml.safe_load(Path('configs/golden_phase1.yaml').read_text())
    families = draft['active_families']
    capacity = dict.fromkeys(families, 1500)
    by_bin = {family: {str(b): 150 for b in range(10)} for family in families}
    phase0 = {'resolution': 64, 'master_seed': draft['master_seed'], 'families': families,
              'capacity_total_is_converged': True, 'candidate_counts': [5000, 10000],
              'implementation_sha256': _implementation_digest()[0], 'v4_fixture_report': {'all_expected': True},
              'v4_selected_eps_open': 0.04, 'family_observed_count_at_last_doubling': capacity,
              'family_capacity_at_selected_eps_tau_0.02': capacity, 'family_capacity_by_bin_at_saturation': by_bin,
              'retained_by_family_density_bin_tau_eps': {'0.02': {'0.04': by_bin}}}
    phase0_path = tmp_path / 'capacity.json'
    phase0_path.write_text(json.dumps(phase0))
    config = prepare(draft, phase0, report_hash=digest(phase0_path), workers=1, threads=1,
                     recipes_per_bin=100, solves_per_family=30, pre_release=False, report_path=phase0_path)
    config_path = tmp_path / 'pilot.yaml'
    config_path.write_text(yaml.safe_dump(config))
    included = families[:2]
    stiffness = voigt_isotropic(0.2, 0.3).tolist()
    details = {}
    cells = []
    for family in included:
        solves = []
        for i in range(30):
            sample = f'{family}-{i}'
            geometry = {'canonical_hash': f'canonical-{sample}', 'voxel_sha256': f'raw-{sample}', 'rho': 0.4}
            solves.append({'sample_id': sample, 'cubic': True, 'converged': True, 'geometry': geometry,
                           'solver': {'stiffness': stiffness}})
            cells.append({'sample_id': sample, 'family': family, 'canonical_hash': geometry['canonical_hash'],
                          'voxel_sha256': geometry['voxel_sha256']})
        details[family] = {'supported_bins': list(range(10)), 'solves': solves}
    source_hash = implementation_digest()
    pilot = {'families': included, 'details': details, 'nu': {'include_nu': True}, 'pre_release': False,
             'phase0_evidence': config['phase0_evidence'], 'implementation_sha256': source_hash,
             'config_sha256': hashlib.sha256(canonical_json(config).encode()).hexdigest()}
    pilot_path = tmp_path / 'pilot.json'
    pilot_path.write_text(json.dumps(pilot))
    axes = {axis: {'passed': True, 'max_entry_error': 1e-10} for axis in ('x', 'y')}
    scaling = {family: {'complete': False, 'passed': False, 'cells': [
        {'requested_density': d, 'rho': d, 'v2': True, 'v6': False, 'pinch_count': 1,
         'radius_voxels': 2, 'E100': None, 'E_Hill': None} for d in config['benchmarks']['scaling_densities']]}
        for family in ('cubic_strut', 'bcc_strut', 'octet_truss')}
    reports = {'cube': {'passed': True}, 'symmetry': {'passed': True,
               'families': {family: {'actions': []} for family in included}},
               'scaling': scaling, 'laminate': {'passed': True, 'axes': axes, 'rotation_error': 1e-10}}
    cross = cells[:5] + cells[30:35]
    refinement = cells[:10] + cells[30:40]
    contrast = {key: {} for key in ('errors', 'nominal_void_errors', 'sensitivity_void_errors', 'void_sensitivity')}
    reports['cross-check'] = {'passed': True, 'method': 'solid_hex8', 'tolerance': 1e-4,
                              'cells': [row | contrast for row in cross]}
    reports['refinement'] = {'complete': True, 'hs_slack': .01, 'cells': refinement}
    reports_dir = tmp_path / 'reports'
    reports_dir.mkdir()
    for suite, report in reports.items():
        payload = {'suite': suite, 'config': config, 'implementation_sha256': source_hash, 'report': report}
        if suite in ('cross-check', 'refinement'):
            payload['cells'] = cross if suite == 'cross-check' else refinement
        (reports_dir / f'{suite}.json').write_text(json.dumps(payload))
    command = ['finalize', '--config', str(config_path), '--pilot', str(pilot_path), '--reports', str(reports_dir)]
    dry_config = tmp_path / 'dry.yaml'
    monkeypatch.setattr(sys, 'argv', [*command, '--target', '2700', '--output', str(dry_config)])
    finalizer.main()
    resolved = yaml.safe_load(dry_config.read_text())
    assert resolved['qualification_status'] == 'dry-run-ready'
    validate_config(resolved, pilot=False)
    dry_report = tmp_path / 'dry.json'
    dry = {'complete': True, 'attempts': 200, 'pre_release': False, 'readback_passed': True,
           'resume_equivalent': True, 'implementation_sha256': source_hash, 'config_sha256': digest(dry_config),
           'runtime_projection': {'family_capacity': resolved['capacity'], 'replicates': 10000,
                                  'target_at_97_5_percent_within_120h': 2500}}
    dry_report.write_text(json.dumps(dry))
    frozen = tmp_path / 'frozen.yaml'
    evidence = tmp_path / 'evidence.json'
    finish = [*command, '--dry-run', str(dry_report), '--dry-config', str(dry_config)]
    monkeypatch.setattr(sys, 'argv', [*finish, '--output', str(frozen), '--evidence', str(evidence)])
    finalizer.main()
    config_frozen = yaml.safe_load(frozen.read_text())
    assert config_frozen['target_cells'] == 2500
    validate_config(config_frozen, pilot=False)
    verify_production_evidence(config_frozen, frozen, evidence)

    resolved['random_field']['max_frequency'] += 1
    dry_config.write_text(yaml.safe_dump(resolved))
    dry_report.write_text(json.dumps(dry | {'config_sha256': digest(dry_config)}))
    monkeypatch.setattr(sys, 'argv', [*finish, '--output', str(tmp_path / 'bad.yaml')])
    with pytest.raises(ValueError, match='dry-run configuration differs'):
        finalizer.main()


def test_production_evidence_requires_actual_bound_reports(tmp_path):
    from src.data.generate_golden import verify_production_evidence
    from src.data.golden_production import digest, implementation_digest

    names = ('pilot', 'cube', 'symmetry', 'laminate', 'scaling', 'cross-check', 'refinement', 'dry_run', 'dry_config')
    paths = {name: tmp_path / f'{name}.json' for name in names}
    for name, path in paths.items():
        path.write_text(json.dumps({'fixture': name}))
    phase0 = tmp_path / 'capacity.json'
    phase0.write_text('{}')
    hashes = {name: digest(path) for name, path in paths.items()}
    config = {'qualification_status': 'frozen', 'pilot_report_hashes': hashes,
              'phase0_evidence': {'report_path': str(phase0), 'sha256': digest(phase0)}}
    cfg = tmp_path / 'config.yaml'
    cfg.write_text(yaml.safe_dump(config))
    evidence_path = tmp_path / 'evidence.json'
    evidence = {'config_sha256': digest(cfg), 'implementation_sha256': implementation_digest(),
                'report_hashes': hashes, 'report_paths': {name: path.name for name, path in paths.items()},
                'capacity': {'passed': True, 'report_sha256': digest(phase0)}}
    for key in ('family_inclusion', 'solver_verification', 'integrated_dry_run', 'time_projection'):
        evidence[key] = {'passed': True}
    evidence_path.write_text(json.dumps(evidence))
    verify_production_evidence(config, cfg, evidence_path)
    paths['laminate'].write_text('{}')
    with pytest.raises(ValueError, match='report missing or changed: laminate'):
        verify_production_evidence(config, cfg, evidence_path)
