"""Assemble measured pilot decisions into a provisional or qualified configuration."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from src.data.golden_production import canonical_json, digest, implementation_digest
from src.data.prepare_golden_pilot import verify_phase0_evidence
from src.fea.golden_properties import golden_properties
from src.validation.golden_labels import LabelLimits, validate_labels


def finalize(config: dict, pilot: dict, reports: dict, *, target: int | None = None,
             dry_run: dict | None = None) -> dict:
    if config.get('local_smoke'):
        raise ValueError('local smoke evidence cannot freeze a pilot configuration')
    provisional = config.get('pre_release', False)
    config_hash = hashlib.sha256(canonical_json(config).encode()).hexdigest()
    if (pilot.get('config_sha256') != config_hash
            or pilot.get('implementation_sha256') != implementation_digest()
            or pilot['pre_release'] != provisional or pilot['phase0_evidence'] != config['phase0_evidence']):
        raise ValueError('pilot evidence does not match configuration')
    families = pilot['families']
    if not families or pilot['nu'] is None:
        raise ValueError('no usable pilot families or Poisson data')
    if not all(reports[name]['passed'] for name in ('cube', 'symmetry', 'cross-check')):
        raise ValueError('mandatory solver verification failed')
    if not provisional:
        cross = reports['cross-check']
        if (config['cross_check']['minimum_cells'] < 10 or config['benchmarks']['refinement_cells'] < 20
                or len(cross.get('cells', [])) < 10 or len(reports['refinement'].get('cells', [])) < 20):
            raise ValueError('qualified pilot benchmark sample minima are mandatory')
        if (config['cross_check'].get('method') != 'solid_hex8'
                or config['cross_check'].get('same_discretisation_error') != 1e-4
                or cross.get('method') != 'solid_hex8' or cross.get('tolerance') != 1e-4
                or any(not all(key in row for key in ('errors', 'nominal_void_errors', 'sensitivity_void_errors', 'void_sensitivity'))
                       for row in cross['cells'])):
            raise ValueError('approved same-physics comparison evidence is required')
    scaling = reports['scaling']
    if set(scaling) != {'cubic_strut', 'bcc_strut', 'octet_truss'}:
        raise ValueError('truss scaling diagnostic must report all reference families')
    if not provisional or 'laminate' in config['benchmarks']:
        laminate = reports.get('laminate', {})
        settings = config['benchmarks'].get('laminate', {})
        if (settings != {'fraction': 0.5, 'phase_scale': 0.5, 'tolerance': 1e-6}
                or laminate.get('passed') is not True or set(laminate.get('axes', {})) != {'x', 'y'}
                or any(value.get('passed') is not True or not 0 <= value.get('max_entry_error', float('inf')) <= 1e-6
                       for value in laminate['axes'].values())
                or not 0 <= laminate.get('rotation_error', float('inf')) <= 1e-6):
            raise ValueError('exact laminate and axis-rotation verification failed')
        densities = config['benchmarks']['scaling_densities']
        for family_report in scaling.values():
            if ([row['requested_density'] for row in family_report.get('cells', [])] != densities
                    or any(not {'rho', 'v2', 'v6', 'pinch_count', 'radius_voxels', 'E100', 'E_Hill'} <= row.keys()
                           for row in family_report['cells'])):
                raise ValueError('mandatory scaling diagnostic evidence incomplete')
    elif not all(row['complete'] and row.get('passed') for row in scaling.values()):
        raise ValueError('historical provisional scaling verification failed')
    refinement = reports['refinement']
    if not refinement['complete'] or refinement['hs_slack'] is None:
        raise ValueError('refinement calibration incomplete')
    bounds = {}
    for family in families:
        observations = []
        for row in pilot['details'][family]['solves']:
            if not row['converged']:
                continue
            C = np.asarray(row['solver']['stiffness'])
            rho = row['geometry']['rho']
            try:
                stored = asdict(golden_properties(C)) | {'rho': rho}
            except ValueError:
                stored = {}
            label = validate_labels(C, rho, stored, [], **config['base_material'],
                                    hs_slack=refinement['hs_slack'], limits=LabelLimits(**config['labels']))
            observations.append({'sample_id': row['sample_id'], 'checks': label.checks,
                                 'diagnostics': label.diagnostics})
        if not observations or any(row['checks']['L4'] is not True for row in observations):
            raise ValueError(f'pilot Voigt bound failed for {family}')
        bounds[family] = {'cells': observations, 'warning_count': sum(row['diagnostics'].get('L7_warning', False) for row in observations)}
    reference = config['observed_capacity'] if provisional else config['capacity']
    reference_bins = config['observed_by_bin'] if provisional else config['capacity_by_bin']
    bins = {family: pilot['details'][family]['supported_bins'] for family in families}
    if any(not value for value in bins.values()):
        raise ValueError('included family has no supported bins')
    actions = {name: value['actions'] for name, value in reports['symmetry']['families'].items()}
    capacity = {family: min(reference[family], sum(
        reference_bins[family].get(str(bin_id), 0) for bin_id in bins[family])) for family in families}
    if any(value <= 0 for value in capacity.values()):
        raise ValueError('supported bins have no measured capacity')
    if not set(families) <= set(actions):
        raise ValueError('missing verified family symmetry actions')
    if provisional:
        if target is None or not 1 <= target <= math.floor(0.9 * sum(capacity.values())):
            raise ValueError('explicit bounded provisional target required')
    elif dry_run is not None:
        projection = dry_run.get('runtime_projection') or {}
        if (not dry_run.get('complete') or dry_run.get('attempts') != 200
                or dry_run.get('pre_release') is not False or not dry_run.get('readback_passed')
                or dry_run.get('resume_equivalent') is not True
                or dry_run.get('implementation_sha256') != implementation_digest()
                or projection.get('family_capacity') != capacity or projection.get('replicates') != 10000):
            raise ValueError('integrated runtime evidence incomplete')
        target = projection['target_at_97_5_percent_within_120h']
        if not 2000 <= target <= min(10000, math.floor(0.9 * sum(min(v, 2000) for v in capacity.values()))):
            raise ValueError('capacity or runtime does not support the release floor')
    elif target is None or not 2000 <= target <= min(10000, math.floor(0.9 * sum(min(v, 2000) for v in capacity.values()))):
        raise ValueError('provisional production-sized target required for dry run')
    return config | {'families': families, 'supported_bins': bins, 'target_cells': target,
                     'capacity': None if provisional else capacity,
                     'converged_capacity': None if provisional else {family: reference[family] for family in families},
                     'observed_capacity': capacity if provisional else config['observed_capacity'],
                     'capacity_by_bin': None if provisional else {family: {str(b): reference_bins[family][str(b)]
                         for b in bins[family]} for family in families},
                     'hs_slack': refinement['hs_slack'], 'include_nu': True if provisional else pilot['nu']['include_nu'],
                     'evaluation': config['evaluation'] | {'translation_actions': actions},
                     'release_id': 'golden-v1.2-pre-release' if provisional else config['release_id'],
                     'pilot_bounds': bounds,
                     'qualification_status': 'experimental' if provisional else ('frozen' if dry_run else 'dry-run-ready')}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--reports', type=Path, required=True)
    parser.add_argument('--dry-run', type=Path)
    parser.add_argument('--dry-config', type=Path)
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--target', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    verify_phase0_evidence(config)
    reports = {}
    pilot = json.loads(args.pilot.read_text())
    expected_cells = {row['sample_id']: {'sample_id': row['sample_id'], 'family': family,
        'canonical_hash': row['geometry']['canonical_hash'], 'voxel_sha256': row['geometry']['voxel_sha256']}
        for family in pilot['families'] for row in pilot['details'][family]['solves'] if row['cubic']}
    hashes = {'pilot': digest(args.pilot)}
    paths = {'pilot': args.pilot}
    suites = ['cube', 'symmetry', 'scaling', 'cross-check', 'refinement']
    if not config.get('pre_release', False) or 'laminate' in config['benchmarks']:
        suites.append('laminate')
    for suite in suites:
        path = args.reports / f'{suite}.json'
        payload = json.loads(path.read_text())
        if (payload['suite'] != suite or payload['config'] != config
                or payload.get('implementation_sha256') != implementation_digest()):
            raise ValueError(f'{suite} report configuration mismatch')
        if suite in ('cross-check', 'refinement'):
            cells = payload['cells']
            minimum = (config['cross_check']['minimum_cells'] if suite == 'cross-check'
                       else config['benchmarks']['refinement_cells'])
            ids = [row['sample_id'] for row in cells]
            if (len(ids) < minimum or len(set(ids)) != len(ids)
                    or {row['family'] for row in cells} != set(pilot['families'])
                    or any(expected_cells.get(row['sample_id']) != row for row in cells)
                    or set(ids) != {row['sample_id'] for row in payload['report']['cells']}):
                raise ValueError(f'{suite} cells do not match eligible pilot evidence')
        reports[suite] = payload['report']
        hashes[suite] = digest(path)
        paths[suite] = path
    dry = json.loads(args.dry_run.read_text()) if args.dry_run else None
    if args.dry_run:
        if args.dry_config is None or dry.get('config_sha256') != digest(args.dry_config):
            raise ValueError('dry-run evidence needs its exact configuration')
        hashes['dry_run'] = digest(args.dry_run)
        hashes['dry_config'] = digest(args.dry_config)
        paths['dry_run'] = args.dry_run
        paths['dry_config'] = args.dry_config
    result = finalize(config, pilot, reports, target=args.target, dry_run=dry)
    result['pilot_report_hashes'] = hashes
    if args.evidence and (result['qualification_status'] != 'frozen' or args.evidence.exists()):
        raise ValueError('qualified evidence only available after passing the final dry run')
    if args.dry_config:
        expected = yaml.safe_load(args.dry_config.read_text())
        prior_hashes = {key: value for key, value in hashes.items() if key not in ('dry_run', 'dry_config')}
        if expected.get('qualification_status') != 'dry-run-ready' or expected.get('pilot_report_hashes') != prior_hashes:
            raise ValueError('dry-run configuration must bind the same pilot reports')
        reconstructed = finalize(config, pilot, reports, target=expected['target_cells'])
        reconstructed['pilot_report_hashes'] = prior_hashes
        if expected != reconstructed:
            raise ValueError('dry-run configuration differs from the original pilot decisions')
    with args.output.open('x') as stream:
        yaml.safe_dump(result, stream, sort_keys=False)
    if args.evidence:
        evidence = {'config_sha256': digest(args.output), 'implementation_sha256': implementation_digest(), 'report_hashes': hashes,
                    'report_paths': {name: os.path.relpath(path.resolve(), args.evidence.parent.resolve()) for name, path in paths.items()},
                    'capacity': {'passed': True, 'report_sha256': config['phase0_evidence']['sha256']},
                    'family_inclusion': {'passed': True}, 'solver_verification': {'passed': True},
                    'integrated_dry_run': {'passed': True}, 'time_projection': {'passed': True}}
        with args.evidence.open('x') as stream:
            json.dump(evidence, stream, indent=2)


if __name__ == '__main__':
    main()
