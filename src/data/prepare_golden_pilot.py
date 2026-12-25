"""Prepare a bounded pilot configuration from the Phase 0 geometry report."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from src.data.golden_production import digest
from src.data.probe_golden_capacity import _implementation_digest


def prepare(draft: dict, report: dict, *, report_hash: str, workers: int,
            threads: int, recipes_per_bin: int, solves_per_family: int,
            pre_release: bool, report_path: Path | None = None) -> dict:
    if report['resolution'] != 64 or report['master_seed'] != draft['master_seed']:
        raise ValueError('Phase 0 report does not match the pilot configuration')
    if not pre_release:
        if not report['capacity_total_is_converged']:
            raise ValueError('qualified pilot requires converged capacity')
        if report.get('implementation_sha256') != _implementation_digest()[0]:
            raise ValueError('capacity evidence must match the corrected geometry implementation')
        if not report.get('v4_fixture_report', {}).get('all_expected'):
            raise ValueError('capacity evidence requires passing V4 fixtures')
    if min(workers, threads, recipes_per_bin, solves_per_family) < 1:
        raise ValueError('positive pilot budgets and worker settings required')
    if not pre_release and (recipes_per_bin, solves_per_family) != (100, 30):
        raise ValueError('qualified pilot requires the contract sample size')
    eps = report['v4_selected_eps_open']
    families = report['families']
    screening = report.get('random_field_screening')
    if 'sym_random_field' in families and (not screening or not 0 <= screening['five_family_capacity'] < 2000):
        raise ValueError('random field requires recorded five-family shortfall screening')
    config = draft | {
        'families': families, 'eps_open': eps,
        'pre_release': pre_release,
        'phase0_evidence': {'sha256': report_hash, 'converged': report['capacity_total_is_converged'],
                            'candidate_counts': report['candidate_counts']},
        'observed_capacity': report['family_observed_count_at_last_doubling'],
        'observed_by_bin': report['retained_by_family_density_bin_tau_eps']['0.02'][str(eps)],
        'pilot': {'recipes_per_bin': recipes_per_bin, 'solves_per_family': solves_per_family},
        'solver': draft['solver'] | {'workers': workers, 'threads_per_worker': threads},
    }
    if report_path is not None:
        config['phase0_evidence']['report_path'] = str(report_path)
    if screening:
        config['five_family_converged_capacity'] = screening['five_family_capacity']
        config['random_field'] = screening['random_field']
        config['phase0_evidence']['random_field_screening'] = screening
    if pre_release:
        config['cross_check'] = draft['cross_check'] | {'minimum_cells': len(families)}
        config['benchmarks'] = draft['benchmarks'] | {'refinement_cells': len(families)}
    else:
        config['capacity'] = report['family_capacity_at_selected_eps_tau_0.02']
        config['capacity_by_bin'] = report['family_capacity_by_bin_at_saturation']
        if set(config['capacity_by_bin']) != set(families) or any(
                sum(config['capacity_by_bin'][family].values()) != config['capacity'][family]
                for family in families):
            raise ValueError('capacity bins must reconcile with first saturation counts')
        config['five_family_converged_capacity'] = (screening['five_family_capacity'] if screening else
                                                   sum(min(v, 2000) for v in config['capacity'].values()))
    return config


def verify_phase0_evidence(config: dict) -> None:
    """Reconcile the bound report with the actual decisions used by the pilot."""
    evidence = config['phase0_evidence']
    path = Path(evidence['report_path'])
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != evidence['sha256']:
        raise ValueError('Phase 0 report hash mismatch')
    report = json.loads(content)
    expected = prepare(config, report, report_hash=evidence['sha256'],
        workers=config['solver']['workers'], threads=config['solver']['threads_per_worker'],
        recipes_per_bin=config['pilot']['recipes_per_bin'], solves_per_family=config['pilot']['solves_per_family'],
        pre_release=config.get('pre_release', False), report_path=path)
    keys = ('phase0_evidence', 'families', 'eps_open', 'observed_capacity', 'observed_by_bin',
            'capacity', 'capacity_by_bin', 'five_family_converged_capacity')
    if any(config.get(key) != expected.get(key) for key in keys):
        raise ValueError('pilot configuration decisions differ from bound Phase 0 report')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft', type=Path, default=Path('configs/golden_phase1.yaml'))
    parser.add_argument('--phase0', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--recipes-per-bin', type=int, default=100)
    parser.add_argument('--solves-per-family', type=int, default=30)
    parser.add_argument('--pre-release', action='store_true')
    args = parser.parse_args()
    config = prepare(yaml.safe_load(args.draft.read_text()), json.loads(args.phase0.read_text()),
                     report_hash=digest(args.phase0), workers=args.workers, threads=args.threads,
                     recipes_per_bin=args.recipes_per_bin, solves_per_family=args.solves_per_family,
                     pre_release=args.pre_release, report_path=args.phase0.resolve())
    with args.output.open('x') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)


if __name__ == '__main__':
    main()
