"""Run or resume the golden production journal using resolved pilot evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from src.data.golden_production import (
    digest,
    implementation_digest,
    open_journal,
    run,
    validate_config,
)
from src.data.golden_release import export


def verify_production_evidence(config: dict, config_path: Path, evidence_path: Path) -> dict:
    if config.get('qualification_status') != 'frozen' or config.get('local_smoke'):
        raise ValueError('production requires a qualified frozen configuration')
    evidence = json.loads(evidence_path.read_text())
    if evidence.get('implementation_sha256') != implementation_digest():
        raise ValueError('pilot evidence implementation differs from production code')
    hashes = evidence.get('report_hashes')
    paths = evidence.get('report_paths') or {}
    required = {'pilot', 'cube', 'symmetry', 'laminate', 'scaling', 'cross-check', 'refinement', 'dry_run', 'dry_config'}
    if hashes != config.get('pilot_report_hashes') or not hashes or set(hashes) != required or set(paths) != required:
        raise ValueError('pilot report identity mismatch')
    for name, filename in paths.items():
        path = evidence_path.parent / filename
        if not path.is_file() or digest(path) != hashes[name]:
            raise ValueError(f'pilot report missing or changed: {name}')
    for key in ('capacity', 'family_inclusion', 'solver_verification', 'integrated_dry_run', 'time_projection'):
        if evidence.get(key, {}).get('passed') is not True:
            raise ValueError(f'pilot evidence missing or failed: {key}')
    if evidence.get('config_sha256') != digest(config_path):
        raise ValueError('pilot evidence must bind the frozen configuration')
    phase0 = config['phase0_evidence']
    capacity_report = Path(phase0['report_path'])
    if (not capacity_report.is_file() or digest(capacity_report) != phase0['sha256']
            or evidence['capacity']['report_sha256'] != phase0['sha256']):
        raise ValueError('phase 0 capacity report missing or changed')
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--journal', required=True, type=Path)
    parser.add_argument('--environment', required=True, type=Path)
    parser.add_argument('--evidence', required=True, type=Path)
    parser.add_argument('--code-revision', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--export', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    validate_config(config, pilot=False)
    verify_production_evidence(config, args.config, args.evidence)
    source = Path(__file__).resolve().parents[1]
    fingerprint = hashlib.sha256()
    for path in sorted(source.rglob('*.py')):
        fingerprint.update(str(path.relative_to(source)).encode())
        fingerprint.update(path.read_bytes())
    identity = '|'.join((digest(args.config), digest(args.environment), digest(args.evidence), args.code_revision, fingerprint.hexdigest()))
    if args.export and args.export.exists():
        raise FileExistsError(args.export)
    with open_journal(args.journal, identity, args.resume) as db:
        run(config, db, pilot=False)
        if args.export:
            export(db, config, args.export, config_file=args.config,
                   environment_file=args.environment, code_revision=args.code_revision)


if __name__ == '__main__':
    main()
