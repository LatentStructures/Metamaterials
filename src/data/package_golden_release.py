"""Assemble release metadata and bind reviewed gate reports for sealing."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

from src.data.golden_production import digest
from src.data.qualify_golden_release import checksum_entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data-license', type=Path, required=True)
    parser.add_argument('--citation', type=Path, required=True)
    parser.add_argument('--eval', type=Path, required=True)
    parser.add_argument('--gate-reports', type=Path, required=True,
                        help='Directory with G1.json through G12.json, approved by reviewers')
    parser.add_argument('--evidence-out', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load((args.root / 'config_frozen.yaml').read_text())
    if config.get('pre_release') or config.get('qualification_status') != 'frozen':
        raise ValueError('release packaging requires qualified frozen configuration')
    if args.evidence_out.exists() or args.evidence_out.resolve().is_relative_to(args.root.resolve()):
        raise ValueError('evidence output must be a new file outside the staging directory')
    reports = {}
    for i in range(1, 13):
        key = f'G{i}'
        source = args.gate_reports / f'{key}.json'
        report = json.loads(source.read_text())
        if report.get('passed') is not True:
            raise ValueError(f'gate {key} has not passed')
        destination = args.root / 'qa' / source.name
        reports[key] = (source, destination)
    paths = [(args.data_license, args.root / 'LICENSE_DATA'),
             (Path('LICENSE'), args.root / 'LICENSE_CODE'), (args.citation, args.root / 'CITATION.cff')]
    if not args.eval.is_dir() or any(not source.is_file() or dest.exists() for source, dest in [*paths, *reports.values()]) or (args.root / 'eval').exists():
        raise ValueError('missing input or an existing release artifact')
    for source, destination in [*paths, *reports.values()]:
        shutil.copyfile(source, destination)
    shutil.copytree(args.eval, args.root / 'eval')
    entries = checksum_entries(args.root)
    signature = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    evidence = {'staging_sha256': signature, 'gates': {key: {'passed': True,
        'report': str(destination.resolve()), 'sha256': digest(destination)}
        for key, (_, destination) in reports.items()}}
    with args.evidence_out.open('x') as stream:
        json.dump(evidence, stream, indent=2)


if __name__ == '__main__':
    main()
