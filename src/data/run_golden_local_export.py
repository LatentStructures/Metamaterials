"""Export an explicitly diagnostic local journal through the dataset writer."""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import yaml

from src.data.golden_production import digest, validate_config
from src.data.golden_release import export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/golden_local_dataset_smoke.yaml'))
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--environment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    report = json.loads(args.report.read_text())
    if (not config.get('local_smoke') or config.get('qualification_status') != 'diagnostic'
            or not report.get('local_smoke') or not report.get('resume_equivalent')
            or report.get('config_sha256') != digest(args.config)):
        raise ValueError('requires matching diagnostic configuration and successful resume evidence')
    validate_config(config, pilot=False, allow_pre_release=True)
    with closing(sqlite3.connect(f'file:{args.journal.resolve()}?mode=ro', uri=True)) as db:
        identity = db.execute('SELECT identity FROM metadata').fetchone()[0]
        if not identity.startswith(f'integrated-dry-run|{digest(args.config)}|{report["implementation_sha256"]}|'):
            raise ValueError('diagnostic journal identity mismatch')
        export(db, config, args.output, config_file=args.config, code_revision=report['implementation_sha256'],
               environment_file=args.environment, pre_release=True)


if __name__ == '__main__':
    main()
