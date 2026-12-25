"""Generate a bounded experimental dataset under the DL-6 pre-release decision."""
from __future__ import annotations

import argparse
import hashlib
from contextlib import closing
from pathlib import Path

import yaml

from src.data.golden_production import digest, open_journal, run, validate_config
from src.data.golden_release import export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--journal', required=True, type=Path)
    parser.add_argument('--environment', required=True, type=Path)
    parser.add_argument('--code-revision', required=True)
    parser.add_argument('--attempt-limit', required=True, type=int)
    parser.add_argument('--export', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if not config.get('pre_release') or config.get('qualification_status') != 'experimental':
        raise ValueError('requires finalized experimental configuration')
    validate_config(config, pilot=False, allow_pre_release=True)
    if args.attempt_limit < 1 or args.attempt_limit > 10 * config['target_cells']:
        raise ValueError('attempt limit outside configured budget')
    if args.export.exists() or args.export.resolve() == Path('data/golden').resolve():
        raise ValueError('pre-release requires a fresh separate output directory')
    fingerprint = hashlib.sha256()
    for path in sorted(Path('src').rglob('*.py')):
        fingerprint.update(path.as_posix().encode())
        fingerprint.update(path.read_bytes())
    identity = '|'.join(('pre-release', digest(args.config), digest(args.environment),
                         args.code_revision, fingerprint.hexdigest()))
    with closing(open_journal(args.journal, identity, args.resume)) as db:
        run(config, db, pilot=False, attempt_limit=args.attempt_limit)
        export(db, config, args.export, config_file=args.config,
               code_revision=args.code_revision, environment_file=args.environment, pre_release=True)


if __name__ == '__main__':
    main()
