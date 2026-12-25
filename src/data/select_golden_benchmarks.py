"""Select reproducible stratified cross-check and refinement pilot manifests."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict, deque
from pathlib import Path

import yaml


def select(rows: list[dict], count: int, families: list[str]) -> list[dict]:
    queues = defaultdict(list)
    for row in rows:
        if row['family'] in families:
            queues[row['family']].append(row)
    if set(queues) != set(families) or count < len(families) or len(rows) < count:
        raise ValueError('insufficient pilot cells for required coverage')
    groups = [deque(sorted(queues[f], key=lambda row: row['sample_id'])) for f in sorted(families)]
    result = []
    while len(result) < count and any(groups):
        for group in groups:
            if group:
                result.append(group.popleft())
            if len(result) == count:
                break
    if len(result) != count or len({r['sample_id'] for r in result}) != count:
        raise ValueError('insufficient distinct pilot cells')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--pilot-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    pilot = json.loads((args.pilot_dir / 'pilot.json').read_text())
    rows = json.loads((args.pilot_dir / 'cells.json').read_text())
    families = pilot['families']
    if not families:
        raise ValueError('no pilot families eligible for comparison')
    if args.output.exists():
        raise FileExistsError(args.output)
    selections = {}
    for name, minimum in [('cross-check', config['cross_check']['minimum_cells']),
                          ('refinement', config['benchmarks']['refinement_cells'])]:
        picks = select(rows, minimum, families)
        selections[name] = [row | {'grid': os.path.relpath(args.pilot_dir / row['grid'], args.output)} for row in picks]
    args.output.mkdir(parents=True)
    for name, picks in selections.items():
        (args.output / f'{name}.json').write_text(json.dumps(picks, indent=2))


if __name__ == '__main__':
    main()
