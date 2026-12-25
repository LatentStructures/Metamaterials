"""Select sampler weights on the validation split using hard validity only.

The selection criterion is predeclared: highest validity on the validation
target set, ties broken by preferring ``live`` (the historical default and the
reference the recorded acceptance numbers use) and then the smallest EMA decay
(the shortest averaging window). No FEA is run here -- validity is a property of
the generated grid alone.

Usage:
    python scripts/select_ema_weights.py --arm periodic_physics_on \
        --sample-dir live=outputs/ema_validation/periodic_physics_on_live \
        --sample-dir ema-0.999=outputs/ema_validation/periodic_physics_on_ema0999 \
        --targets data/targets_validation_v1f_90.csv --n-per-target 5 \
        --out outputs/ema_validation/periodic_physics_on_weights.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import REPO_ROOT, load_yaml
from src.validation import evaluate_validity

WEIGHT_ORDER = ["live", "ema-0.9999", "ema-0.9995", "ema-0.999"]


def _rank(weight: str) -> tuple[int, float]:
    """Sort key: live first on ties, then the smallest decay (shortest window)."""
    if weight == "live":
        return (0, 0.0)
    decay = float(weight.removeprefix("ema-"))
    return (1, decay)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, help="label for the training arm")
    ap.add_argument(
        "--sample-dir",
        action="append",
        default=[],
        metavar="WEIGHT=DIR",
        required=True,
        help="sampled-grid directory for one weight choice (repeatable)",
    )
    ap.add_argument(
        "--targets", type=Path, required=True,
        help="the fixed validation CSV used to create every candidate directory",
    )
    ap.add_argument("--n-per-target", type=int, default=5)
    ap.add_argument(
        "--filter-config",
        default="configs/evaluate.yaml",
        help="config holding the hard-validity thresholds",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_yaml(args.filter_config)
    targets_path = args.targets
    if not targets_path.is_absolute():
        targets_path = REPO_ROOT / targets_path
    if not targets_path.is_file():
        raise SystemExit(f"validation target CSV not found: {targets_path}")
    targets = pd.read_csv(targets_path)
    required = {"E", "relative_density", "nu"}
    if not required.issubset(targets.columns):
        raise SystemExit(f"validation CSV must contain columns {sorted(required)}")
    if args.n_per_target < 1:
        raise SystemExit("--n-per-target must be at least 1")
    expected_files = {
        f"sample_t{target:02d}_s{draw:02d}.npy"
        for target in range(len(targets))
        for draw in range(args.n_per_target)
    }
    filter_cfg = {
        "min_wall_voxels": cfg.get("min_wall_voxels", 2),
        "max_thin_fraction": cfg.get("max_thin_fraction", 0.05),
        "max_overhang_fraction": cfg.get("max_overhang_fraction", 1.0),
    }

    results: dict[str, dict] = {}
    for entry in args.sample_dir:
        if "=" not in entry:
            raise SystemExit(f"--sample-dir expects WEIGHT=DIR, got {entry!r}")
        weight, raw_dir = entry.split("=", 1)
        if weight in results:
            raise SystemExit(f"weight {weight!r} was provided more than once")
        sample_dir = Path(raw_dir)
        if not sample_dir.is_absolute():
            sample_dir = REPO_ROOT / sample_dir
        files = sorted(sample_dir.glob("sample_*.npy"))
        if not files:
            raise SystemExit(f"no sample grids found for {weight}: {sample_dir}")
        actual_files = {path.name for path in files}
        if actual_files != expected_files:
            missing = sorted(expected_files - actual_files)[:5]
            extra = sorted(actual_files - expected_files)[:5]
            raise SystemExit(
                f"incomplete/mismatched validation draws for {weight}: "
                f"expected {len(expected_files)} files, found {len(actual_files)}; "
                f"missing={missing}, extra={extra}"
            )
        reasons: dict[str, int] = {}
        n_valid = 0
        for path in files:
            grid = np.load(path)
            ok, reason = evaluate_validity(grid, filter_cfg)
            n_valid += int(ok)
            reasons[reason] = reasons.get(reason, 0) + 1
        results[weight] = {
            "available": True,
            "dir": str(sample_dir),
            "n_samples": len(files),
            "n_valid": n_valid,
            "validity_rate": n_valid / len(files),
            "failure_reasons": dict(sorted(reasons.items())),
        }

    available = {w: r for w, r in results.items() if r.get("available")}
    if not available:
        raise SystemExit(f"no weight choice produced samples for arm {args.arm!r}")
    selected = min(
        available,
        key=lambda w: (-available[w]["validity_rate"], _rank(w)),
    )

    payload = {
        "arm": args.arm,
        "targets": str(targets_path),
        "targets_sha256": hashlib.sha256(targets_path.read_bytes()).hexdigest(),
        "n_targets": len(targets),
        "n_per_target": args.n_per_target,
        "selected_weight": selected,
        "selection_rule": (
            "highest validation validity; ties prefer 'live', then the smallest EMA decay"
        ),
        "filter_config": filter_cfg,
        "weights": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"arm={args.arm} selected_weight={selected}")
    for weight in sorted(results, key=lambda w: WEIGHT_ORDER.index(w) if w in WEIGHT_ORDER else 99):
        r = results[weight]
        if r.get("available"):
            print(
                f"  {weight:12s} validity {r['n_valid']}/{r['n_samples']} "
                f"({r['validity_rate']:.1%})  reasons={r['failure_reasons']}"
            )
        else:
            print(f"  {weight:12s} unavailable: {r['reason']}")


if __name__ == "__main__":
    main()
