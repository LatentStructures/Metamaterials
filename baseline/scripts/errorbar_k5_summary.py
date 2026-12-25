"""Error-bar summary for a multi-draw-per-target evaluation pair.

Turns two `src.evaluate` output directories (e.g. physics-on and physics-off,
each sampling the same targets with the same draw count) into one side-by-side
error-bar report: sample-level validity with a 95% normal-approximation
interval, the per-target valid-draw breakdown, and a target-level interval on
the per-target valid fraction. Property errors and R^2 are taken from each
eval's recorded `report.json` (reconstruction over FEA-solved valid samples).

The interval conventions match the historical k5 run (outputs/synthetic_30k):
sample-level CI = p +/- 1.96*sqrt(p*(1-p)/n); target-level CI = mean per-target
valid fraction +/- 1.96*sample-std/sqrt(n_targets).

Usage (run from the repository root, inside the env):

    python baseline/scripts/errorbar_k5_summary.py \
        --label-on v1f_physics_on --label-off v1f_physics_off \
        --eval-on outputs/final_acceptance_v1f/evaluate_v1f_physics_on_synthetic_k5 \
        --eval-off outputs/final_acceptance_v1f/evaluate_v1f_physics_off_synthetic_k5 \
        --out-dir outputs/final_acceptance_v1f/errorbar_k5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

FILE_RE = re.compile(r"sample_t(\d+)_s(\d+)\.npy")
Z = 1.96


def _load_eval(eval_dir: Path) -> dict:
    with (eval_dir / "per_sample.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    with (eval_dir / "report.json").open() as fh:
        report = json.load(fh)
    if not rows:
        raise SystemExit(f"no rows in {eval_dir / 'per_sample.csv'}")

    per_target: dict[int, dict[int, bool]] = {}
    for row in rows:
        m = FILE_RE.match(row["file"])
        if m is None:
            raise SystemExit(f"unparsable sample name: {row['file']}")
        target, draw = int(m.group(1)), int(m.group(2))
        per_target.setdefault(target, {})[draw] = row["valid"] == "True"

    n = len(rows)
    n_valid = sum(1 for row in rows if row["valid"] == "True")
    p = n_valid / n
    half = Z * math.sqrt(p * (1.0 - p) / n)

    fractions = [sum(d.values()) / len(d) for d in per_target.values()]
    draws_per_target = {len(d) for d in per_target.values()}
    if len(draws_per_target) != 1:
        raise SystemExit(f"uneven draws per target: {sorted(draws_per_target)}")
    n_draws = draws_per_target.pop()
    mean_f = sum(fractions) / len(fractions)
    var = sum((f - mean_f) ** 2 for f in fractions) / (len(fractions) - 1)
    target_half = Z * math.sqrt(var / len(fractions))

    breakdown = Counter(round(f * n_draws) for f in fractions)
    fea_failures = sum(
        1 for row in rows if row["valid"] != "True" and row["reason"] == "fea_failed"
    )

    return {
        "eval_dir": str(eval_dir),
        "n_targets": len(per_target),
        "draws_per_target": n_draws,
        "total_samples": n,
        "valid_samples": n_valid,
        "validity_rate": p,
        "ci95_half": half,
        "target_level_mean": mean_f,
        "target_level_ci95_half": target_half,
        "valid_draws_per_target_breakdown": {
            f"{k}/{n_draws}": breakdown[k] for k in sorted(breakdown, reverse=True)
        },
        "fea_failures": fea_failures,
        "reconstruction": {
            prop: {
                "mean_abs_rel_err": report["reconstruction"][prop]["mean_abs_rel_err"],
                "r2": report["reconstruction"][prop]["r2"],
            }
            for prop in ("E", "relative_density", "nu")
        },
    }


def _fmt_pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _arm_row(name: str, s: dict) -> str:
    rec = s["reconstruction"]
    sample_ci = (
        f"[{_fmt_pct(s['validity_rate'] - s['ci95_half'])}, "
        f"{_fmt_pct(s['validity_rate'] + s['ci95_half'])}]"
    )
    target_ci = (
        f"[{_fmt_pct(s['target_level_mean'] - s['target_level_ci95_half'])}, "
        f"{_fmt_pct(s['target_level_mean'] + s['target_level_ci95_half'])}]"
    )
    return (
        f"| {name} | **{_fmt_pct(s['validity_rate'])}** "
        f"({s['valid_samples']}/{s['total_samples']}) | "
        f"{sample_ci} | {target_ci} | "
        f"{s['fea_failures']} | "
        f"{_fmt_pct(rec['E']['mean_abs_rel_err'])} / "
        f"{_fmt_pct(rec['relative_density']['mean_abs_rel_err'])} / "
        f"{_fmt_pct(rec['nu']['mean_abs_rel_err'])} | "
        f"{rec['E']['r2']:.3f} / {rec['relative_density']['r2']:.3f} / "
        f"{rec['nu']['r2']:.3f} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-on", type=Path, required=True)
    ap.add_argument("--eval-off", type=Path, required=True)
    ap.add_argument("--label-on", default="physics_on")
    ap.add_argument("--label-off", default="physics_off")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    on = _load_eval(args.eval_on)
    off = _load_eval(args.eval_off)
    if (on["n_targets"], on["draws_per_target"]) != (
        off["n_targets"],
        off["draws_per_target"],
    ):
        raise SystemExit("arms disagree on target count or draws per target")

    summary = {
        "design": (
            "same targets, draw count, and base seed for both arms; only the "
            "checkpoint (and its validation-selected weights) differs"
        ),
        "ci_conventions": (
            "sample-level: p +/- 1.96*sqrt(p*(1-p)/n); target-level: mean "
            "per-target valid fraction +/- 1.96*sample_std/sqrt(n_targets)"
        ),
        args.label_on: on,
        args.label_off: off,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    md = [
        "# Error bar on the validity rate (corrected targets, corrected proxy)",
        "",
        f"108 targets x {on['draws_per_target']} draws = {on['total_samples']} "
        "samples per arm, base seed 0, `data/targets_synthetic.csv`, real FEA.",
        "The target-level interval treats each target as the independent unit; "
        "the sample-level interval is conditional on these 108 targets.",
        "CI conventions: `summary.json` in this directory.",
        "",
        "| arm | validity | sample-level 95% CI | target-level 95% CI | FEA failures | E / rho / nu mean |err| | E / rho / nu R2 |",
        "|---|---|---|---|---|---|---|",
        _arm_row(args.label_on, on),
        _arm_row(args.label_off, off),
        "",
        "Per-target valid-draw breakdown:",
        "",
        f"- **{args.label_on}**: "
        + ", ".join(
            f"{v} valid {k}" for k, v in on["valid_draws_per_target_breakdown"].items()
        )
        + f" (target-level CI +/- {100 * on['target_level_ci95_half']:.1f} pts)",
        f"- **{args.label_off}**: "
        + ", ".join(
            f"{v} valid {k}" for k, v in off["valid_draws_per_target_breakdown"].items()
        )
        + f" (target-level CI +/- {100 * off['target_level_ci95_half']:.1f} pts)",
        "",
        "Source evals: " + on["eval_dir"] + ", " + off["eval_dir"] + ".",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print(f"wrote {args.out_dir / 'summary.json'} and summary.md")


if __name__ == "__main__":
    main()
