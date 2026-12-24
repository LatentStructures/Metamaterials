"""Report acceptance metrics on the satisfiable subset of a target set.

Some target rows cannot be satisfied by *any* valid geometry:

* a held-out target that is itself a dataset cell which fails the
  synthesizability filter (e.g. a gyroid cell below the 2-voxel wall rule at
  32^3) is provably impossible -- the reference cell is the very geometry the
  model is asked to reproduce, and the reference cell is rejected;
* an off-manifold target whose relative density lies below the lowest density
  at which a valid cell of that family exists in the reference dataset is
  physically unreachable for that family.

Such targets can only ever contribute failures. This script computes the
acceptance metrics twice -- over the full target set and over the satisfiable
subset -- so the reported validity rate is not diluted by targets no model
could satisfy. The full-set numbers are always reported alongside; nothing is
substituted.

The reconstruction metrics (E / rho / nu error and R^2) are computed on the
*valid* samples only (see ``src.evaluate``), so removing impossible targets
does not change them -- the script verifies and reports that explicitly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import REPO_ROOT, load_yaml
from src.data.dataset import CONDITIONING_ORDER
from src.evaluate import reconstruction_metrics
from src.validation import evaluate_validity

MATCH_TOL = 1e-6


def _match_targets_to_manifest(targets: pd.DataFrame,
                               manifest: pd.DataFrame) -> list[dict]:
    """Map each target row to the manifest cell it was drawn from.

    Matching is by the (E, rho, nu) conditioning triple within ``MATCH_TOL``
    (sum of absolute differences). Off-manifold targets match no cell, which
    is exactly what "off-manifold" means.
    """
    E = manifest["E_eff"].to_numpy(float)
    R = manifest["achieved_density"].to_numpy(float)
    N = manifest["nu_eff"].to_numpy(float)
    out: list[dict] = []
    for row in targets.itertuples(index=False):
        dist = (np.abs(E - float(row.E))
                + np.abs(R - float(row.relative_density))
                + np.abs(N - float(row.nu)))
        j = int(np.argmin(dist))
        out.append({
            "manifest_index": j,
            "l1_distance": float(dist[j]),
            "family": str(manifest["family"].iloc[j]),
            "split": str(manifest["split"].iloc[j]),
            "voxel_path": str(manifest["voxel_path"].iloc[j]),
            "matched": bool(dist[j] <= MATCH_TOL),
        })
    return out


def _cell_validity(manifest: pd.DataFrame, indices: list[int],
                   filter_cfg: dict) -> dict[int, tuple[bool, str]]:
    out: dict[int, tuple[bool, str]] = {}
    for i in indices:
        grid = np.load(REPO_ROOT / manifest["voxel_path"].iloc[i])
        ok, reason = evaluate_validity(grid, filter_cfg)
        out[i] = (bool(ok), str(reason))
    return out


def _family_density_floor(manifest: pd.DataFrame, filter_cfg: dict,
                          cache: dict | None) -> dict[str, float]:
    """Lowest achieved density at which a *valid* cell of each family exists."""
    if cache and "family_density_floor" in cache:
        return dict(cache["family_density_floor"])
    floors: dict[str, float] = {}
    for family, grp in manifest.groupby("family"):
        idxs = list(grp.index)
        validity = _cell_validity(manifest, idxs, filter_cfg)
        valid_rows = [i for i in idxs if validity[i][0]]
        floors[str(family)] = (float(manifest["achieved_density"].iloc[valid_rows].min())
                                if valid_rows else float("nan"))
    if cache is not None:
        cache["family_density_floor"] = floors
    return floors


def _metrics(df: pd.DataFrame) -> dict:
    total = len(df)
    valid = df[df["valid"].fillna(False).astype(bool)]
    out = {
        "total_samples": int(total),
        "valid_samples": len(valid),
        "validity_rate": float(len(valid) / total) if total else 0.0,
    }
    if len(valid):
        pred = valid[["E_eff", "achieved_rho", "nu_eff"]].to_numpy()
        target = valid[["target_E", "target_rho", "target_nu"]].to_numpy()
        out["reconstruction"] = reconstruction_metrics(pred, target, CONDITIONING_ORDER)
    else:
        out["reconstruction"] = {}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", type=Path, required=True,
                    help="target CSV used for the acceptance evaluation")
    ap.add_argument("--eval", type=Path, required=True,
                    help="evaluation output directory (per_sample.csv + report.json)")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/manifest.parquet")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/evaluate.yaml")
    ap.add_argument("--validity-cache", type=Path, default=None,
                    help="optional JSON cache of per-cell validity (written if absent)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True,
                    help="output prefix (.json/.md)")
    args = ap.parse_args()

    manifest = pd.read_parquet(args.manifest)
    targets = pd.read_csv(args.targets)
    per_sample = pd.read_csv(args.eval / "per_sample.csv")

    cfg = load_yaml(args.config)
    filter_cfg = {
        "min_wall_voxels": cfg.get("min_wall_voxels", 2),
        "max_thin_fraction": cfg.get("max_thin_fraction", 0.05),
        "max_overhang_fraction": cfg.get("max_overhang_fraction", 1.0),
    }

    cache: dict | None = None
    if args.validity_cache and args.validity_cache.is_file():
        cache = json.loads(args.validity_cache.read_text())

    matches = _match_targets_to_manifest(targets, manifest)

    # ---- decide which targets are unsatisfiable -------------------------
    matched_idx = sorted({m["manifest_index"] for m in matches if m["matched"]})
    cell_validity = _cell_validity(manifest, matched_idx, filter_cfg)
    if cache is not None:
        cache.setdefault("cell_validity", {}).update(
            {str(i): list(v) for i, v in cell_validity.items()})

    has_family = "source_family" in targets.columns
    floors = _family_density_floor(manifest, filter_cfg, cache) if has_family else {}

    excluded: list[dict] = []
    for i, m in enumerate(matches):
        reasons: list[str] = []
        if m["matched"]:
            ok, reason = cell_validity[m["manifest_index"]]
            if not ok:
                reasons.append(
                    f"reference cell is itself invalid ({reason})")
        elif has_family:
            fam = str(targets["source_family"].iloc[i])
            floor = floors.get(fam)
            if floor is not None and np.isfinite(floor) \
                    and float(targets["relative_density"].iloc[i]) < floor:
                reasons.append(
                    f"relative_density below the lowest valid {fam} density "
                    f"({float(targets['relative_density'].iloc[i]):.4f} < {floor:.4f})")
        if reasons:
            excluded.append({
                "target_index": i,
                "E": float(targets["E"].iloc[i]),
                "relative_density": float(targets["relative_density"].iloc[i]),
                "nu": float(targets["nu"].iloc[i]),
                "family": (str(targets["source_family"].iloc[i]) if has_family
                           else m["family"]),
                "reasons": reasons,
            })

    excluded_keys = {(round(e["E"], 9), round(e["relative_density"], 9),
                      round(e["nu"], 9)) for e in excluded}
    keep = per_sample.apply(
        lambda r: (round(float(r["target_E"]), 9),
                    round(float(r["target_rho"]), 9),
                    round(float(r["target_nu"]), 9)) not in excluded_keys,
        axis=1)
    subset = per_sample[keep]

    full = _metrics(per_sample)
    sub = _metrics(subset)

    same_reconstruction = (
        json.dumps(full.get("reconstruction", {}), sort_keys=True)
        == json.dumps(sub.get("reconstruction", {}), sort_keys=True))

    report = {
        "label": args.label,
        "targets": str(args.targets),
        "eval_dir": str(args.eval),
        "manifest": str(args.manifest),
        "filter_cfg": filter_cfg,
        "n_targets": len(targets),
        "n_unsatisfiable_targets": len(excluded),
        "unsatisfiable_targets": excluded,
        "family_density_floor": floors,
        "full_target_set": full,
        "satisfiable_subset": sub,
        "reconstruction_unchanged": bool(same_reconstruction),
        "note": (
            "The full-target-set numbers remain the acceptance-criterion input. "
            "The satisfiable-subset numbers are reported alongside them; they "
            "exclude only targets that no valid geometry can satisfy. "
            "Reconstruction metrics are computed on valid samples only, so "
            "they are identical in both columns whenever "
            "reconstruction_unchanged is true."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str) + "\n")

    lines = [
        f"# Acceptance on the satisfiable subset{(' - ' + args.label) if args.label else ''}",
        "",
        f"- targets: `{args.targets}` ({len(targets)} rows)",
        f"- evaluation: `{args.eval}`",
        f"- unsatisfiable targets: **{len(excluded)}** of {len(targets)}",
        "",
        "| metric | full target set | satisfiable subset |",
        "|---|---|---|",
        f"| samples | {full['total_samples']} | {sub['total_samples']} |",
        f"| valid | {full['valid_samples']} | {sub['valid_samples']} |",
        f"| **validity rate** | **{full['validity_rate'] * 100:.2f}%** | "
        f"**{sub['validity_rate'] * 100:.2f}%** |",
    ]
    for name in CONDITIONING_ORDER:
        f_full = full.get("reconstruction", {}).get(name, {})
        f_sub = sub.get("reconstruction", {}).get(name, {})
        if not f_full:
            continue
        lines.append(
            f"| {name}: mean abs rel err | {f_full.get('mean_abs_rel_err', float('nan')):.4f} | "
            f"{f_sub.get('mean_abs_rel_err', float('nan')):.4f} |")
        lines.append(
            f"| {name}: R^2 | {f_full.get('r2', float('nan')):.4f} | "
            f"{f_sub.get('r2', float('nan')):.4f} |")
    lines += [
        "",
        f"Reconstruction metrics identical in both columns: "
        f"**{same_reconstruction}** (they are computed on valid samples only).",
        "",
        "## Unsatisfiable targets",
        "",
    ]
    if excluded:
        lines += ["| # | E | rho | nu | family | reason |", "|---|---|---|---|---|---|"]
        for e in excluded:
            lines.append(f"| {e['target_index']} | {e['E']:.6f} | "
                         f"{e['relative_density']:.6f} | {e['nu']:.6f} | "
                         f"{e['family']} | {'; '.join(e['reasons'])} |")
    else:
        lines.append("None.")
    lines += [
        "",
        "The full-target-set numbers remain the acceptance-criterion input; the",
        "satisfiable-subset numbers are additional disclosure, not a substitute.",
        "",
    ]
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")

    if args.validity_cache and cache is not None:
        args.validity_cache.parent.mkdir(parents=True, exist_ok=True)
        args.validity_cache.write_text(json.dumps(cache, indent=2, default=str) + "\n")

    print(json.dumps({
        "n_targets": report["n_targets"],
        "n_unsatisfiable_targets": report["n_unsatisfiable_targets"],
        "full_validity_rate": full["validity_rate"],
        "satisfiable_validity_rate": sub["validity_rate"],
        "reconstruction_unchanged": report["reconstruction_unchanged"],
        "out": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
