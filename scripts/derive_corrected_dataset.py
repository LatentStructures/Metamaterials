"""Derive a *corrected* dataset (v1f) from the existing v1 artifacts -- zero FEA.

The v1 dataset (2,400 cells) carries two measured defects:

1. **296 rows are not synthesizable.** They fail the wall-thickness filter that
   the acceptance criteria are defined against (``min_wall_thickness``), so the
   model is trained to imitate geometries the acceptance test would reject.
2. **Rasterization duplicates.** Only 1,023 of the 2,400 rows are distinct
   grids; the rest are byte-identical voxels that happened to come from
   different parameter draws. One grid contributes up to 54 rows, so a few
   geometries dominate the sampling distribution. Rows that share a grid also
   share their conditioning triple, because ``[E, rho, nu]`` is derived from
   the grid itself (``achieved_density``, ``E_eff``, ``nu_eff``).

This script rebuilds the dataset with those two defects removed, **without
running a single FEA solve**:

* the 296 invalid rows are dropped;
* the surviving grids are re-weighted *within their original split* so each
  split keeps the row count it had in v1 while no single grid is
  over-represented;
* the FEA labels (``C6_*``) and the conditioning vectors are copied verbatim
  from ``data/checkpoints/ckpt_dataset_v2_s0.parquet``, so every label is
  bit-identical to the one that was computed for that geometry.

The output is written to a **new** directory (``data/v1f/`` by default). The v1
files (``data/dataset_*.h5``, ``data/manifest.parquet``) are never modified.

Usage::

    python scripts/derive_corrected_dataset.py --report-only
    python scripts/derive_corrected_dataset.py --out-dir data/v1f
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import REPO_ROOT
from src.data.dataset import ConditioningStats, write_conditioned_hdf5
from src.validation import evaluate_validity

CONDITIONING_COLUMNS = ("E", "relative_density", "nu")


# --------------------------------------------------------------------------- io
def _load_frames(manifest_path: Path, checkpoint_path: Path) -> pd.DataFrame:
    """Manifest joined with the checkpoint's FEA labels, aligned on cell id."""
    manifest = pd.read_parquet(manifest_path).sort_values("cell_id").reset_index(drop=True)
    ckpt = pd.read_parquet(checkpoint_path).sort_values("sample_index").reset_index(drop=True)
    if not np.array_equal(ckpt["sample_index"].to_numpy(), manifest["cell_id"].to_numpy()):
        raise RuntimeError(
            "checkpoint sample_index does not line up with manifest cell_id; "
            "the two artifacts belong to different dataset versions"
        )
    for col in ("achieved_density", "E_eff", "nu_eff"):
        if not np.allclose(ckpt[col].to_numpy(dtype=float),
                           manifest[col].to_numpy(dtype=float), equal_nan=True):
            raise RuntimeError(f"checkpoint/manifest disagree on '{col}'")
    if not bool((ckpt["family"].to_numpy() == manifest["family"].to_numpy()).all()):
        raise RuntimeError("checkpoint/manifest disagree on 'family'")

    c6_cols = [f"C6_{k}" for k in range(36)]
    missing = [c for c in c6_cols if c not in ckpt.columns]
    if missing:
        raise RuntimeError(f"checkpoint is missing FEA label columns: {missing[:3]}...")
    labels = ckpt[c6_cols].to_numpy(dtype=np.float32).reshape(len(ckpt), 6, 6)
    if not np.isfinite(labels).all():
        raise RuntimeError("checkpoint FEA labels contain non-finite values")

    out = manifest.copy()
    out["cond_E"] = ckpt["cond_E"].to_numpy(dtype=float)
    out["cond_relative_density"] = ckpt["cond_relative_density"].to_numpy(dtype=float)
    out["cond_nu"] = ckpt["cond_nu"].to_numpy(dtype=float)
    out["C6"] = list(labels)
    out["source_voxel_name"] = ckpt["voxel_path"].to_numpy()
    return out


def _grid_hashes(df: pd.DataFrame) -> list[str]:
    """Stable content hash of each voxel grid (sha1 of the raw .npy bytes)."""
    hashes: list[str] = []
    for rel in df["voxel_path"]:
        h = hashlib.sha1()
        h.update((REPO_ROOT / rel).read_bytes())
        hashes.append(h.hexdigest())
    return hashes


def _validity(df: pd.DataFrame, filter_cfg: dict,
              cache: Path | None) -> tuple[np.ndarray, list[str]]:
    """Per-row synthesizability, reusing a cache when one is available."""
    if cache is not None and cache.is_file():
        blob = json.loads(cache.read_text())
        if "ok" in blob and len(blob["ok"]) == len(df):
            return np.asarray(blob["ok"], dtype=bool), [str(r) for r in blob["reason"]]
    ok: list[bool] = []
    reasons: list[str] = []
    for rel in df["voxel_path"]:
        grid = np.load(REPO_ROOT / rel)
        good, reason = evaluate_validity(grid, filter_cfg)
        ok.append(bool(good))
        reasons.append(str(reason))
    return np.asarray(ok, dtype=bool), reasons


# ---------------------------------------------------------------------- levers
def _allocate(rows_needed: int, n_grids: int) -> list[int]:
    """Split ``rows_needed`` as evenly as possible over ``n_grids`` grids.

    Every grid contributes at least one row; the surplus is handed out one row
    at a time to the grids that have the fewest rows so far, which yields the
    minimum achievable maximum multiplicity.
    """
    if n_grids == 0:
        return []
    if rows_needed < n_grids:
        raise ValueError(
            f"cannot allocate {rows_needed} rows over {n_grids} grids without "
            "dropping a grid"
        )
    base, extra = divmod(rows_needed, n_grids)
    counts = [base + (1 if i < extra else 0) for i in range(n_grids)]
    return counts


def _select_rows(df: pd.DataFrame, keep_mask: np.ndarray) -> pd.DataFrame:
    return df[keep_mask].reset_index(drop=True)


def _assign_families(targets: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Attach a family to every target by nearest-neighbour match on (E, rho, nu).

    Held-out targets are drawn from dataset cells, so the matching cell (and
    therefore its family) is well defined; the match is reported so a target
    that cannot be attributed stays visible instead of being silently dropped.
    """
    if "source_family" in targets.columns:
        return targets
    E = df["cond_E"].to_numpy(float)
    R = df["cond_relative_density"].to_numpy(float)
    N = df["cond_nu"].to_numpy(float)
    fams = df["family"].to_numpy()
    out = targets.copy()
    assigned = []
    for t_E, t_r, t_n in zip(out["E"], out["relative_density"], out["nu"], strict=True):
        dist = np.abs(E - t_E) + np.abs(R - t_r) + np.abs(N - t_n)
        j = int(np.argmin(dist))
        assigned.append(fams[j] if dist[j] <= 1e-6 else None)
    out["source_family"] = assigned
    unmatched = int(sum(a is None for a in assigned))
    if unmatched:
        print(f"WARNING: {unmatched} acceptance targets could not be attributed "
              "to a dataset cell and are excluded from the coverage report")
    return out


def _coverage(df: pd.DataFrame, targets: pd.DataFrame,
              split: str = "train") -> dict:
    """How well the split's achieved densities cover a target set.

    A target is *covered* when its relative density lies inside the density
    range the split actually spans for that family; ``max_gap`` is the largest
    distance from a target density to the nearest training density.
    """
    train = df[df["split"] == split]
    rows = []
    for fam, grp in targets.groupby("source_family"):
        fam_rho = np.sort(train.loc[train["family"] == fam, "achieved_density"].to_numpy())
        if len(fam_rho) == 0:
            rows.append({"family": fam, "n_targets": len(grp), "covered": 0,
                         "max_gap": None, "min_train_rho": None, "max_train_rho": None})
            continue
        gaps = []
        covered = 0
        for rho in grp["relative_density"].to_numpy():
            pos = int(np.searchsorted(fam_rho, rho))
            lo = fam_rho[pos - 1] if pos > 0 else fam_rho[0]
            hi = fam_rho[pos] if pos < len(fam_rho) else fam_rho[-1]
            gaps.append(float(min(abs(rho - lo), abs(rho - hi))))
            if fam_rho[0] - 1e-9 <= rho <= fam_rho[-1] + 1e-9:
                covered += 1
        rows.append({
            "family": fam,
            "n_targets": len(grp),
            "covered": int(covered),
            "max_gap": float(max(gaps)),
            "min_train_rho": float(fam_rho[0]),
            "max_train_rho": float(fam_rho[-1]),
        })
    return {"per_family": rows, "n_train_rows": len(train)}


def _build_report(df: pd.DataFrame, keep_mask: np.ndarray,
                  floors: dict[str, float]) -> dict:
    kept = df[keep_mask]
    grid_counts = kept.groupby("grid_hash").size()
    per_split = {}
    for split, grp in kept.groupby("split"):
        per_split[split] = {
            "rows": len(grp),
            "unique_grids": int(grp["grid_hash"].nunique()),
            "max_rows_per_grid": int(grp.groupby("grid_hash").size().max()),
            "per_family_rows": {k: int(v) for k, v in
                                grp["family"].value_counts().sort_index().items()},
        }
    return {
        "rows": len(kept),
        "unique_grids": int(kept["grid_hash"].nunique()),
        "validity_rate": 1.0,
        "max_rows_per_grid": int(grid_counts.max()) if len(grid_counts) else 0,
        "mean_rows_per_grid": float(grid_counts.mean()) if len(grid_counts) else 0.0,
        "grids_with_ge5_rows": int((grid_counts >= 5).sum()),
        "per_family_rows": {k: int(v) for k, v in
                            kept["family"].value_counts().sort_index().items()},
        "per_split": per_split,
        "achieved_density": {
            "min": float(kept["achieved_density"].min()),
            "max": float(kept["achieved_density"].max()),
            "mean": float(kept["achieved_density"].mean()),
        },
        "E_eff_mean": float(kept["E_eff"].mean()),
        "nu_eff_mean": float(kept["nu_eff"].mean()),
    }


# ------------------------------------------------------------------- main flow
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/manifest.parquet")
    ap.add_argument("--checkpoint", type=Path,
                    default=REPO_ROOT / "data/checkpoints/ckpt_dataset_v2_s0.parquet")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/evaluate.yaml")
    ap.add_argument("--validity-cache", type=Path,
                    default=REPO_ROOT / "outputs/audit/validity_cache_v1.json")
    ap.add_argument("--floors", type=str, default="",
                    help="JSON dict of per-family minimum achieved density, e.g. "
                         "'{\"gyroid\": 0.24}'; empty means no density floor")
    ap.add_argument("--targets", type=Path, default=REPO_ROOT / "data/targets_test_50.csv")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/v1f")
    ap.add_argument("--report", type=Path,
                    default=REPO_ROOT / "outputs/audit/dataset_v1f_derivation.json")
    ap.add_argument("--report-only", action="store_true",
                    help="compute and report the lever table without writing data")
    args = ap.parse_args()

    from src.config import load_yaml  # local import keeps the module import cheap
    cfg = load_yaml(args.config)
    filter_cfg = {
        "min_wall_voxels": cfg.get("min_wall_voxels", 2),
        "max_thin_fraction": cfg.get("max_thin_fraction", 0.05),
        "max_overhang_fraction": cfg.get("max_overhang_fraction", 1.0),
    }
    floors = json.loads(args.floors) if args.floors else {}

    df = _load_frames(args.manifest, args.checkpoint)
    df["grid_hash"] = _grid_hashes(df)
    ok, reasons = _validity(df, filter_cfg, args.validity_cache)
    df["valid"] = ok
    df["invalid_reason"] = reasons

    v1_rows = len(df)
    v1_unique = int(df["grid_hash"].nunique())
    v1_valid = int(ok.sum())

    keep = ok.copy()
    for fam, floor in floors.items():
        fam_mask = df["family"].to_numpy() == fam
        keep &= ~(fam_mask & (df["achieved_density"].to_numpy() < float(floor)))

    report = {
        "filter_cfg": filter_cfg,
        "floors": floors,
        "v1": {
            "rows": v1_rows,
            "valid_rows": v1_valid,
            "validity_rate": v1_valid / v1_rows,
            "unique_grids": v1_unique,
            "max_rows_per_grid": int(df.groupby("grid_hash").size().max()),
            "per_family_validity": {
                fam: float(g["valid"].mean()) for fam, g in df.groupby("family")
            },
        },
        "corrected": _build_report(df, keep, floors),
    }

    targets = _assign_families(pd.read_csv(args.targets), df)
    report["coverage_of_acceptance_targets"] = {
        "v1": _coverage(df, targets),
        "corrected": _coverage(df[keep], targets),
    }

    # ---- balanced re-weighting: keep v1's split x family row counts ------
    # The multiplicity of each grid is evened out *within* a (split, family)
    # cell, so the corrected dataset keeps v1's row count, split sizes and
    # family balance exactly. Only two things change with respect to v1: no
    # row is invalid any more, and the per-grid multiplicity follows an even
    # distribution instead of the rasterization collision process.
    v1_cell_counts = df.groupby(["split", "family"]).size().to_dict()
    plan: dict[str, dict[str, list[int]]] = {}
    for (split, fam), grp in df[keep].groupby(["split", "family"]):
        grids = sorted(grp["grid_hash"].unique())
        plan.setdefault(split, {})[fam] = _allocate(
            int(v1_cell_counts[(split, fam)]), len(grids))
    report["allocation"] = {
        split: {
            "target_rows": int(sum(v1_cell_counts[(split, f)] for f in plan[split])),
            "unique_grids": int(sum(len(plan[split][f]) for f in plan[split])),
            "max_rows_per_grid": int(max(max(c) for c in plan[split].values())),
            "per_family": {
                f: {
                    "target_rows": int(v1_cell_counts[(split, f)]),
                    "unique_grids": len(plan[split][f]),
                    "max_rows_per_grid": int(max(plan[split][f])),
                }
                for f in plan[split]
            },
        }
        for split in plan
    }
    report["balanced_rows"] = int(sum(sum(sum(c) for c in fams.values())
                                      for fams in plan.values()))
    report["v1_rows_per_split_family"] = {f"{s}/{fam}": int(n)
                                          for (s, fam), n in v1_cell_counts.items()}

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))
    if args.report_only:
        return

    # ---- write the corrected dataset --------------------------------------
    out_dir = REPO_ROOT / args.out_dir if not args.out_dir.is_absolute() else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    selected: list[int] = []
    for (split, fam), grp in df[keep].groupby(["split", "family"]):
        grids = sorted(grp["grid_hash"].unique())
        counts = plan[split][fam]
        by_grid = {g: list(grp.index[grp["grid_hash"].to_numpy() == g]) for g in grids}
        for g, n in zip(grids, counts, strict=True):
            src_rows = by_grid[g]
            # All rows of a grid are byte-identical voxels carrying identical
            # FEA labels (the conditioning is derived from the grid itself),
            # so any of them can stand in for the grid. The lowest cell id is
            # used as the canonical representative to keep the derivation
            # deterministic, and the row is repeated to reach the multiplicity.
            selected.extend([src_rows[0]] * n)
    selected = sorted(selected)
    if len(selected) != report["balanced_rows"]:
        raise RuntimeError("allocation produced an inconsistent number of rows")
    if not bool(ok[selected].all()):
        raise RuntimeError(
            "the corrected dataset would contain a row that fails the "
            "synthesizability filter"
        )

    sub = df.loc[selected].reset_index(drop=True)

    raw_cond = np.stack([
        sub["cond_E"].to_numpy(float),
        sub["cond_relative_density"].to_numpy(float),
        sub["cond_nu"].to_numpy(float),
    ], axis=1)
    train_mask = (sub["split"].to_numpy() == "train")
    stats = ConditioningStats(
        mean=raw_cond[train_mask].mean(axis=0),
        std=raw_cond[train_mask].std(axis=0) + 1e-8,
    )
    stats.mean = stats.mean.astype(np.float32)
    stats.std = stats.std.astype(np.float32)

    meta_dtype = np.dtype([
        ("family", "S16"),
        ("target_density", "f4"),
        ("shape_parameter", "f4"),
        ("achieved_density", "f4"),
        ("E_eff", "f4"),
        ("nu_eff", "f4"),
        ("valid", "u1"),
    ])

    manifest_rows = []
    for split in ("train", "val", "test"):
        idxs = [i for i in range(len(sub)) if sub["split"].iloc[i] == split]
        if not idxs:
            continue
        vox = np.stack([np.load(REPO_ROOT / sub["voxel_path"].iloc[i]) for i in idxs])
        cond = raw_cond[idxs]
        stiff = np.stack([sub["C6"].iloc[i] for i in idxs])
        meta = np.zeros(len(idxs), dtype=meta_dtype)
        for k, i in enumerate(idxs):
            row = sub.iloc[i]
            meta[k]["family"] = str(row["family"]).encode("utf-8")
            meta[k]["target_density"] = float(row["target_density"])
            meta[k]["shape_parameter"] = float(row["shape_parameter"])
            meta[k]["achieved_density"] = float(row["achieved_density"])
            meta[k]["E_eff"] = float(row["E_eff"])
            meta[k]["nu_eff"] = float(row["nu_eff"])
            meta[k]["valid"] = 1
        h5_path = out_dir / f"dataset_{split}.h5"
        write_conditioned_hdf5(h5_path, vox, stats.normalize(cond),
                                stiffness=stiff, metadata=meta, stats=stats, chunk=64)
        for i in idxs:
            row = sub.iloc[i]
            manifest_rows.append({
                "cell_id": len(manifest_rows),
                "split": split,
                "family": str(row["family"]),
                "achieved_density": float(row["achieved_density"]),
                "target_density": float(row["target_density"]),
                "shape_parameter": float(row["shape_parameter"]),
                "E_eff": float(row["E_eff"]),
                "nu_eff": float(row["nu_eff"]),
                "fea_time_s": float(row["fea_time_s"]),
                "voxel_path": str(row["voxel_path"]),
                "hdf5_path": str((out_dir / f"dataset_{split}.h5").relative_to(REPO_ROOT)),
                "source_cell_id": int(row["cell_id"]),
                "grid_hash": str(row["grid_hash"]),
            })
        print(f"wrote {h5_path}: {len(idxs)} samples")

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_parquet(out_dir / "manifest.parquet", index=False)
    print(f"wrote {out_dir / 'manifest.parquet'}: {len(manifest)} rows")

    # ---- leakage check ----------------------------------------------------
    by_split: dict[str, set] = defaultdict(set)
    for split, grp in manifest.groupby("split"):
        by_split[split] = set(grp["grid_hash"])
    names = sorted(by_split)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = by_split[names[i]] & by_split[names[j]]
            if overlap:
                raise RuntimeError(
                    f"grid leakage between '{names[i]}' and '{names[j]}': "
                    f"{len(overlap)} shared grids"
                )
    print("cross-split duplicate check: 0 duplicate grids across splits")

    report["written"] = {
        "out_dir": str(out_dir),
        "rows": len(manifest),
        "unique_grids": int(manifest["grid_hash"].nunique()),
        "per_split_rows": {k: int(v) for k, v in
                           manifest["split"].value_counts().sort_index().items()},
        "conditioning_mean": [float(x) for x in stats.mean],
        "conditioning_std": [float(x) for x in stats.std],
    }
    args.report.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
