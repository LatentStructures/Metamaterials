"""Compare training-grid and generated validity in shared density bins.

Uses the same periodic synthesizability filter as evaluation and reweights the
training rates to the generated target-density bin counts. Does not run FEA.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import REPO_ROOT, load_yaml
from src.validation import evaluate_validity

LOG = logging.getLogger(__name__)


def _bin_index(rho: float, edges: list[float]) -> int | None:
    for i, (lo, hi) in enumerate(pairwise(edges)):
        if lo <= rho < hi or (i == len(edges) - 2 and rho == hi):
            return i
    return None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-csv", type=Path,
                        default=REPO_ROOT / "outputs/acceptance_30k/evaluate_live/per_sample.csv")
    parser.add_argument("--out", type=Path,
                        default=REPO_ROOT / "outputs/data_generated_validity.json")
    args = parser.parse_args()
    cfg = load_yaml(REPO_ROOT / "configs/evaluate.yaml")
    manifest = pd.read_parquet(REPO_ROOT / "data/manifest.parquet")
    samples = pd.read_csv(args.samples_csv)
    edges = [0.1, 0.25, 0.4, 0.6]

    data_rows = []
    train_rows = manifest.loc[manifest["split"] == "train"]
    for row_index, row in enumerate(train_rows.itertuples(index=False), 1):
        rho = float(row.achieved_density)
        bin_id = _bin_index(rho, edges)
        if bin_id is None:
            continue
        voxel_path = Path(row.voxel_path)
        grid = np.load(voxel_path if voxel_path.is_absolute() else REPO_ROOT / voxel_path)
        valid, reason = evaluate_validity(grid, cfg)
        data_rows.append({"family": row.family, "bin": bin_id,
                          "valid": valid, "reason": reason})
        if row_index % 250 == 0:
            LOG.info("checked %d/%d training grids", row_index, len(train_rows))

    samples["bin"] = samples["achieved_rho"].map(lambda v: _bin_index(float(v), edges))
    samples = samples.loc[samples["bin"].notna()].copy()
    generated_by_bin = samples.groupby("bin").agg(
        n=("valid", "size"), valid_rate=("valid", "mean"))
    data_frame = pd.DataFrame(data_rows)
    data_by_bin = data_frame.groupby("bin").agg(
        n=("valid", "size"), valid_rate=("valid", "mean"),
        failures=("reason", lambda x: int((x != "ok").sum())))
    weighted_data = sum(float(group.n) * float(data_by_bin.loc[index, "valid_rate"])
                        for index, group in generated_by_bin.iterrows())
    result = {
        "filter": "src.validation.evaluate_validity with configs/evaluate.yaml",
        "density_bin_edges": edges,
        "training_cells_in_band": len(data_frame),
        "generated_draws_in_band": len(samples),
        "training_rate_reweighted_to_generated_bin_counts": weighted_data / len(samples),
        "training_by_bin": {
            str(int(i)): {"n": int(r.n), "valid_rate": float(r.valid_rate),
                          "failures": int(r.failures)}
            for i, r in data_by_bin.iterrows()},
        "generated_by_bin": {
            str(int(i)): {"n": int(r.n), "valid_rate": float(r.valid_rate)}
            for i, r in generated_by_bin.iterrows()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
