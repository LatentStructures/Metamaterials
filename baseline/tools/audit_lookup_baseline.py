"""Validity-aware 1-NN baseline for the matched V1f evaluation targets.

This is a property-space retrieval baseline, not a generative model. It retrieves
the nearest V1f training row using Euclidean distance after per-property
standardization by the V1f training-set standard deviations, then applies the
same voxel validity filter used by evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import REPO_ROOT, load_yaml
from src.validation import evaluate_validity

TARGET_COLUMNS = ["E", "relative_density", "nu"]
PREDICTION_COLUMNS = ["E_eff", "achieved_rho", "nu_eff"]
EVALUATIONS = {
    "heldout": {
        "targets": "data/targets_test_50.csv",
        "physics_on": "outputs/final_acceptance_v1f/evaluate_v1f_physics_on/per_sample.csv",
        "physics_off": "outputs/final_acceptance_v1f/evaluate_v1f_physics_off/per_sample.csv",
    },
    "off_manifold": {
        "targets": "data/targets_synthetic.csv",
        "physics_on": "outputs/final_acceptance_v1f/evaluate_v1f_physics_on_synthetic/per_sample.csv",
        "physics_off": "outputs/final_acceptance_v1f/evaluate_v1f_physics_off_synthetic/per_sample.csv",
    },
}


def _metrics(target: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> dict:
    if not mask.any():
        return dict.fromkeys(("mae", "mean_relative_error", "r2"))
    truth = target[mask]
    estimate = prediction[mask]
    residual = truth - estimate
    total = np.square(truth - truth.mean(axis=0)).sum(axis=0)
    unexplained = np.square(residual).sum(axis=0)
    r2 = np.divide(
        unexplained,
        total,
        out=np.full_like(total, np.nan, dtype=float),
        where=total > 0,
    )
    return {
        "mae": np.abs(residual).mean(axis=0).tolist(),
        "mean_relative_error": (
            np.abs(residual) / np.maximum(np.abs(truth), 1e-12)
        ).mean(axis=0).tolist(),
        "r2": (1.0 - r2).tolist(),
    }


def _read_training_data(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5:
        cvec = h5["conditioning_vector"]
        mean = np.asarray(cvec.attrs["mean"], dtype=float)
        std = np.asarray(cvec.attrs["std"], dtype=float)
        conditions = cvec[...].astype(float) * std + mean
        voxels = h5["voxels"][...]
    return conditions, std, voxels


def run_audit(out_path: Path) -> dict:
    train_path = REPO_ROOT / "data/v1f/dataset_train.h5"
    train_conditions, train_std, train_voxels = _read_training_data(train_path)
    filter_config = load_yaml(REPO_ROOT / "configs/evaluate.yaml")
    output = {
        "baseline": "unconstrained 1-NN in standardized [E, relative_density, nu]",
        "train_split": "V1f",
        "train_rows": len(train_conditions),
        "distance": "Euclidean after dividing each property difference by V1f train std",
        "validity_filter": "src.validation.evaluate_validity with configs/evaluate.yaml",
        "metric_order": ["E", "relative_density", "nu"],
        "evaluations": {},
    }
    validity_cache: dict[int, tuple[bool, str]] = {}

    for set_name, files in EVALUATIONS.items():
        targets_df = pd.read_csv(REPO_ROOT / files["targets"])
        targets = targets_df[TARGET_COLUMNS].to_numpy(float)
        distances = np.square(
            (targets[:, None, :] - train_conditions[None, :, :]) / train_std
        ).sum(axis=2)
        indices = distances.argmin(axis=1)
        retrieved = train_conditions[indices]
        for idx in np.unique(indices):
            index = int(idx)
            validity_cache.setdefault(
                index,
                evaluate_validity(train_voxels[index], filter_config),
            )
        lookup_valid = np.asarray([validity_cache[int(i)][0] for i in indices])
        result = {
            "target_count": len(targets),
            "nearest_train_row_unique_count": int(np.unique(indices).size),
            "retrieved_valid_count": int(lookup_valid.sum()),
            "retrieved_valid_rate": float(lookup_valid.mean()),
            "lookup_all_metrics": _metrics(targets, retrieved, np.ones(len(targets), bool)),
            "lookup_valid_only_metrics": _metrics(targets, retrieved, lookup_valid),
            "model": {},
        }
        if "source_family" in targets_df:
            with h5py.File(train_path, "r") as h5:
                families = h5["metadata"]["family"][indices].astype("U")
            result["nearest_family_matches_source_count"] = int(
                np.sum(families == targets_df["source_family"].astype(str).to_numpy())
            )

        for arm in ("physics_on", "physics_off"):
            predictions_df = pd.read_csv(REPO_ROOT / files[arm])
            prediction = predictions_df[PREDICTION_COLUMNS].to_numpy(float)
            model_valid = predictions_df["valid"].astype(str).str.lower().isin(
                ("true", "1", "yes")
            ).to_numpy()
            result["model"][arm] = {
                "valid_count": int(model_valid.sum()),
                "valid_rate": float(model_valid.mean()),
                "valid_only_metrics": _metrics(targets, prediction, model_valid),
            }
        output["evaluations"][set_name] = result

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "outputs/audit_lookup_baseline.json",
    )
    args = parser.parse_args()
    print(json.dumps(run_audit(args.out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
