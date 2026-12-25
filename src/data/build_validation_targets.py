"""Build a fixed target CSV from the dataset validation split."""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.config import CONDITIONING_ORDER, REPO_ROOT


def validation_targets(
    dataset_path: Path, *, n_targets: int = 90, seed: int = 0
) -> pd.DataFrame:
    """Sample unique, raw-scale conditioning triples from a validation HDF5 file."""
    with h5py.File(dataset_path, "r") as h5:
        if "conditioning_vector" not in h5:
            raise ValueError(f"{dataset_path} has no conditioning_vector dataset")
        values = np.asarray(h5["conditioning_vector"], dtype=np.float64)
        order = tuple(
            item.decode() if isinstance(item, bytes) else str(item)
            for item in np.asarray(h5["conditioning_order"])
        )
        if order != tuple(CONDITIONING_ORDER):
            raise ValueError(
                f"conditioning order {order} does not match {CONDITIONING_ORDER}"
            )
        stats = h5["conditioning_vector"].attrs
        if "mean" not in stats or "std" not in stats:
            raise ValueError("conditioning_vector is missing mean/std normalization attrs")
        mean = np.asarray(stats["mean"], dtype=np.float64)
        std = np.asarray(stats["std"], dtype=np.float64)

    if values.ndim != 2 or values.shape[1] != len(CONDITIONING_ORDER):
        raise ValueError(f"expected an (N, 3) conditioning matrix; got {values.shape}")
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("conditioning normalization statistics must be finite and positive")

    raw = values * std + mean
    if not np.isfinite(raw).all():
        raise ValueError("validation conditioning values contain non-finite entries")
    unique = np.unique(raw.astype(np.float32), axis=0)
    if not 0 < n_targets <= len(unique):
        raise ValueError(
            f"requested {n_targets} unique validation targets, but only {len(unique)} exist"
        )
    selected = np.random.default_rng(seed).choice(len(unique), size=n_targets, replace=False)
    return pd.DataFrame(unique[selected], columns=CONDITIONING_ORDER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "data/v1f/dataset_val.h5",
        help="validation HDF5 file for the chosen dataset/version",
    )
    parser.add_argument("--n-targets", type=int, default=90)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path,
        default=REPO_ROOT / "data/targets_validation_v1f_90_generated.csv",
    )
    args = parser.parse_args()
    dataset = args.dataset if args.dataset.is_absolute() else REPO_ROOT / args.dataset
    output = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    frame = validation_targets(dataset, n_targets=args.n_targets, seed=args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, float_format="%.9g")
    print(f"wrote {len(frame)} unique validation targets to {output}")


if __name__ == "__main__":
    main()
