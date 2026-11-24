"""Tests for reproducible target extraction from a validation split."""
import h5py
import numpy as np
import pandas as pd
import pytest

from src.config import REPO_ROOT
from src.data.build_validation_targets import validation_targets


def _write_validation(path, values, *, order=("E", "relative_density", "nu")):
    mean = np.array([0.2, 0.4, 0.27], dtype=np.float32)
    std = np.array([0.1, 0.15, 0.02], dtype=np.float32)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("conditioning_order", data=np.asarray(order, dtype="S"))
        conditioning = h5.create_dataset(
            "conditioning_vector", data=((values - mean) / std).astype(np.float32)
        )
        conditioning.attrs["mean"] = mean
        conditioning.attrs["std"] = std


def test_targets_are_raw_scale_unique_reproducible_and_ordered(tmp_path):
    raw = np.array([[0.1 + i * 0.001, 0.2 + i * 0.001, 0.25 + i * 0.0001]
                    for i in range(20)], dtype=np.float32)
    raw = np.vstack((raw, raw[:3]))
    dataset = tmp_path / "validation.h5"
    _write_validation(dataset, raw)

    first = validation_targets(dataset, n_targets=12, seed=9)
    second = validation_targets(dataset, n_targets=12, seed=9)

    assert list(first.columns) == ["E", "relative_density", "nu"]
    assert len(first.drop_duplicates()) == 12
    np.testing.assert_array_equal(first.to_numpy(), second.to_numpy())
    assert all(np.any(np.all(np.isclose(row, raw, atol=1e-7), axis=1))
               for row in first.to_numpy())


def test_targets_reject_wrong_conditioning_order(tmp_path):
    dataset = tmp_path / "wrong_order.h5"
    _write_validation(
        dataset,
        np.array([[0.1, 0.2, 0.25]], dtype=np.float32),
        order=("E", "nu", "relative_density"),
    )
    with pytest.raises(ValueError, match="conditioning order"):
        validation_targets(dataset, n_targets=1)


def test_targets_reject_too_many_unique_rows(tmp_path):
    dataset = tmp_path / "small.h5"
    _write_validation(dataset, np.array([[0.1, 0.2, 0.25]], dtype=np.float32))
    with pytest.raises(ValueError, match="only 1 exist"):
        validation_targets(dataset, n_targets=2)


def test_recorded_v1f_validation_targets_are_balanced_and_unique():
    targets = pd.read_csv(REPO_ROOT / "data/targets_validation_v1f_90.csv")
    assert len(targets) == 90
    assert targets[["E", "relative_density", "nu"]].notna().all().all()
    assert len(targets[["E", "relative_density", "nu"]].drop_duplicates()) == 90
    assert targets["source_family"].value_counts().to_dict() == {
        "cubic_strut": 30, "gyroid": 30, "octet_truss": 30
    }
