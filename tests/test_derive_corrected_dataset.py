"""Tests for the corrected-dataset derivation (``scripts/derive_corrected_dataset.py``).

The pure allocation logic is tested directly; the integration test runs
against the derived artifact when it is present (``data/v1f/``) and is
skipped otherwise, because the derived HDF5 files are gitignored.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import CONDITIONING_ORDER, MetamaterialDataset  # noqa: E402
from src.validation import evaluate_validity  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))

from derive_corrected_dataset import _allocate  # noqa: E402

V1F_DIR = REPO_ROOT / "data/v1f"
DERIVATION_REPORT = REPO_ROOT / "outputs/audit/dataset_v1f_derivation.json"
VALIDITY_CACHE = REPO_ROOT / "outputs/audit/validity_cache_v1.json"


# ---------------------------------------------------------------- allocation
def test_allocate_is_even_and_hits_the_target():
    counts = _allocate(1920, 604)
    assert sum(counts) == 1920
    assert len(counts) == 604
    # minimum achievable maximum multiplicity
    assert max(counts) == 4
    assert min(counts) == 3
    # every grid contributes at least one row
    assert min(counts) >= 1


def test_allocate_minimum_maximum_is_optimal():
    for rows, grids in ((243, 168), (237, 163), (640, 68), (80, 79)):
        counts = _allocate(rows, grids)
        assert sum(counts) == rows
        assert max(counts) == -(-rows // grids)  # ceil


def test_allocate_rejects_impossible_requests():
    with pytest.raises(ValueError):
        _allocate(10, 20)


# ------------------------------------------------------------- integration
requires_v1f = pytest.mark.skipif(
    not (V1F_DIR / "manifest.parquet").is_file(),
    reason="derived dataset not present (run scripts/derive_corrected_dataset.py)",
)


@requires_v1f
def test_v1f_manifest_shape_and_balance():
    manifest = pd.read_parquet(V1F_DIR / "manifest.parquet")
    assert len(manifest) == 2400
    assert manifest["split"].value_counts().to_dict() == {
        "train": 1920, "val": 243, "test": 237}
    # family balance is preserved exactly, per split and family
    v1 = pd.read_parquet(REPO_ROOT / "data/manifest.parquet")
    expected = v1.groupby(["split", "family"]).size()
    actual = manifest.groupby(["split", "family"]).size()
    assert actual.to_dict() == expected.to_dict()
    # every row is unique-geometry-backed and traceable to a v1 cell
    assert manifest["source_cell_id"].isin(v1["cell_id"]).all()
    assert manifest["grid_hash"].nunique() == 935


@requires_v1f
def test_v1f_has_no_grid_shared_across_splits():
    manifest = pd.read_parquet(V1F_DIR / "manifest.parquet")
    by_split = {split: set(grp["grid_hash"])
                for split, grp in manifest.groupby("split")}
    splits = sorted(by_split)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            assert not (by_split[splits[i]] & by_split[splits[j]])


@requires_v1f
def test_v1f_rows_are_all_synthesizable():
    """The whole point of the correction: no row may fail the filter.

    The full 2,400-row check is made against the recorded per-cell validity
    of v1 (``outputs/audit/validity_cache_v1.json``), which was computed
    independently of the derivation. A deterministic sample of grids is then
    re-evaluated from scratch to confirm the recorded verdicts.
    """
    manifest = pd.read_parquet(V1F_DIR / "manifest.parquet")
    if not VALIDITY_CACHE.is_file():
        pytest.skip("v1 validity cache not present")
    cache = json.loads(VALIDITY_CACHE.read_text())
    ok = np.asarray(cache["ok"], dtype=bool)
    assert len(ok) == 2400
    src = manifest["source_cell_id"].to_numpy(int)
    assert ok[src].all(), "v1f contains a row whose v1 cell was not synthesizable"

    # spot-check the recorded verdicts against a fresh evaluation
    cfg = {"min_wall_voxels": 2, "max_thin_fraction": 0.05,
           "max_overhang_fraction": 1.0}
    paths = sorted(manifest["voxel_path"].unique())
    sample = paths[:: max(1, len(paths) // 30)][:30]
    for path in sample:
        grid = np.load(REPO_ROOT / path)
        good, reason = evaluate_validity(grid, cfg)
        assert good, f"{path} is invalid ({reason}) but is part of v1f"


@requires_v1f
def test_v1f_hdf5_matches_the_manifest():
    for split in ("train", "val", "test"):
        ds = MetamaterialDataset(V1F_DIR / f"dataset_{split}.h5")
        manifest = pd.read_parquet(V1F_DIR / "manifest.parquet")
        rows = manifest[manifest["split"] == split]
        assert len(ds) == len(rows)
        assert ds.stiffness is not None and ds.stiffness.shape == (len(rows), 6, 6)
        raw = np.column_stack([rows["E_eff"].to_numpy(float),
                               rows["achieved_density"].to_numpy(float),
                               rows["nu_eff"].to_numpy(float)])
        # the stored conditioning is normalized with the train-split stats
        denorm = ds.stats.denormalize(ds.cond)
        assert np.abs(denorm - raw).max() < 1e-6
        assert list(CONDITIONING_ORDER) == ["E", "relative_density", "nu"]


@requires_v1f
def test_v1f_labels_are_identical_to_the_v1_labels():
    """The derivation must not touch a single FEA number."""
    manifest = pd.read_parquet(V1F_DIR / "manifest.parquet")
    ckpt = pd.read_parquet(
        REPO_ROOT / "data/checkpoints/ckpt_dataset_v2_s0.parquet")
    ckpt = ckpt.set_index("sample_index")
    c6 = [f"C6_{k}" for k in range(36)]
    for split in ("train", "val", "test"):
        ds = MetamaterialDataset(V1F_DIR / f"dataset_{split}.h5")
        rows = manifest[manifest["split"] == split]
        assert ds.stiffness is not None
        for k, row in enumerate(rows.itertuples(index=False)):
            src = ckpt.loc[row.source_cell_id]
            expected = src[c6].to_numpy(np.float32).reshape(6, 6)
            assert np.array_equal(ds.stiffness[k], expected), (
                f"stiffness mismatch for cell {row.source_cell_id}")


@requires_v1f
def test_derivation_report_matches_the_artifact():
    if not DERIVATION_REPORT.is_file():
        pytest.skip("derivation report not present")
    report = json.loads(DERIVATION_REPORT.read_text())
    manifest = pd.read_parquet(V1F_DIR / "manifest.parquet")
    assert report["written"]["rows"] == len(manifest)
    assert report["written"]["unique_grids"] == manifest["grid_hash"].nunique()
    assert report["corrected"]["validity_rate"] == 1.0
