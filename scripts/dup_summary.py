#!/usr/bin/env python3
"""Quick duplicate summary from data/manifest.parquet (matches docs/PROJECT_REFERENCE.md §8.7)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.config import REPO_ROOT


def main() -> None:
    m = pd.read_parquet(REPO_ROOT / "data/manifest.parquet")

    def _h(p):
        p2 = Path(p)
        if not p2.is_absolute():
            p2 = REPO_ROOT / p2
        return hashlib.sha256(p2.read_bytes() if False else __import__('numpy').load(p2).tobytes()).hexdigest()

    import numpy as np

    def h2(p):
        p2 = Path(p)
        if not p2.is_absolute():
            p2 = REPO_ROOT / p2
        return hashlib.sha256(np.load(p2).tobytes()).hexdigest()

    m = m.copy()
    m["grid_hash"] = m["voxel_path"].apply(h2)
    print(f"rows: {len(m)} unique: {m['grid_hash'].nunique()}")
    for fam in ["cubic_strut", "octet_truss", "gyroid"]:
        s = m[m["family"] == fam]
        vc = s["grid_hash"].value_counts()
        print(f"{fam}: {len(s)} rows / {vc.shape[0]} unique / max group {int(vc.iloc[0])}")


if __name__ == "__main__":
    main()
