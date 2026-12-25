"""Materialize the held-out evaluation harness inputs from a staged HDF5 dataset."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.fea.golden_properties import golden_properties


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = pd.read_parquet(args.root / 'manifest.parquet').set_index('sample_id')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'train': [], 'test': [], 'samples': []}
    for split in ('train', 'test'):
        with h5py.File(args.root / f'dataset_{split}.h5', 'r') as file:
            for i, sample_id in enumerate(file['sample_id'].asstr()[:]):
                grid, stiffness = file['voxels'][i], file['stiffness_tensor'][i]
                p = asdict(golden_properties(stiffness))
                stored = json.loads(rows.loc[sample_id, 'properties'])
                if not all(np.isclose(p[key], stored[key], rtol=1e-9, atol=0) for key in p):
                    raise ValueError(f'stored property mismatch {sample_id}')
                path = f'{sample_id}.npy'
                np.save(args.output / path, grid, allow_pickle=False)
                manifest[split].append({'sample_id': sample_id, 'family': rows.loc[sample_id, 'family'],
                    'density_bin': int(rows.loc[sample_id, 'density_bin']), 'grid': path,
                    'rho': float(grid.mean()), 'stiffness': stiffness.tolist(), 'properties': p})
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
