"""Evaluate generated v1.2 cells and lookup controls against sealed targets."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from src.evaluation_golden import (
    LabelledCell,
    evaluate_generated,
    held_out_targets,
    lookup_report,
    summarize_generated,
)
from src.fea.golden_hex8 import homogenize_hex8
from src.fea.golden_properties import GoldenProperties, golden_properties
from src.validation.golden_labels import LabelLimits, PropertyRecord


def _read_cells(
    rows: list[dict], root: Path, resolution: int, scalar_tolerance: float,
) -> list[LabelledCell]:
    cells = []
    for row in rows:
        grid = np.load(root / row["grid"], allow_pickle=False)
        C = np.asarray(row["stiffness"], dtype=float)
        if grid.shape != (resolution,) * 3 or not np.isin(grid, (0, 1)).all():
            raise ValueError("stored grid must be binary at the configured resolution")
        stored = GoldenProperties(**row["properties"])
        recomputed = asdict(golden_properties(C))
        if not all(np.isfinite(value)
                   and abs(value - recomputed[key]) <= scalar_tolerance * abs(recomputed[key])
                   for key, value in asdict(stored).items()):
            raise ValueError(f"inconsistent stored properties for {row['sample_id']}")
        rho = float(grid.mean())
        if not np.isfinite(row["rho"]) or abs(row["rho"] - rho) > scalar_tolerance * rho:
            raise ValueError(f"inconsistent stored density for {row['sample_id']}")
        cells.append(LabelledCell(row["sample_id"], row["family"], row["density_bin"],
                                  grid, C, stored))
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="JSON object with train, test, samples lists")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = yaml.safe_load(args.config.read_text())
    evaluation = config["evaluation"]
    if any(config[name] is None for name in ("eps_open", "hs_slack", "include_nu")):
        raise ValueError("evaluation requires pilot-resolved eps_open, hs_slack and include_nu")
    if evaluation["translation_actions"] is None:
        raise ValueError("evaluation requires pilot-recorded family translation actions")
    if not isinstance(config["include_nu"], bool):
        raise ValueError("include_nu must be a boolean pilot decision")
    manifest = json.loads(args.manifest.read_text())
    root = args.manifest.parent
    resolution = config["resolution"]
    limits = LabelLimits(**config["labels"])
    train = _read_cells(manifest["train"], root, resolution, limits.scalar_relative_tol)
    test = _read_cells(manifest["test"], root, resolution, limits.scalar_relative_tol)
    targets, mean, std = held_out_targets(
        train, test, include_nu=config["include_nu"], hard_fraction=evaluation["hard_fraction"],
    )
    by_id = {target.cell.sample_id: target for target in targets}
    seed = config["master_seed"] + 5
    replicates = evaluation["bootstrap_replicates"]
    lookup = lookup_report(
        train, targets, replicates=replicates, seed=seed,
        leakage_relative_E=evaluation["leakage_relative_E"],
        leakage_density=evaluation["leakage_density"],
    )
    material, solver = config["base_material"], config["solver"]

    def solve(grid: np.ndarray) -> np.ndarray | None:
        return homogenize_hex8(
            grid, **material, relative_tolerance=solver["relative_tolerance"],
            max_iterations=solver["max_iterations"],
            near_tolerance_factor=solver["near_tolerance_factor"],
        ).stiffness

    rows, accepted_geometry, accepted_properties = [], [], []
    for sample in manifest["samples"]:
        target = by_id[sample["target_id"]]
        family = sample["family"]
        soft = np.load(root / sample["grid"], allow_pickle=False)
        if soft.shape != (resolution,) * 3:
            raise ValueError("generated grid resolution mismatch")
        operations = [
            tuple(tuple(part) for part in operation)
            for operation in evaluation["translation_actions"][family]
        ]
        row = evaluate_generated(
            soft, target, family, operations=operations, threshold=evaluation["threshold"],
            eps_open=config["eps_open"], tau=config["tau_nd"], solve=solve, train=train,
            accepted_geometry=accepted_geometry, accepted_properties=accepted_properties,
            limits=limits, hs_slack=config["hs_slack"], seed=sample["seed"], **material,
        )
        rows.append(row)
        if row["accepted"]:
            record = row["record"]
            accepted_geometry.append(record)
            accepted_properties.append(PropertyRecord(
                record.sample_id, record.rho, row["properties"]))
    summary = summarize_generated(
        rows, targets, tau=config["tau_nd"], replicates=replicates, seed=seed)
    samples = []
    for row in rows:
        sample = {key: value for key, value in row.items()
                  if key not in ("record", "properties", "labels")}
        sample["sample_id"] = row["record"].sample_id
        if "labels" in row:
            labels = row["labels"]
            sample["label_checks"] = labels.checks
            sample["label_diagnostics"] = labels.diagnostics
            sample["stiffness"] = (labels.stiffness.tolist()
                                   if labels.stiffness is not None else None)
            sample["cubic_stiffness"] = (labels.cubic_stiffness.tolist()
                                         if labels.cubic_stiffness is not None else None)
            sample["properties"] = (asdict(labels.properties)
                                    if labels.properties is not None else None)
        samples.append(sample)
    report = {"normalization": {"mean": mean.tolist(), "std": std.tolist()},
              "lookup": lookup, "generated": summary, "samples": samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
