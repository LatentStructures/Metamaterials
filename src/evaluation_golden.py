"""Phase 1 v1.2 evaluation primitives for sealed held-out targets."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from functools import cached_property
from itertools import combinations
from math import ceil

import numpy as np

from src.fea.golden_properties import GoldenProperties, golden_properties, tensor_errors
from src.geometry.golden_similarity import (
    apply_cube_op,
    cube_group_operations,
    delta_nd,
)
from src.validation.golden_acceptance import GeometryRecord, check_geometry
from src.validation.golden_labels import (
    LabelLimits,
    PropertyRecord,
    cubic_residuals,
    validate_labels,
)

Operation = tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]


def symmetrise_soft_grid(soft: np.ndarray, operations: Sequence[Operation]) -> np.ndarray:
    """Project soft occupancy using the pilot-recorded affine cube operations."""
    grid = np.asarray(soft, dtype=float)
    if (grid.ndim != 3 or len(set(grid.shape)) != 1 or not grid.size
            or not np.isfinite(grid).all() or np.any((grid < 0) | (grid > 1))):
        raise ValueError("expected a finite cubic probability grid")
    if {(tuple(a), tuple(s)) for a, s, _ in operations} != set(cube_group_operations()):
        raise ValueError("the translation actions must cover all 48 cube operations")
    if len(set(operations)) != len(operations):
        raise ValueError("duplicate symmetry operation")
    result = np.zeros_like(grid)
    for axes, signs, shift in operations:
        result += np.roll(apply_cube_op(grid, axes, signs), shift, axis=(0, 1, 2))
    return result / len(operations)


@dataclass(frozen=True)
class LabelledCell:
    sample_id: str
    family: str
    density_bin: int
    grid: np.ndarray
    stiffness: np.ndarray
    properties: GoldenProperties

    @cached_property
    def rho(self) -> float:
        return float(self.grid.mean())


@dataclass(frozen=True)
class HeldOutTarget:
    cell: LabelledCell
    hard: bool
    nearest_train_id: str
    nearest_train_distance: float


def held_out_targets(
    train: Sequence[LabelledCell], test: Sequence[LabelledCell],
    *, include_nu: bool, hard_fraction: float,
) -> tuple[list[HeldOutTarget], np.ndarray, np.ndarray]:
    """Fit train-only conditioning normalization, lookup and hard flags."""
    if not train or not test or not 0 < hard_fraction <= 1:
        raise ValueError("nonempty splits and a valid hard fraction are required")
    train_ids = {c.sample_id for c in train}
    test_ids = {c.sample_id for c in test}
    if len(train_ids) != len(train) or len(test_ids) != len(test) or train_ids & test_ids:
        raise ValueError("sample IDs must be unique and disjoint")
    ordered = sorted(train, key=lambda cell: cell.sample_id)
    matrix = np.stack([c.properties.conditioning(c.rho, include_nu=include_nu)
                       for c in ordered])
    mean, std = matrix.mean(axis=0), matrix.std(axis=0, ddof=0)
    if np.any(std == 0) or not np.isfinite(std).all():
        raise ValueError("constant or invalid training conditioning feature")
    standardized = (matrix - mean) / std
    distances = []
    for cell in test:
        target = (cell.properties.conditioning(cell.rho, include_nu=include_nu) - mean) / std
        values = np.linalg.norm(standardized - target, axis=1)
        nearest = int(np.argmin(values))
        distances.append((ordered[nearest].sample_id, float(values[nearest])))
    ranked = sorted(range(len(test)), key=lambda i: (-distances[i][1], test[i].sample_id))
    hard = set(ranked[:ceil(hard_fraction * len(test))])
    return [
        HeldOutTarget(cell, index in hard, *distances[index])
        for index, cell in enumerate(test)
    ], mean, std


def accuracy(predicted: LabelledCell, target: LabelledCell) -> dict[str, float]:
    errors = tensor_errors(predicted.stiffness, target.stiffness)
    p, t = predicted.properties, target.properties
    return asdict(errors) | {
        "max_invariant": errors.max_invariant,
        "rho_relative": abs(predicted.rho - target.rho) / target.rho,
        "A_relative": abs(p.A - t.A) / t.A,
        "nu_absolute": abs(p.nu_Hill - t.nu_Hill),
        "nu_squared": (p.nu_Hill - t.nu_Hill)**2,
    }


def bootstrap_metrics(
    rows: Sequence[Mapping[str, float]], strata: Sequence[tuple[str, int]],
    *, replicates: int, seed: int,
) -> dict[str, dict[str, float]]:
    """Stratified cell bootstrap for mean metrics and Poisson ratio RMSE."""
    if len(rows) != len(strata) or not rows or replicates <= 0:
        raise ValueError("nonempty aligned observations and positive replicates required")
    keys = sorted(rows[0])
    values = np.array([[row[key] for key in keys] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError("bootstrap observations must be finite")
    groups = [np.array([i for i, key in enumerate(strata) if key == group])
              for group in sorted(set(strata))]
    rng = np.random.Generator(np.random.PCG64(seed))
    sampled = np.empty((replicates, len(keys)))
    for replicate in range(replicates):
        indices = np.concatenate([rng.choice(group, len(group), replace=True)
                                  for group in groups])
        sampled[replicate] = values[indices].mean(axis=0)
    result: dict[str, dict[str, float]] = {}
    for column, key in enumerate(keys):
        point = float(values[:, column].mean())
        lower, upper = np.quantile(sampled[:, column], [0.025, 0.975])
        if key == "nu_squared":
            key = "nu_rmse"
            point, lower, upper = np.sqrt([point, lower, upper])
        result[key] = {"mean": float(point), "ci_low": float(lower), "ci_high": float(upper)}
    return result


def lookup_report(
    train: Sequence[LabelledCell], targets: Sequence[HeldOutTarget],
    *, replicates: int, seed: int, leakage_relative_E: float, leakage_density: float,
) -> dict[str, object]:
    by_id = {cell.sample_id: cell for cell in train}
    report: dict[str, object] = {}
    for name, selected in (
        ("overall", list(targets)), ("hard", [t for t in targets if t.hard])
    ):
        rows = []
        for target in selected:
            cell = target.cell
            leakage = any(
                abs(other.properties.E_Hill - cell.properties.E_Hill)
                <= leakage_relative_E * cell.properties.E_Hill
                and abs(other.rho - cell.rho) <= leakage_density for other in train
            )
            rows.append(accuracy(by_id[target.nearest_train_id], cell) | {
                "nearest_train_distance": target.nearest_train_distance,
                "property_leakage": float(leakage),
            })
        report[name] = {"cells": len(rows), "metrics": bootstrap_metrics(
            rows, [(t.cell.family, t.cell.density_bin) for t in selected],
            replicates=replicates, seed=seed,
        )} if rows else {"cells": 0, "metrics": {}}
    return report


def evaluate_generated(
    soft: np.ndarray, target: HeldOutTarget, family: str, *,
    operations: Sequence[Operation], threshold: float, eps_open: float, tau: float,
    solve: Callable[[np.ndarray], np.ndarray | None],
    train: Sequence[LabelledCell], accepted_geometry: Iterable[GeometryRecord],
    accepted_properties: Iterable[PropertyRecord], limits: LabelLimits,
    E: float, nu: float, hs_slack: float, seed: int,
) -> dict[str, object]:
    """Evaluate one generated cell against its sealed target."""
    grid = (symmetrise_soft_grid(soft, operations) >= threshold).astype(np.uint8)
    record, gates = check_geometry(
        grid, family, requested_density=None, eps_open=eps_open, tau=tau,
        blockers=accepted_geometry,
    )
    result = {"target_id": target.cell.sample_id, "seed": seed,
              "hard": target.hard, "geometry": gates, "accepted": False,
              "record": record, "properties": None, "accuracy": None,
              "r_cub_before": None, "r_cub_after": None}
    if all(gates[f"v{i}"] for i in (1, 2, 3, 4, 6)):
        # Density difference is a lower bound for every shifted orientation.
        # Search the narrowest density gaps first and stop once the bound
        # exceeds the best exact distance.
        best = None
        for gap, _, cell in sorted((abs(record.rho - cell.rho), cell.sample_id, cell)
                                   for cell in train):
            if best is not None and gap >= best:
                break
            distance = delta_nd(grid, cell.grid)
            best = distance if best is None else min(best, distance)
        result["minimum_delta_nd_to_train"] = best
        distance = result["minimum_delta_nd_to_train"]
        result["copy"] = distance is not None and distance <= tau
    if not gates["geometry_pass"] or not gates["separated"]:
        return result
    before = (np.asarray(soft) >= threshold).astype(np.uint8)
    same_grid = np.array_equal(before, grid)
    before_C = None
    _, before_gates = check_geometry(before, family, requested_density=None,
                                     eps_open=eps_open, tau=tau, blockers=())
    if before_gates["geometry_pass"]:
        before_C = solve(before)
        if before_C is not None:
            with suppress(ValueError):
                result["r_cub_before"] = cubic_residuals(before_C)["r_cub"]
    C = before_C if same_grid and before_gates["geometry_pass"] else solve(grid)
    if C is None:
        result["solver_status"] = "rejected_solver"
        return result
    try:
        stored = asdict(golden_properties(C)) | {"rho": record.rho}
    except (ValueError, FloatingPointError):
        stored = {}
    labels = validate_labels(C, record.rho, stored, accepted_properties,
                             E=E, nu=nu, hs_slack=hs_slack, limits=limits)
    result["labels"] = labels
    residuals = labels.diagnostics.get("cubic_residuals", {})
    result["r_cub_after"] = residuals.get("r_cub")
    if labels.accepted and labels.properties is not None:
        predicted = LabelledCell(record.sample_id, family, target.cell.density_bin,
                                 grid, labels.stiffness, labels.properties)
        result["accepted"] = True
        result["properties"] = labels.properties
        result["accuracy"] = accuracy(predicted, target.cell)
    return result


def diversity(grids: Sequence[np.ndarray], *, tau: float) -> dict[str, float | int | None]:
    distances = {}
    separated: list[int] = []
    for i, j in combinations(range(len(grids)), 2):
        distances[i, j] = delta_nd(grids[i], grids[j])
    for j in range(len(grids)):
        if all(distances[i, j] > tau for i in separated):
            separated.append(j)
    return {"samples": len(grids), "separated_cells": len(separated),
            "mean_pairwise_delta_nd": float(np.mean(list(distances.values()))) if distances else None}


def summarize_generated(
    rows: Sequence[dict[str, object]], targets: Sequence[HeldOutTarget], *,
    tau: float, replicates: int, seed: int,
) -> dict[str, object]:
    """Compute target-stratified summaries, including all attempted samples."""
    by_target = {target.cell.sample_id: [] for target in targets}
    for row in rows:
        by_target[row["target_id"]].append(row)
    report = {}
    for name, selected in (
        ("overall", list(targets)), ("hard", [target for target in targets if target.hard])
    ):
        validity_rows = []
        validity_strata = []
        accuracy_rows = []
        accuracy_strata = []
        novelty_rows = []
        novelty_strata = []
        diversity_rows = []
        diversity_strata = []
        per_target = {}
        for target in selected:
            attempts = by_target[target.cell.sample_id]
            if not attempts:
                per_target[target.cell.sample_id] = {"attempts": 0, "accepted": 0, "seeds": []}
                continue
            accepted = [row for row in attempts if row["accepted"]]
            valid = [row for row in attempts if row["geometry"]["geometry_pass"]
                     and row["geometry"]["separated"]]
            evaluated = [row for row in attempts if "labels" in row]
            only_l5 = sum(
                row["labels"].checks["L5"] is False
                and all(row["labels"].checks[key] is True
                        for key in ("L1", "L2", "L3", "L4", "L6", "L8"))
                for row in evaluated
            )
            stratum = (target.cell.family, target.cell.density_bin)
            validity_rows.append({
                "geometry_validity": len(valid) / len(attempts),
                "label_success": len(accepted) / len(attempts),
                "only_L5_failure": only_l5 / len(attempts),
            })
            validity_strata.append(stratum)
            compared = [row for row in attempts if row.get("minimum_delta_nd_to_train") is not None]
            if compared:
                novelty_rows.append({
                    "copy_rate": sum(bool(row["copy"]) for row in compared) / len(compared),
                    "minimum_delta_nd_to_train": float(np.mean(
                        [row["minimum_delta_nd_to_train"] for row in compared])),
                })
                novelty_strata.append(stratum)
            if accepted:
                keys = sorted(accepted[0]["accuracy"])
                accuracy_rows.append({
                    key: float(np.mean([row["accuracy"][key] for row in accepted]))
                    for key in keys
                })
                accuracy_strata.append(stratum)
            # Include repeated and subsequently rejected geometry passers,
            # otherwise the separation filter would inflate the diversity.
            physical_grids = [row["record"].grid for row in attempts
                              if all(row["geometry"][f"v{i}"] for i in (1, 2, 3, 4, 6))]
            target_diversity = diversity(physical_grids, tau=tau)
            if target_diversity["mean_pairwise_delta_nd"] is not None:
                diversity_rows.append({
                    "mean_pairwise_delta_nd": target_diversity["mean_pairwise_delta_nd"],
                    "separated_cells": float(target_diversity["separated_cells"]),
                })
                diversity_strata.append(stratum)
            per_target[target.cell.sample_id] = {
                "attempts": len(attempts), "accepted": len(accepted),
                "novelty_compared": len(compared),
                "seeds": [row["seed"] for row in attempts],
                "diversity": target_diversity,
            }
        report[name] = {
            "per_target": per_target,
            "targets_with_attempts": sum(item["attempts"] > 0 for item in per_target.values()),
            "targets_total": len(selected),
            "validity": bootstrap_metrics(validity_rows, validity_strata,
                                          replicates=replicates, seed=seed) if validity_rows else {},
            "accuracy": bootstrap_metrics(accuracy_rows, accuracy_strata,
                                          replicates=replicates, seed=seed) if accuracy_rows else {},
            "novelty": bootstrap_metrics(novelty_rows, novelty_strata,
                                         replicates=replicates, seed=seed) if novelty_rows else {},
            "diversity": bootstrap_metrics(diversity_rows, diversity_strata,
                                           replicates=replicates, seed=seed) if diversity_rows else {},
        }
    return report
