"""Create a small, geometry-only v1.2 diagnostic dataset.

This is for exercising recipe rasterization, V1-V6, V4 calibration, and
near-duplicate handling. It is not a capacity estimate and carries no FEA
labels. Example:
    python -m src.data.run_geometry_diagnostic --per-bin 5 \
        --output-dir outputs/phase0_geometry_diagnostic
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import permutations, product
from pathlib import Path

import numpy as np

from src.data.probe_golden_capacity import (
    EPS_INITIAL,
    TAU_VALUES,
    Anchor,
    SeparationIndex,
    _eps_values,
    _fixtures,
)
from src.geometry.golden_families import (
    GOLDEN_FAMILIES,
    MASTER_SEED,
    RESOLUTION,
    sample_and_rasterize,
)
from src.geometry.golden_similarity import apply_cube_op, canonicalize
from src.validation.golden_geometry import base_geometry_gates, v4_metrics, v4_pass

_POPCOUNT = np.asarray([int(value).bit_count() for value in range(256)], dtype=np.uint8)


def _permutation_sign(axes: tuple[int, int, int]) -> int:
    inversions = sum(axes[i] > axes[j] for i in range(3) for j in range(i + 1, 3))
    return -1 if inversions % 2 else 1


def _orbit_packs(grid: np.ndarray, proper_only: bool) -> list[np.ndarray]:
    packs = []
    for axes in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            determinant = _permutation_sign(axes) * int(np.prod(signs))
            if proper_only and determinant != 1:
                continue
            transformed = np.ascontiguousarray(apply_cube_op(grid, axes, signs))
            packs.append(np.packbits(transformed.ravel(), bitorder="little"))
    return packs


def _greedy_twin_audit(
    masks: list[np.ndarray], metadata: list[dict[str, object]], selected_eps: float
) -> dict[str, object]:
    modes = {"24_rotation_hamming": True, "48_group_hamming": False}
    anchors: dict[str, dict[float, list[tuple[str, np.ndarray]]]] = {
        mode: {tau: [] for tau in TAU_VALUES} for mode in modes
    }
    retained = {
        mode: {str(tau): dict.fromkeys(GOLDEN_FAMILIES, 0)
               for tau in TAU_VALUES}
        for mode in modes
    }
    eligible = [
        i for i, row in enumerate(metadata)
        if all(row["gates"][gate] for gate in ("v1", "v2", "v3", "v6"))
        and selected_eps in row["v4_pass_eps"]
    ]
    for index in eligible:
        row = metadata[index]
        family = str(row["family_id"])
        grid = masks[index]
        canonical_hash = str(row["canonical_hash"])
        for mode, proper_only in modes.items():
            orbit = _orbit_packs(grid, proper_only)
            raw_pack = np.packbits(grid.ravel(), bitorder="little")
            for tau in TAU_VALUES:
                previous = anchors[mode][tau]
                duplicate = False
                for prior_hash, prior_pack in previous:
                    if not proper_only and prior_hash == canonical_hash:
                        duplicate = True
                        break
                    minimum = min(
                        int(_POPCOUNT[np.bitwise_xor(candidate_pack, prior_pack)].sum())
                        for candidate_pack in orbit
                    ) / float(grid.size)
                    if minimum <= tau:
                        duplicate = True
                        break
                previous.append((canonical_hash, raw_pack))
                if not duplicate:
                    retained[mode][str(tau)][family] += 1

    return {
        "description": "Greedy retained counts on the same selected-eps eligible stream; no translations in the first two methods.",
        "selected_eps_open": selected_eps,
        "eligible_candidates": len(eligible),
        "retained_by_method_tau_family": retained,
    }


def _ascending_order_sensitivity(
    masks: list[np.ndarray], metadata: list[dict[str, object]], selected_eps: float
) -> dict[str, object]:
    eligible = [
        i for i, row in enumerate(metadata)
        if all(row["gates"][gate] for gate in ("v1", "v2", "v3", "v6"))
        and selected_eps in row["v4_pass_eps"]
    ]
    eligible.sort(key=lambda i: (int(metadata[i]["slot_index"]),
                                 str(metadata[i]["family_id"])))
    counts = {}
    pair_distance_cache: dict[tuple[str, str], float] = {}
    pair_separated_bounds: dict[tuple[str, str], float] = {}
    for tau in TAU_VALUES:
        index = SeparationIndex(
            RESOLUTION, tau, pair_distance_cache, pair_separated_bounds)
        for i in eligible:
            row = metadata[i]
            canonical, _, _ = canonicalize(masks[i])
            prepared = SeparationIndex.prepare(canonical, raw_grid=masks[i], exact_only=True)
            pair_distance_cache.clear()
            pair_separated_bounds.clear()
            separated, anchor = index.separated(
                prepared, int(row["density_bin"]), float(row["achieved_density"]),
                str(row["canonical_hash"]))
            if separated and anchor is not None:
                index.add(anchor, str(row["family_id"]))
            else:
                blocker = Anchor(str(row["family_id"]), int(row["density_bin"]),
                                 float(row["achieved_density"]), str(row["canonical_hash"]), prepared.packed)
                index.by_density_bin[index._bin(blocker.rho)].append(blocker)
        counts[str(tau)] = {
            family: int(index.accepted_by_family.get(family, 0))
            for family in GOLDEN_FAMILIES
        }
    return {
        "order": "ascending slot_index, then family_id",
        "retained_by_tau_family": counts,
    }


def _edge_touching_v6_fixture() -> dict[str, object]:
    mask = np.zeros((16, 16, 16), dtype=np.uint8)
    for coordinate in range(16):
        mask[coordinate, 0, 0] = 1
        mask[0, coordinate, 0] = 1
        mask[0, 0, coordinate] = 1
    mask[1, 1, 1] = 1
    gates = base_geometry_gates(mask, float(mask.mean()))
    return {
        "v2_expected": True,
        "v6_expected": False,
        "v2_observed": gates["v2"],
        "v6_observed": gates["v6"],
        "n_solid26": gates["n_solid26"],
        "n_solid6": gates["n_solid6"],
        "pinch_count": gates["pinch_count"],
        "passed": bool(gates["v2"] and not gates["v6"]),
    }


def run_diagnostic(per_bin: int, output_dir: Path) -> dict[str, object]:
    if per_bin <= 0:
        raise ValueError("per_bin must be positive")
    report_path = output_dir / "report.json"
    dataset_path = output_dir / "geometry_diagnostic.npz"
    if report_path.exists() or dataset_path.exists():
        raise FileExistsError(f"refusing to overwrite files in {output_dir}")

    started = time.perf_counter()
    eps_values = _eps_values()
    max_slots = per_bin * 10
    order_rng = np.random.Generator(np.random.PCG64(MASTER_SEED + 6))
    family_order = [str(x) for x in order_rng.permutation(GOLDEN_FAMILIES)]
    pair_distance_cache: dict[tuple[str, str], float] = {}
    pair_separated_bounds: dict[tuple[str, str], float] = {}
    indexes = {
        tau: [SeparationIndex(RESOLUTION, tau, pair_distance_cache,
                              pair_separated_bounds)
              for _ in eps_values]
        for tau in TAU_VALUES
    }
    counters: dict[str, dict[str, object]] = {
        family: {
            "candidates": 0,
            "v1_pass": 0,
            "v2_pass": 0,
            "v3_pass": 0,
            "v4_v6_pass_by_eps": {str(eps): 0 for eps in eps_values},
            "v5_and_delta_retained_by_tau_eps": {
                str(tau): {str(eps): 0 for eps in eps_values}
                for tau in TAU_VALUES
            },
            "density_bins": {
                str(bin_id): {"candidates": 0, "v1_v2_v3_v6_pass": 0,
                              "pinch_zero": 0, "pinch_positive": 0}
                for bin_id in range(10)
            },
        }
        for family in GOLDEN_FAMILIES
    }
    masks: list[np.ndarray] = []
    metadata: list[dict[str, object]] = []
    canonical_seen: set[str] = set()

    # Slot order cycles over all ten density bins; family order is seeded and
    # held fixed to preserve the approved round-robin ordering convention.
    for slot_index in range(max_slots):
        for family in family_order:
            recipe, grid, raster = sample_and_rasterize(
                family, slot_index, resolution=RESOLUTION, master_seed=MASTER_SEED)
            counts = counters[family]
            counts["candidates"] = int(counts["candidates"]) + 1
            density_counts = counts["density_bins"][str(recipe.density_bin)]
            density_counts["candidates"] += 1
            gates = base_geometry_gates(grid, recipe.target_density)
            density_counts["pinch_zero"] += int(gates["pinch_count"] == 0)
            density_counts["pinch_positive"] += int(gates["pinch_count"] > 0)
            for gate in ("v1", "v2", "v3"):
                if gates[gate]:
                    counts[f"{gate}_pass"] = int(counts[f"{gate}_pass"]) + 1

            v4 = None
            passing_eps: list[int] = []
            if gates["v1"] and gates["v2"] and gates["v3"]:
                v4 = v4_metrics(grid)
                passing_eps = [i for i, eps in enumerate(eps_values)
                               if v4_pass(v4, eps)]
                if gates["v6"]:
                    density_counts["v1_v2_v3_v6_pass"] += 1
                    for idx in passing_eps:
                        counts["v4_v6_pass_by_eps"][str(eps_values[idx])] += 1

            canonical_hash = ""
            if gates["v1"] and gates["v2"] and gates["v3"] and gates["v6"] and passing_eps:
                canonical, _, canonical_hash = canonicalize(grid)
                pair_distance_cache.clear()
                pair_separated_bounds.clear()
                prepared = SeparationIndex.prepare(canonical, raw_grid=grid, exact_only=True)
                if canonical_hash not in canonical_seen:
                    canonical_seen.add(canonical_hash)
                for tau in TAU_VALUES:
                    for idx in passing_eps:
                        index = indexes[tau][idx]
                        separated, anchor = index.separated(
                            prepared, recipe.density_bin,
                            float(gates["rho"]), canonical_hash)
                        if separated and anchor is not None:
                            index.add(anchor, family)
                            counts["v5_and_delta_retained_by_tau_eps"][str(tau)][
                                str(eps_values[idx])] += 1
                        else:
                            blocker = Anchor(family, recipe.density_bin, float(gates["rho"]),
                                             canonical_hash, prepared.packed)
                            index.by_density_bin[index._bin(blocker.rho)].append(blocker)

            masks.append(grid)
            metadata.append({
                "family_id": family,
                "slot_index": slot_index,
                "density_bin": recipe.density_bin,
                "recipe_json": recipe.canonical_json(),
                "target_density": recipe.target_density,
                "achieved_density": float(gates["rho"]),
                "raster_metadata": raster,
                "gates": {key: gates[key] for key in ("v1", "v2", "v3", "v6")},
                "topology_detail": {
                    key: gates[key] for key in (
                        "n_solid26", "n_solid6", "n_void6", "solid26_cycles",
                        "solid6_cycles", "void_cycle_counts", "pinch_count")
                },
                "v4_metrics": v4,
                "v4_pass_eps": [eps_values[i] for i in passing_eps],
                "canonical_hash": canonical_hash,
            })

    fixture_report = _fixtures(RESOLUTION)
    def eligible_eps(eps: float) -> bool:
        eligible = fixture_report["all_expected"]
        for family in ("cubic_strut", "bcc_strut"):
            denom = sum(
                int(counters[family]["density_bins"][str(bin_id)]["v1_v2_v3_v6_pass"])
                for bin_id in range(10)
            )
            passed = int(counters[family]["v4_v6_pass_by_eps"][str(eps)])
            if denom == 0 or passed / denom < 0.90:
                eligible = False
        return eligible

    eligible_initial_eps = [eps for eps in EPS_INITIAL if eligible_eps(eps)]
    selected_eps = None
    if eligible_initial_eps:
        counts_at_initial = {
            eps: sum(int(counters[family]["v5_and_delta_retained_by_tau_eps"][
                "0.02"][str(eps)]) for family in GOLDEN_FAMILIES)
            for eps in eligible_initial_eps
        }
        best_initial = min(eps for eps, value in counts_at_initial.items()
                           if value == max(counts_at_initial.values()))
        refined = sorted({float(np.clip(best_initial * multiplier, 0.0, 0.04))
                          for multiplier in (0.5, 0.75, 1.0, 1.5, 2.0)})
        refined_counts = {
            eps: sum(int(counters[family]["v5_and_delta_retained_by_tau_eps"][
                "0.02"][str(eps)]) for family in GOLDEN_FAMILIES)
            for eps in refined
        }
        selected_eps = min((eps for eps in refined if eligible_eps(eps)),
                           key=lambda eps: (-refined_counts[eps], eps))
    else:
        best_initial = None
        refined = []
        refined_counts = {}
        selected_eps = 0.02

    twin_audit = _greedy_twin_audit(masks, metadata, selected_eps)
    twin_audit["retained_by_method_tau_family"]["full_delta_nd"] = {
        str(tau): {
            family: int(indexes[tau][eps_values.index(selected_eps)]
                        .accepted_by_family.get(family, 0))
            for family in GOLDEN_FAMILIES
        }
        for tau in TAU_VALUES
    }
    order_sensitivity = _ascending_order_sensitivity(masks, metadata, selected_eps)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dataset_path,
        voxels=np.stack(masks).astype(np.uint8),
        metadata_json=np.asarray([
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            for row in metadata
        ]),
    )
    report: dict[str, object] = {
        "purpose": "small geometry diagnostic only; not a capacity estimate",
        "spec": "DATASET_SCOPE v1.2 Phase 0; no FEA or GPU",
        "delta_nd_definition": "minimum Hamming fraction over 48 relative cube symmetries and all cyclic translations",
        "diagnostic_version": 2,
        "resolution": RESOLUTION,
        "master_seed": MASTER_SEED,
        "family_order": family_order,
        "recipes_per_family_density_bin": per_bin,
        "candidate_count_per_family": max_slots,
        "total_candidates": len(metadata),
        "families": list(GOLDEN_FAMILIES),
        "eps_values_evaluated": list(eps_values),
        "tau_values": list(TAU_VALUES),
        "selected_eps_open_diagnostic_only": selected_eps,
        "v4_best_initial_eps_diagnostic_only": best_initial,
        "v4_eligible_initial_eps": eligible_initial_eps,
        "v4_refined_eps_diagnostic_only": refined,
        "v4_refined_retained_counts_tau_0.02": refined_counts,
        "v4_fixtures": fixture_report,
        "v6_edge_touch_fixture": _edge_touching_v6_fixture(),
        "twin_audit": twin_audit,
        "family_order_sensitivity": order_sensitivity,
        "counts": counters,
        "unique_canonical_hashes": len(canonical_seen),
        "separation_stats": {
            str(tau): {
                "pair_comparisons": sum(index.pair_comparisons for index in indexes[tau]),
                "exact_duplicate_rejections": sum(
                    index.exact_duplicate_rejections for index in indexes[tau]),
                "near_duplicate_rejections": sum(
                    index.near_duplicate_rejections for index in indexes[tau]),
            }
            for tau in TAU_VALUES
        },
        "artifacts": {
            "geometry_dataset": str(dataset_path),
            "report": str(report_path),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "Small stratified sample is for debugging and early failure discovery only.",
            "It cannot estimate converged capacity or establish the 2,000-cell floor.",
            "The twin audit is small-sample sensitivity evidence, not the required converged capacity audit.",
            "No homogenization or material labels are present; this is diagnostic-only evidence.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-bin", type=int, default=5,
                        help="recipes per family in each of the ten density bins")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for the diagnostic dataset and report")
    args = parser.parse_args()
    report = run_diagnostic(args.per_bin, args.output_dir)
    print(json.dumps({
        "report": report["artifacts"]["report"],
        "geometry_dataset": report["artifacts"]["geometry_dataset"],
        "total_candidates": report["total_candidates"],
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
