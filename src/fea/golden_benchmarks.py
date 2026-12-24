"""Phase 1 solver fixtures and the §9.2 comparison harness.

All solver calls are explicit through this module's functions. Pilot cells
are supplied by the caller after geometry qualification.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from src.fea.benchmarks import laminate_stiffness
from src.fea.golden_properties import golden_properties, tensor_errors
from src.fea.property_extraction import voigt_isotropic
from src.geometry.golden_families import rasterize_recipe, sample_recipe
from src.geometry.golden_similarity import apply_cube_op, cube_group_operations
from src.validation.golden_geometry import base_geometry_gates
from src.validation.golden_labels import cubic_residuals, hs_slack_from_refinement


def symmetry_actions(grid: np.ndarray, *, translated: bool,
                     allowed_shifts: Sequence[tuple[int, int, int]] | None = None) -> list[tuple]:
    """Find the full affine symmetry group within the allowed translation lattice."""
    resolution = grid.shape[0]
    if resolution % 4:
        raise ValueError("translated symmetry requires resolution divisible by four")
    shifts = (tuple(product(range(0, resolution, resolution // 4), repeat=3))
              if translated else ((0, 0, 0),))
    if allowed_shifts is not None:
        shifts = tuple(sorted({tuple(v % resolution for v in shift) for shift in allowed_shifts}))
    actions = []
    for axes, signs in cube_group_operations():
        oriented = apply_cube_op(grid, axes, signs)
        matches = [shift for shift in shifts
                   if np.array_equal(np.roll(oriented, shift, axis=(0, 1, 2)), grid)]
        if not matches:
            raise ValueError(f"fixture lacks symmetry operation {axes}, {signs}")
        actions.extend((axes, signs, shift) for shift in matches)
    return actions


def symmetry_fixture(family: str, *, resolution: int, density: float, seed: int) -> np.ndarray:
    recipe = sample_recipe(family, 0, master_seed=seed)
    recipe = replace(recipe, target_density=density,
                     mode={"cubic_strut": "axial", "bcc_strut": "bcc"}.get(family, "sheet"),
                     sheet_offset_a=0.0, blend_weight=0.0, blend_other="")
    return rasterize_recipe(recipe, resolution)[0]


def solid_cube_report(
    computed: np.ndarray, *, E: float, nu: float, tolerance: float
) -> dict[str, object]:
    reference = voigt_isotropic(E, nu)
    # Analytic zero entries use the tensor scale to measure numerical leakage.
    scale = np.where(reference != 0, np.abs(reference), np.abs(reference).max())
    entry_errors = np.abs(computed - reference) / scale
    errors = tensor_errors(computed, reference)
    return {"max_entry_error": float(entry_errors.max()),
            "entry_errors": entry_errors.tolist(),
            "tensor_errors": asdict(errors),
            "passed": bool(np.all(entry_errors <= tolerance))}


def independent_comparison(primary: np.ndarray, reference: np.ndarray | None,
                           nominal: np.ndarray | None, sensitivity: np.ndarray | None,
                           *, tolerance: float) -> dict[str, object]:
    """Score equal-physics tensors and report both positive-void differences."""
    if reference is None or nominal is None or sensitivity is None:
        return {"passed": False, "reason": "independent solver did not converge"}
    try:
        errors = tensor_errors(reference, primary)
        nominal_errors = tensor_errors(nominal, reference)
        sensitivity_errors = tensor_errors(sensitivity, reference)
        contrast_errors = tensor_errors(sensitivity, nominal)
    except ValueError as exc:
        return {"passed": False, "reason": str(exc)}
    return {"errors": asdict(errors) | {"max_invariant": errors.max_invariant},
            "nominal_void_errors": asdict(nominal_errors) | {"max_invariant": nominal_errors.max_invariant},
            "sensitivity_void_errors": asdict(sensitivity_errors) | {"max_invariant": sensitivity_errors.max_invariant},
            "void_sensitivity": asdict(contrast_errors) | {"max_invariant": contrast_errors.max_invariant},
            "void_sensitivity_warning": max(contrast_errors.frobenius, contrast_errors.max_invariant) > tolerance,
            "passed": max(errors.frobenius, errors.max_invariant) <= tolerance}


def laminate_reference_report(computed: np.ndarray, *, E: float, nu: float,
                              phase_scale: float, fraction: float, axis: int,
                              tolerance: float) -> dict[str, object]:
    """Compare all 36 entries against the exact layered elastic tensor."""
    from src.voigt import VOIGT_PAIRS

    reference = laminate_stiffness(fraction, E, nu, E * phase_scale, nu)
    if axis == 1:
        axes = (1, 0, 2)
        pairs = [tuple(sorted(pair)) for pair in VOIGT_PAIRS]
        indices = [pairs.index(tuple(sorted((axes[i], axes[j])))) for i, j in VOIGT_PAIRS]
        reference = reference[np.ix_(indices, indices)]
    elif axis != 0:
        raise ValueError('laminate benchmark supports x and y')
    scale = np.where(reference != 0, np.abs(reference), np.max(np.abs(reference)))
    relative = np.abs(computed - reference) / scale
    return {'max_entry_error': float(np.max(relative)),
            'passed': bool(np.isfinite(relative).all() and np.all(relative <= tolerance)),
            'computed': computed.tolist(), 'reference': reference.tolist()}


def compare_solvers(
    cells: Sequence[tuple[str, str, np.ndarray]],
    *, solve_hex8: Callable[[np.ndarray], np.ndarray | None],
    solve_fft: Callable[[np.ndarray, float], np.ndarray | None],
    families: Sequence[str], minimum_cells: int, void_ratio: float,
    sensitivity_ratio: float, tolerance: float,
    solve_solid_reference: Callable[[np.ndarray], np.ndarray | None] | None = None,
) -> dict[str, object]:
    """Cross-check primary tensors and report void sensitivity for every cell."""
    if len(cells) < minimum_cells or not set(families) <= {f for _, f, _ in cells}:
        raise ValueError("cross-check needs the configured minimum and every included family")
    if len({sample_id for sample_id, _, _ in cells}) != len(cells):
        raise ValueError("cross-check cells must be distinct")
    rows = []
    for sample_id, family, grid in cells:
        primary = solve_hex8(grid)
        if primary is None:
            rows.append({"sample_id": sample_id, "family": family, "passed": False,
                         "reason": "primary solver did not converge"})
            continue
        solid = solve_solid_reference(grid) if solve_solid_reference is not None else None
        nominal = solve_fft(grid, void_ratio)
        sensitivity = solve_fft(grid, sensitivity_ratio)
        # The historical forward-difference method compares nominal void to
        # the primary. For the approved same-physics method compare zero void.
        comparison = solid if solve_solid_reference is not None else nominal
        row = independent_comparison(primary, comparison, nominal, sensitivity, tolerance=tolerance)
        rows.append({"sample_id": sample_id, "family": family, **row})
    return {"passed": all(row["passed"] for row in rows), "cells": rows,
            "method": "solid_hex8" if solve_solid_reference is not None else "forward_difference_fft",
            "tolerance": tolerance, "void_ratio": void_ratio, "sensitivity_void_ratio": sensitivity_ratio}


def refinement_report(
    cells: Sequence[tuple[str, np.ndarray]], *,
    solve: Callable[[np.ndarray], np.ndarray | None], minimum_cells: int,
    warning_threshold: float, hs_clamp: tuple[float, float],
) -> dict[str, object]:
    if len(cells) < minimum_cells or len({key for key, _ in cells}) != len(cells):
        raise ValueError("need the configured number of distinct refinement cells")
    rows = []
    for sample_id, grid in cells:
        fine_grid = grid.repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)
        coarse, fine = solve(grid), solve(fine_grid)
        row: dict[str, object] = {"sample_id": sample_id, "errors": None}
        if coarse is not None and fine is not None:
            try:
                errors = tensor_errors(coarse, fine)
                row["errors"] = asdict(errors) | {"max_invariant": errors.max_invariant}
            except ValueError as exc:
                row["reason"] = str(exc)
        rows.append(row)
    if any(row["errors"] is None for row in rows):
        return {"complete": False, "cells": rows, "hs_slack": None}
    medians = {key: float(np.median([row["errors"][key] for row in rows]))
               for key in rows[0]["errors"]}
    return {"complete": True, "cells": rows, "medians": medians,
            "refinement_warning": medians["max_invariant"] > warning_threshold,
            "hs_slack": hs_slack_from_refinement(
                (row["errors"]["max_invariant"] for row in rows),
                lower=hs_clamp[0], upper=hs_clamp[1])}


def axial_truss_reference(family: str) -> np.ndarray:
    """Affine, equal-volume pin-jointed axial tensor per unit rho*E_s.

    This asymptotic reference ignores finite joints and bending. It is singular
    for simple cubic and BCC, so directional and Hill quantities differ.
    """
    if family == 'cubic_strut':
        directions = np.eye(3)
    elif family == 'bcc_strut':
        directions = np.array([(1, y, z) for y, z in product((-1, 1), repeat=2)])
    elif family == 'octet_truss':
        directions = np.array([(1, s, 0) for s in (-1, 1)] +
                              [(1, 0, s) for s in (-1, 1)] +
                              [(0, 1, s) for s in (-1, 1)])
    else:
        raise ValueError('unsupported axial truss family')
    directions = directions / np.linalg.norm(directions, axis=1)[:, None]
    x, y, z = directions.T
    axial_strain = np.column_stack((x*x, y*y, z*z, y*z, x*z, x*y))
    return axial_strain.T @ axial_strain / len(directions)


def scaling_report(
    *, resolution: int, densities: Sequence[float], seed: int,
    solve: Callable[[np.ndarray], np.ndarray | None], bcc_exponent_tolerance: float,
    analytic_relative_tolerance: float,
    families: Sequence[str] = ("cubic_strut", "bcc_strut", "octet_truss"),
) -> dict[str, object]:
    """Report measured low-density scaling, including the excluded octet."""
    if len(densities) < 2 or len(set(densities)) != len(densities):
        raise ValueError("scaling requires at least two distinct densities")
    report: dict[str, object] = {}
    modes = {"cubic_strut": "axial", "bcc_strut": "bcc", "octet_truss": "octet"}
    for family in families:
        mode = modes[family]
        rows = []
        for density in densities:
            recipe = replace(sample_recipe(family, 0, master_seed=seed),
                             target_density=density, mode=mode,
                             m_ax=1.0, m_diag=1.0, f_ax=1.0, f_diag=1.0)
            grid, metadata = rasterize_recipe(recipe, resolution)
            rho = float(grid.mean())
            gates = base_geometry_gates(grid, rho)
            row: dict[str, object] = {"requested_density": density, "rho": rho,
                                     "radius_voxels": metadata['scale_threshold'] * resolution,
                                     "v2": gates['v2'], "v6": gates['v6'], "pinch_count": gates['pinch_count'],
                                     "E_Hill": None, "E100": None}
            if not gates['v2'] or not gates['v6']:
                row['reason'] = 'invalid scaling geometry: connectivity or pinch failure'
                rows.append(row)
                continue
            C = solve(grid)
            if C is not None:
                try:
                    tensor_errors(C, C)
                    labels = golden_properties(C)
                except ValueError as exc:
                    row["reason"] = str(exc)
                    rows.append(row)
                    continue
                row.update({"E_Hill": labels.E_Hill, "E100": labels.E100})
                if family == "cubic_strut":
                    row["ratio_to_analytic"] = labels.E100 / (rho / 3)
                elif family == "octet_truss":
                    row["ratio_to_analytic"] = labels.E100 / (rho / 9)
            rows.append(row)
        valid = [row for row in rows if row["E_Hill"] is not None]
        complete = len(valid) == len(rows)
        family_report: dict[str, object] = {"complete": complete, "cells": rows,
            "affine_axial_tensor_per_rho_Es": axial_truss_reference(family).tolist()}
        if complete and len({row["rho"] for row in valid}) > 1:
            family_report["directional_E100_exponent"] = float(np.polyfit(
                np.log([row["rho"] for row in valid]), np.log([row["E100"] for row in valid]), 1)[0])
            family_report["Hill_E_exponent"] = float(np.polyfit(
                np.log([row["rho"] for row in valid]), np.log([row["E_Hill"] for row in valid]), 1)[0])
        if family == "octet_truss":
            reference = golden_properties(axial_truss_reference(family))
            family_report["affine_E100_per_rho_Es"] = reference.E100
            family_report["affine_Hill_E_per_rho_Es"] = reference.E_Hill
            for row in valid:
                row["directional_ratio_to_affine"] = row["E100"] / (row["rho"] * reference.E100)
                row["Hill_ratio_to_affine"] = row["E_Hill"] / (row["rho"] * reference.E_Hill)

        if family == "bcc_strut" and complete and len({row["rho"] for row in valid}) > 1:
            exponent = family_report["directional_E100_exponent"]
            family_report["exponent"] = exponent
            family_report["scaling_observable"] = "E100"
            family_report["passed"] = abs(exponent - 2) <= bcc_exponent_tolerance
        if family != "bcc_strut":
            family_report["passed"] = complete and all(
                abs(row["ratio_to_analytic"] - 1) <= analytic_relative_tolerance
                for row in valid)
            family_report["analytic_relative_tolerance"] = analytic_relative_tolerance
            family_report["scaling_observable"] = "E100"
        report[family] = family_report
    return report


def symmetry_report(
    *, resolution: int, density: float, seed: int, tolerance: float,
    solve: Callable[[np.ndarray], np.ndarray | None],
) -> dict[str, object]:
    rows = {}
    for family in ("cubic_strut", "bcc_strut", "schwarz_p", "gyroid", "diamond_nodal"):
        grid = symmetry_fixture(family, resolution=resolution, density=density, seed=seed)
        try:
            actions = symmetry_actions(grid, translated=family in ("gyroid", "diamond_nodal"))
        except ValueError as exc:
            rows[family] = {"passed": False, "reason": str(exc)}
            continue
        C = solve(grid)
        try:
            if C is not None:
                tensor_errors(C, C)
            residuals = cubic_residuals(C) if C is not None else None
        except ValueError:
            residuals = None
        rows[family] = {"actions": actions, "residuals": residuals,
                        "passed": residuals is not None and max(residuals.values()) <= tolerance}
    return {"passed": all(row["passed"] for row in rows.values()),
            "resolution": resolution, "families": rows}
