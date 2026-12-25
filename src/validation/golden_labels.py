"""Label checks for the v1.2 replacement dataset (DATASET_SCOPE.md §6.4)."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

import numpy as np

from src.fea.golden_properties import (
    GoldenProperties,
    cubic_projection,
    golden_properties,
    kelvin_matrix,
)
from src.fea.property_extraction import voigt_isotropic


@dataclass(frozen=True)
class LabelLimits:
    sym_tol: float
    lambda_min: float
    voigt_tol: float
    cubic_residual_max: float
    cubic_invariant_residual_max: float
    scalar_relative_tol: float
    property_relative_tol: float
    property_density_tol: float


@dataclass(frozen=True)
class PropertyRecord:
    sample_id: str
    rho: float
    properties: GoldenProperties


@dataclass(frozen=True)
class LabelResult:
    checks: dict[str, bool | None]
    diagnostics: dict[str, object]
    stiffness: np.ndarray | None
    cubic_stiffness: np.ndarray | None
    properties: GoldenProperties | None

    @property
    def accepted(self) -> bool:
        return all(self.checks[name] is True for name in
                   ("L1", "L2", "L3", "L4", "L5", "L6", "L8"))


def cubic_residuals(C: np.ndarray) -> dict[str, float]:
    """Global Kelvin error and relative directional invariant deviations.

    Use the hydrostatic column, the normal-deviatoric subspace, and the shear
    subspace. Comparing cubic averages alone would give zero by construction.
    The induced norm of the full residual acting on each subspace includes
    coupling into other strain modes, which a diagonal-block check misses.
    """
    tensor = kelvin_matrix(C)
    cubic = kelvin_matrix(cubic_projection(C))
    norm = np.linalg.norm(tensor)
    if norm == 0:
        raise ValueError("zero stiffness has no relative cubic residual")
    tensor = (tensor + tensor.T) / 2.0
    delta = tensor - cubic
    hydro = np.ones(3) / np.sqrt(3.0)
    deviatoric = np.array([[1 / np.sqrt(2), 1 / np.sqrt(6)],
                           [-1 / np.sqrt(2), 1 / np.sqrt(6)],
                           [0, -2 / np.sqrt(6)]])
    bulk = cubic[0, 0] + 2 * cubic[0, 1]
    normal_difference = cubic[0, 0] - cubic[0, 1]
    shear = cubic[3, 3]
    if min(bulk, normal_difference, shear) <= 0:
        raise ValueError("nonpositive cubic invariants")
    return {
        "r_cub": float(np.linalg.norm(kelvin_matrix(C) - cubic) / norm),
        "K": float(np.linalg.norm(delta[:, :3] @ hydro) / bulk),
        "c11_minus_c12": float(np.linalg.norm(delta[:, :3] @ deviatoric, ord=2)
                               / normal_difference),
        "c44": float(np.linalg.norm(delta[:, 3:], ord=2) / shear),
    }


def hs_slack_from_refinement(
    max_invariant_errors: Iterable[float], *, lower: float, upper: float
) -> float:
    errors = np.asarray(list(max_invariant_errors), dtype=float)
    if not errors.size or not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("refinement errors must be finite nonnegative values")
    return float(np.clip(np.quantile(errors, 0.95), lower, upper))


def property_duplicate(
    properties: GoldenProperties, rho: float, accepted: Iterable[PropertyRecord],
    *, relative_tol: float, density_tol: float,
) -> str | None:
    invariants = np.array([properties.K, properties.c11 - properties.c12, properties.c44])
    for record in accepted:
        if abs(record.rho - rho) > density_tol:
            continue
        p = record.properties
        other = np.array([p.K, p.c11 - p.c12, p.c44])
        if np.all(np.abs(other - invariants) <= relative_tol * invariants):
            return record.sample_id
    return None


def validate_labels(
    C: np.ndarray, rho: float, stored: Mapping[str, float],
    accepted: Iterable[PropertyRecord], *, E: float, nu: float,
    hs_slack: float, limits: LabelLimits,
) -> LabelResult:
    """Evaluate L1-L8 in order. L7 is recorded as a warning."""
    if not np.isfinite(rho) or not 0 < rho <= 1:
        raise ValueError("rho must lie in (0, 1]")
    if not np.isfinite(hs_slack) or hs_slack < 0:
        raise ValueError("hs_slack must be a calibrated, finite nonnegative value")
    checks: dict[str, bool | None] = dict.fromkeys(f"L{i}" for i in range(1, 9))
    diagnostics: dict[str, object] = {}
    C = np.asarray(C, dtype=float)
    checks["L1"] = bool(C.shape == (6, 6) and np.isfinite(C).all()
                        and all(np.isfinite(value) for value in stored.values()))
    if not checks["L1"]:
        return LabelResult(checks, diagnostics, None, None, None)
    kelvin = kelvin_matrix(C)
    norm = np.linalg.norm(kelvin)
    asymmetry = float(np.linalg.norm(kelvin - kelvin.T) / norm) if norm else 0.0
    diagnostics["asymmetry"] = asymmetry
    checks["L2"] = asymmetry <= limits.sym_tol
    symmetric = (C + C.T) / 2
    kelvin = kelvin_matrix(symmetric)
    minimum = float(np.linalg.eigvalsh(kelvin).min())
    diagnostics["minimum_kelvin_eigenvalue"] = minimum
    checks["L3"] = minimum >= limits.lambda_min
    bound = kelvin_matrix(rho * voigt_isotropic(E, nu)) - kelvin
    bound_minimum = float(np.linalg.eigvalsh(bound).min())
    diagnostics["voigt_bound_minimum_eigenvalue"] = bound_minimum
    checks["L4"] = bound_minimum >= -limits.voigt_tol * rho
    if not checks["L3"]:
        return LabelResult(checks, diagnostics, symmetric, None, None)
    cubic = cubic_projection(symmetric)
    properties = golden_properties(cubic)
    residuals = cubic_residuals(symmetric)
    diagnostics["cubic_residuals"] = residuals
    checks["L5"] = (
        residuals["r_cub"] <= limits.cubic_residual_max
        and max(residuals[key] for key in ("K", "c11_minus_c12", "c44"))
        <= limits.cubic_invariant_residual_max
    )
    computed = asdict(properties) | {"rho": rho}
    checks["L1"] = all(np.isfinite(value) for value in computed.values())
    checks["L6"] = all(
        key in stored and abs(stored[key] - value) <= limits.scalar_relative_tol * abs(value)
        for key, value in computed.items()
    )
    K_s = E / (3 * (1 - 2 * nu))
    G_s = E / (2 * (1 + nu))
    K_HS = 4 * G_s * K_s * rho / (3 * (1 - rho) * K_s + 4 * G_s)
    checks["L7"] = K_HS * (1 + hs_slack) >= properties.K
    diagnostics.update({"K": properties.K, "K_HS": K_HS, "hs_slack": hs_slack,
                        "L7_warning": not checks["L7"]})
    duplicate = property_duplicate(
        properties, rho, accepted, relative_tol=limits.property_relative_tol,
        density_tol=limits.property_density_tol,
    )
    checks["L8"] = duplicate is None
    diagnostics["property_duplicate_id"] = duplicate
    return LabelResult(checks, diagnostics, symmetric, cubic, properties)
