"""Tensor and label conventions for the v1.2 replacement dataset.

This module implements DATASET_SCOPE.md §§3.2 and 4 independently of
the legacy three-property conditioning interface.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.fea.property_extraction import cubic_averages, effective_properties
from src.voigt import VOIGT_PAIRS

_KELVIN_SCALE = np.array([
    1.0 if i == j else np.sqrt(2.0) for i, j in VOIGT_PAIRS
])


@dataclass(frozen=True)
class GoldenProperties:
    """Cubic constants and authoritative scalar labels in units of E_s."""

    c11: float
    c12: float
    c44: float
    K: float
    G_Hill: float
    E_Hill: float
    nu_Hill: float
    A: float
    E100: float
    E111: float
    nu100: float

    def conditioning(self, rho: float, *, include_nu: bool) -> np.ndarray:
        """Build the v1.2 conditioning vector in the pilot-selected order."""
        if not np.isfinite(rho) or not 0.0 < rho <= 1.0:
            raise ValueError("rho must be finite and in (0, 1]")
        values = [np.log10(self.E_Hill), rho]
        if include_nu:
            values.append(self.nu_Hill)
        values.append(np.log10(self.A))
        return np.asarray(values, dtype=np.float64)


def _stiffness(C: np.ndarray) -> np.ndarray:
    tensor = np.asarray(C, dtype=np.float64)
    if tensor.shape != (6, 6) or not np.isfinite(tensor).all():
        raise ValueError("expected a finite 6x6 engineering-Voigt stiffness")
    return tensor


def kelvin_matrix(C: np.ndarray) -> np.ndarray:
    """Convert engineering-Voigt stiffness to Kelvin stiffness."""
    return _KELVIN_SCALE[:, None] * _stiffness(C) * _KELVIN_SCALE[None, :]


def cubic_projection(C: np.ndarray) -> np.ndarray:
    """Orthogonal Kelvin projection onto the cubic stiffness subspace."""
    c11, c12, c44 = cubic_averages(_stiffness(C))
    cubic = np.zeros((6, 6), dtype=np.float64)
    cubic[:3, :3] = c12
    np.fill_diagonal(cubic, [c11, c11, c11, c44, c44, c44])
    return cubic


def golden_properties(C: np.ndarray) -> GoldenProperties:
    """Extract Hill, Zener and directional labels from the cubic projection."""
    cubic = cubic_projection(C)
    properties = effective_properties(cubic)
    c11, c12, c44 = properties.C11, properties.C12, properties.C44
    difference = c11 - c12
    bulk_sum = c11 + 2.0 * c12
    s11 = (c11 + c12) / (difference * bulk_sum)
    s12 = -c12 / (difference * bulk_sum)
    s44 = 1.0 / c44
    return GoldenProperties(
        c11=c11,
        c12=c12,
        c44=c44,
        K=properties.K,
        G_Hill=properties.G,
        E_Hill=properties.E,
        nu_Hill=properties.nu,
        A=2.0 * c44 / difference,
        E100=1.0 / s11,
        E111=1.0 / (s11 - (2.0 / 3.0) * (s11 - s12 - s44 / 2.0)),
        nu100=c12 / (c11 + c12),
    )


@dataclass(frozen=True)
class TensorErrors:
    """Relative tensor and invariant errors against a positive reference."""

    frobenius: float
    K: float
    c11_minus_c12: float
    c44: float
    E_Hill: float

    @property
    def max_invariant(self) -> float:
        return max(self.K, self.c11_minus_c12, self.c44, self.E_Hill)


def tensor_errors(test: np.ndarray, reference: np.ndarray) -> TensorErrors:
    """Evaluate the §3.2 Kelvin norm and all four relative invariant errors."""
    # A positive cubic projection can hide an indefinite full tensor.
    # Error comparisons must only use physically admissible stiffnesses.
    for stiffness in (test, reference):
        tensor = kelvin_matrix(stiffness)
        if np.linalg.eigvalsh((tensor + tensor.T) / 2).min() <= 0:
            raise ValueError("tensor comparison requires positive stiffness")
    test_properties = golden_properties(test)
    ref_properties = golden_properties(reference)
    test_values = np.array([
        test_properties.K,
        test_properties.c11 - test_properties.c12,
        test_properties.c44,
        test_properties.E_Hill,
    ])
    ref_values = np.array([
        ref_properties.K,
        ref_properties.c11 - ref_properties.c12,
        ref_properties.c44,
        ref_properties.E_Hill,
    ])
    invariant_errors = np.abs(test_values - ref_values) / ref_values
    reference_kelvin = kelvin_matrix(reference)
    frobenius = (
        np.linalg.norm(kelvin_matrix(test) - reference_kelvin)
        / np.linalg.norm(reference_kelvin)
    )
    return TensorErrors(float(frobenius), *map(float, invariant_errors))
