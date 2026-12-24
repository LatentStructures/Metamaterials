"""Independent periodic voxel cross-check using FFT-preconditioned CG.

The discretisation uses forward periodic differences and their exact adjoint,
with positive void stiffness. It deliberately differs from the solid-only
hex8 Galerkin discretisation and uses the corresponding §9.2 error budget.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft
from scipy.sparse.linalg import LinearOperator, cg

from src.fea.property_extraction import voigt_isotropic
from src.voigt import VOIGT_PAIRS


@dataclass(frozen=True)
class FFTResult:
    stiffness: np.ndarray | None
    residuals: tuple[float | None, ...]
    iterations: tuple[int, ...]
    status: tuple[str, ...]


def homogenize_fft(
    occ: np.ndarray, *, E: float, nu: float, void_ratio: float,
    relative_tolerance: float, max_iterations: int,
) -> FFTResult:
    """Return the unsymmetrised full stress tensor for six macrostrains."""
    grid = np.asarray(occ)
    if (grid.ndim != 3 or len(set(grid.shape)) != 1 or not grid.size
            or not np.isin(grid, (0, 1)).all() or not grid.any()):
        raise ValueError("expected a nonempty cubic binary occupancy")
    if not (0 < void_ratio <= 1 and 0 < relative_tolerance < 1 and max_iterations > 0):
        raise ValueError("invalid FFT solver parameters")
    solid = voigt_isotropic(E, nu)
    contrast = np.where(grid == 1, 1.0, void_ratio)
    resolution = grid.shape[0]
    shape = (3, *grid.shape)
    size = 3 * grid.size

    def strains(vector: np.ndarray) -> np.ndarray:
        u = vector.reshape(shape)
        gradient = [(np.roll(u, -1, axis=axis + 1) - u) * resolution
                    for axis in range(3)]
        return np.stack([
            gradient[j][i] if i == j else gradient[j][i] + gradient[i][j]
            for i, j in VOIGT_PAIRS
        ])

    mu, lam = solid[3, 3], solid[0, 1]

    def stress(strain: np.ndarray) -> np.ndarray:
        # Isotropic constitutive law in engineering shear convention.
        sigma = np.empty_like(strain)
        sigma[:3] = 2 * mu * strain[:3] + lam * strain[:3].sum(axis=0)
        sigma[3:] = mu * strain[3:]
        sigma *= contrast
        return sigma

    def adjoint(sigma: np.ndarray) -> np.ndarray:
        result = np.zeros(shape)
        for component, (i, j) in enumerate(VOIGT_PAIRS):
            value = sigma[component]
            result[i] += (np.roll(value, 1, axis=j) - value) * resolution
            if i != j:
                result[j] += (np.roll(value, 1, axis=i) - value) * resolution
        return result.ravel()

    def apply(vector: np.ndarray) -> np.ndarray:
        return adjoint(stress(strains(vector)))

    # Fourier symbol of the periodic scalar Laplacian. Its inverse removes
    # the grid-spacing dependence of the Krylov system; the mean is a null mode.
    frequency = 4 * resolution**2 * np.sin(np.pi * fft.fftfreq(resolution))**2
    laplace = (frequency[:, None, None] + frequency[None, :, None]
               + frequency[None, None, :])
    inverse = np.zeros_like(laplace)
    np.divide(1.0, laplace, out=inverse, where=laplace > 0)

    def precondition(vector: np.ndarray) -> np.ndarray:
        spectrum = fft.rfftn(vector.reshape(shape), axes=(1, 2, 3))
        return fft.irfftn(spectrum * inverse[..., :resolution // 2 + 1],
                          s=grid.shape, axes=(1, 2, 3)).ravel()

    operator = LinearOperator((size, size), matvec=apply, dtype=float)
    preconditioner = LinearOperator((size, size), matvec=precondition, dtype=float)
    C = np.empty((6, 6))
    residuals: list[float | None] = []
    iterations: list[int] = []
    statuses: list[str] = []
    for case in range(6):
        macrostrain = np.zeros((6, *grid.shape))
        macrostrain[case] = 1.0
        rhs = -adjoint(stress(macrostrain))
        rhs_norm = np.linalg.norm(rhs)
        count = 0

        def callback(_):
            nonlocal count
            count += 1

        # A homogeneous/reference load with exactly balanced stress has
        # the exact zero fluctuation solution on this discretisation.
        if rhs_norm == 0:
            solution, info, residual = np.zeros(size), 0, 0.0
        elif not np.isfinite(rhs_norm):
            solution, info, residual = np.zeros(size), -1, np.inf
        else:
            solution, info = cg(
                operator, rhs, M=preconditioner, rtol=relative_tolerance,
                atol=0.0, maxiter=max_iterations, callback=callback,
            )
            residual = float(np.linalg.norm(apply(solution) - rhs) / rhs_norm)
        passed = info == 0 and np.isfinite(residual) and residual <= relative_tolerance
        residuals.append(residual if np.isfinite(residual) else None)
        iterations.append(count)
        statuses.append("converged" if passed else "rejected_solver")
        if not passed:
            break
        C[:, case] = stress(macrostrain + strains(solution)).mean(axis=(1, 2, 3))
    complete = len(statuses) == 6 and all(s == "converged" for s in statuses)
    return FFTResult(C if complete else None, tuple(residuals),
                     tuple(iterations), tuple(statuses))
