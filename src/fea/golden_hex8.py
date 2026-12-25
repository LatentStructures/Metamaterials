"""Draft solid-only periodic hex8 homogenization for DATASET_SCOPE.md §6.3.

Qualification requires the Phase 0 geometry results and the Phase 1 solver
fixtures. The legacy homogenizer does not import this module.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import basix.ufl
import dolfinx
import numpy as np
import scipy
import scipy.sparse as sp
import ufl
from dolfinx import fem
from dolfinx import mesh as dmesh
from mpi4py import MPI
from scipy.sparse.linalg import LinearOperator, cg

from src.fea.property_extraction import voigt_isotropic
from src.voigt import VOIGT_PAIRS


@dataclass(frozen=True)
class SolidMesh:
    points: np.ndarray
    cells: np.ndarray


def solid_hex8_mesh(occ: np.ndarray) -> SolidMesh:
    """Create compact solid-only cells in Basix reference-hexahedron order."""
    grid = np.asarray(occ)
    if grid.ndim != 3 or len(set(grid.shape)) != 1 or not grid.shape[0]:
        raise ValueError("expected a nonempty cubic occupancy array")
    if not np.isin(grid, (0, 1)).all() or not grid.any():
        raise ValueError("occupancy must be binary and contain solid voxels")
    resolution = grid.shape[0]
    corners = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ])
    node_coordinates = np.argwhere(grid == 1)[:, None, :] + corners
    side = resolution + 1
    indices = np.ravel_multi_index(node_coordinates.reshape(-1, 3).T, (side,) * 3)
    node_ids, inverse = np.unique(indices, return_inverse=True)
    nodes = np.column_stack(np.unravel_index(node_ids, (side,) * 3))
    return SolidMesh(
        points=nodes.astype(np.float64) / resolution,
        cells=inverse.reshape(-1, 8).astype(np.int64),
    )


@dataclass(frozen=True)
class LoadCase:
    index: int
    iterations: int
    relative_residual: float | None
    status: str
    near_tolerance: bool


@dataclass(frozen=True)
class Hex8Result:
    stiffness: np.ndarray | None
    load_cases: tuple[LoadCase, ...]
    mesh_vertices: int
    mesh_cells: int
    periodic_dofs: int
    elapsed_seconds: float
    solver_environment: dict[str, object]


def homogenize_hex8(
    occ: np.ndarray,
    *,
    E: float,
    nu: float,
    relative_tolerance: float,
    max_iterations: int,
    near_tolerance_factor: float,
    homogeneous_benchmark: bool = False,
    benchmark_material_scale: np.ndarray | None = None,
) -> Hex8Result:
    """Assemble six full-stress load cases on a serial periodic solid mesh.

    CG works on the quotient by rigid translations. The expanded solution
    is shifted to zero solid-volume mean before stress integration. The
    supplied tolerance and iteration limit are explicit configuration inputs.
    A failed load case makes the stiffness unavailable.
    """
    if MPI.COMM_WORLD.size != 1:
        raise ValueError("the draft solver requires one MPI rank per cell")
    if not (
        np.isfinite(relative_tolerance)
        and 0.0 < relative_tolerance < 1.0
        and max_iterations > 0
        and np.isfinite(near_tolerance_factor)
        and near_tolerance_factor >= 1.0
    ):
        raise ValueError("invalid solver limits")
    occ = np.asarray(occ)
    if homogeneous_benchmark and not np.all(occ == 1):
        raise ValueError("homogeneous benchmark requires a fully solid cell")
    if (benchmark_material_scale is not None and
            (not np.all(occ == 1) or benchmark_material_scale.shape != occ.shape
             or not np.isfinite(benchmark_material_scale).all() or np.any(benchmark_material_scale <= 0))):
        raise ValueError("heterogeneous benchmark requires a fully solid cell and positive material scales")
    material = voigt_isotropic(E, nu)
    mu = material[3, 3]
    lam = material[0, 1]
    started = time.perf_counter()
    solid_mesh = solid_hex8_mesh(occ)
    resolution = occ.shape[0]
    coordinate_element = basix.ufl.element(
        "Lagrange", "hexahedron", 1, shape=(3,)
    )
    mesh = dmesh.create_mesh(
        MPI.COMM_SELF, solid_mesh.cells, coordinate_element, solid_mesh.points
    )
    space = fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    if space.dofmap.index_map_bs != 3:
        raise RuntimeError("expected three displacement DOFs per node")

    # Periodic classes use integer lattice coordinates in DOF order. The
    # expansion maps every boundary copy to the same reduced displacement.
    lattice = np.rint(space.tabulate_dof_coordinates() * resolution).astype(int)
    lattice_ids = np.ravel_multi_index((lattice % resolution).T, (resolution,) * 3)
    _, masters = np.unique(lattice_ids, return_inverse=True)
    n_nodes = len(lattice)
    n_master = int(masters.max()) + 1
    reduced_dofs = 3 * masters[:, None] + np.arange(3)
    expansion = sp.csr_matrix(
        (np.ones(3 * n_nodes), (np.arange(3 * n_nodes), reduced_dofs.ravel())),
        shape=(3 * n_nodes, 3 * n_master),
    )

    dx = ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": 2})
    trial = ufl.TrialFunction(space)
    test = ufl.TestFunction(space)
    macrostrain = fem.Constant(mesh, np.zeros((3, 3)))
    displacement = fem.Function(space)

    def strain(u):
        return ufl.sym(ufl.grad(u))

    material_scale = 1.0
    if benchmark_material_scale is not None:
        scale_space = fem.functionspace(mesh, ("DG", 0))
        material_scale = fem.Function(scale_space)
        centers = scale_space.tabulate_dof_coordinates()
        voxel_ids = np.floor(centers * resolution).astype(int)
        material_scale.x.array[:] = benchmark_material_scale[tuple(voxel_ids.T)]

    def stress(e):
        return material_scale * (2.0 * mu * e + lam * ufl.tr(e) * ufl.Identity(3))

    stiffness_form = fem.form(ufl.inner(stress(strain(trial)), strain(test)) * dx)
    force_form = fem.form(-ufl.inner(stress(macrostrain), strain(test)) * dx)
    matrix = fem.assemble_matrix(stiffness_form).to_scipy().tocsr()
    reduced = (expansion.T @ matrix @ expansion).tocsr()
    del matrix
    diagonal = reduced.diagonal()
    if np.any(diagonal <= 0.0) or not np.isfinite(diagonal).all():
        raise RuntimeError("periodic stiffness has an invalid diagonal")
    inverse_diagonal = 1.0 / diagonal

    def project_translations(vector: np.ndarray) -> np.ndarray:
        nodal = vector.reshape(n_master, 3)
        return (nodal - nodal.mean(axis=0)).ravel()

    # Constant translations are the three known null vectors. Projecting
    # the preconditioner keeps CG in their orthogonal complement.
    projected_preconditioner = LinearOperator(
        reduced.shape,
        matvec=lambda x: project_translations(inverse_diagonal * project_translations(x)),
        dtype=np.float64,
    )
    total_stress = stress(macrostrain + strain(displacement))
    stress_forms = [
        fem.form(total_stress[i, j] * dx) for i, j in VOIGT_PAIRS
    ]
    mean_forms = [fem.form(displacement[i] * dx) for i in range(3)]
    volume = fem.assemble_scalar(fem.form(fem.Constant(mesh, 1.0) * dx))
    if not np.isclose(volume, occ.mean(), rtol=1e-10, atol=1e-12):
        raise RuntimeError("assembled solid volume disagrees with voxel occupancy")
    C = np.empty((6, 6), dtype=np.float64)
    cases: list[LoadCase] = []

    for case, (i, j) in enumerate(VOIGT_PAIRS):
        e = np.zeros((3, 3))
        e[i, j] = e[j, i] = 1.0 if i == j else 0.5
        macrostrain.value = e
        raw_rhs = expansion.T @ fem.assemble_vector(force_form).array
        rhs = project_translations(raw_rhs)
        rhs_norm = np.linalg.norm(raw_rhs)
        if homogeneous_benchmark or benchmark_material_scale is not None:
            # Analytic benchmark load cases may have a balanced zero force.
            # Production retains the stricter zero-RHS rejection policy.
            force_scale = np.linalg.norm(reduced.data) / resolution
            if rhs_norm <= np.finfo(float).eps * force_scale * near_tolerance_factor:
                cases.append(LoadCase(case, 0, 0.0, "converged", False))
                displacement.x.array[:] = 0.0
                C[:, case] = [fem.assemble_scalar(form) for form in stress_forms]
                continue
        if rhs_norm == 0.0 or not np.isfinite(rhs_norm):
            cases.append(LoadCase(case, 0, None, "invalid_rhs", False))
            break
        iterations = 0

        def count_iteration(_):
            nonlocal iterations
            iterations += 1

        solution, info = cg(
            reduced, rhs, rtol=relative_tolerance, atol=0.0,
            maxiter=max_iterations, M=projected_preconditioner,
            callback=count_iteration,
        )
        residual = float(np.linalg.norm(reduced @ solution - raw_rhs) / rhs_norm)
        passed = info == 0 and np.isfinite(residual) and residual <= relative_tolerance
        cases.append(LoadCase(
            case, iterations, residual if np.isfinite(residual) else None,
            "converged" if passed else "rejected_solver",
            bool(residual >= relative_tolerance / near_tolerance_factor
                 and residual <= relative_tolerance * near_tolerance_factor),
        ))
        if not passed:
            break

        displacement.x.array[:] = expansion @ solution
        mean = np.array([fem.assemble_scalar(form) for form in mean_forms]) / volume
        displacement.x.array.reshape(-1, 3)[:] -= mean
        # The total unit-cell volume is exactly one. Integrating the solid
        # stress therefore gives the full-cell-average stress directly.
        C[:, case] = [fem.assemble_scalar(form) for form in stress_forms]

    complete = len(cases) == 6 and all(case.status == "converged" for case in cases)
    return Hex8Result(
        stiffness=C if complete else None,
        load_cases=tuple(cases),
        mesh_vertices=len(solid_mesh.points),
        mesh_cells=len(solid_mesh.cells),
        periodic_dofs=3 * n_master,
        elapsed_seconds=time.perf_counter() - started,
        solver_environment={
            "dolfinx": dolfinx.__version__, "basix": basix.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "mpi_ranks_per_cell": MPI.COMM_WORLD.size,
            "thread_environment": {name: os.environ.get(name) for name in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                    "MKL_NUM_THREADS", "BLIS_NUM_THREADS")},
            "reduction_order": "serial cell assembly and ordered six load cases",
        },
    )
