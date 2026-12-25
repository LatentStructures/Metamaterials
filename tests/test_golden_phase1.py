"""Draft Phase 1 fixtures for tensor conventions, geometry and solver checks."""
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.probe_golden_capacity import (
    Anchor,
    HammingSeparationIndex,
    SeparationIndex,
)
from src.evaluation_golden import bootstrap_metrics, symmetrise_soft_grid
from src.fea.benchmarks import laminate_stiffness
from src.fea.golden_benchmarks import solid_cube_report
from src.fea.golden_fft import homogenize_fft
from src.fea.golden_hex8 import solid_hex8_mesh
from src.fea.golden_properties import golden_properties, kelvin_matrix, tensor_errors
from src.fea.property_extraction import voigt_isotropic
from src.geometry.golden_random_field import rasterize_random_field, sample_random_field
from src.geometry.golden_similarity import (
    apply_cube_op,
    canonicalize,
    cube_group_operations,
)
from src.validation.golden_labels import LabelLimits, PropertyRecord, validate_labels


@pytest.fixture
def config():
    return yaml.safe_load(Path("configs/golden_phase1.yaml").read_text())


def test_solid_cube_tensor_conventions(config):
    C = voigt_isotropic(**config["base_material"])
    p = golden_properties(C)
    assert p.E_Hill == pytest.approx(1.0)
    assert p.nu_Hill == pytest.approx(0.3)
    assert pytest.approx(1.0) == p.A
    assert pytest.approx(1.0) == p.E100
    assert pytest.approx(1.0) == p.E111
    assert p.nu100 == pytest.approx(0.3)
    assert kelvin_matrix(C)[3, 3] == pytest.approx(2 * C[3, 3])
    assert solid_cube_report(C, **config["base_material"], tolerance=1e-6)["passed"]


def test_shear_error_exposed_by_per_invariant_metric():
    C = np.zeros((6, 6))
    C[:3, :3] = 0.1
    np.fill_diagonal(C, [0.2, 0.2, 0.2, 0.001, 0.001, 0.001])
    changed = C.copy()
    changed[3:, 3:] *= 2
    errors = tensor_errors(changed, C)
    assert errors.c44 == pytest.approx(1.0)
    assert errors.frobenius < 0.05


def test_L7_is_warning_and_L8_rejects(config):
    rho = 0.3
    C = rho * voigt_isotropic(**config["base_material"])
    properties = golden_properties(C)
    stored = asdict(properties) | {"rho": rho}
    settings = config["base_material"] | {
        "hs_slack": 0.02, "limits": LabelLimits(**config["labels"])
    }
    result = validate_labels(C, rho, stored, (), **settings)
    assert result.accepted
    assert result.diagnostics["L7_warning"]
    duplicate = validate_labels(C, rho, stored, [
        PropertyRecord("earlier", rho, properties)
    ], **settings)
    assert not duplicate.accepted
    assert duplicate.checks["L8"] is False
    assert duplicate.diagnostics["property_duplicate_id"] == "earlier"
    inconsistent = validate_labels(C, rho, stored | {"E_Hill": 99.0}, (), **settings)
    assert inconsistent.checks["L6"] is False


def test_L5_detects_stiffness_directional_error(config):
    C = 0.1 * voigt_isotropic(**config["base_material"])
    C[3, 3] *= 1.15
    C[4, 4] *= 0.85
    properties = golden_properties(C)
    result = validate_labels(C, 0.5, asdict(properties) | {"rho": 0.5}, (),
                             **config["base_material"], hs_slack=0.02,
                             limits=LabelLimits(**config["labels"]))
    assert result.diagnostics["cubic_residuals"]["c44"] == pytest.approx(0.15)
    assert not result.checks["L5"]


def test_solid_mesh_omits_void_and_shares_nodes():
    grid = np.zeros((4, 4, 4), dtype=np.uint8)
    grid[0, 0, 0] = grid[1, 0, 0] = 1
    mesh = solid_hex8_mesh(grid)
    assert mesh.cells.shape == (2, 8)
    assert mesh.points.shape == (12, 3)
    assert len(set(mesh.cells[0]) & set(mesh.cells[1])) == 4


def test_canonical_hash_is_minimum_sha256():
    grid = np.random.default_rng(17).integers(0, 2, size=(4, 4, 4), dtype=np.uint8)
    canonical, _, identity = canonicalize(grid)
    hashes = [
        hashlib.sha256(b"v1|R=4|" + np.packbits(
            apply_cube_op(grid, axes, signs).ravel(), bitorder="little").tobytes()).hexdigest()
        for axes, signs in cube_group_operations()
    ]
    assert identity == min(hashes)
    assert canonicalize(canonical)[1] == identity


def test_random_field_requires_shortfall_and_replays(config):
    settings = {"master_seed": config["master_seed"], "release_floor": 2000,
                "max_frequency": 2, "mode_count": 5, "translations": ((0, 0, 0),)}
    with pytest.raises(ValueError, match="shortfall"):
        sample_random_field(0, 0, five_family_converged_capacity=2000, **settings)
    recipe = sample_random_field(0, 0, five_family_converged_capacity=1000, **settings)
    grid, _ = rasterize_random_field(recipe, 8)
    regenerated, _ = rasterize_random_field(recipe, 8)
    assert np.array_equal(grid, regenerated)
    for axes, signs in cube_group_operations():
        assert np.array_equal(grid, apply_cube_op(grid, axes, signs))


def test_soft_symmetry_and_bootstrap_reproducible():
    soft = np.random.default_rng(7).random((4, 4, 4))
    actions = [(axes, signs, (0, 0, 0)) for axes, signs in cube_group_operations()]
    symmetric = symmetrise_soft_grid(soft, actions)
    for axes, signs in cube_group_operations():
        np.testing.assert_allclose(symmetric, apply_cube_op(symmetric, axes, signs))
    rows = [{"nu_squared": 0.01}, {"nu_squared": 0.09}]
    results = bootstrap_metrics(rows, [("cubic", 0)] * 2, replicates=20, seed=7)
    assert results["nu_rmse"]["mean"] == pytest.approx(np.sqrt(0.05))
    assert results == bootstrap_metrics(rows, [("cubic", 0)] * 2, replicates=20, seed=7)


def test_fft_homogeneous_reference(config):
    result = homogenize_fft(
        np.ones((4, 4, 4), dtype=np.uint8), **config["base_material"],
        void_ratio=config["cross_check"]["void_ratio"],
        relative_tolerance=config["cross_check"]["relative_tolerance"],
        max_iterations=config["cross_check"]["max_iterations"],
    )
    np.testing.assert_allclose(result.stiffness, voigt_isotropic(**config["base_material"]),
                               atol=1e-12)


def test_fft_heterogeneous_reference(config):
    grid = np.zeros((4, 4, 4), dtype=np.uint8)
    grid[:2] = 1
    result = homogenize_fft(
        grid, **config["base_material"], void_ratio=0.5,
        relative_tolerance=config["cross_check"]["relative_tolerance"],
        max_iterations=config["cross_check"]["max_iterations"],
    )
    expected = laminate_stiffness(0.5, 1.0, 0.3, 0.5, 0.3)
    np.testing.assert_allclose(result.stiffness, expected, atol=1e-9)


def test_separation_index_add_keeps_generating_family():
    packed = np.packbits(np.zeros((4, 4, 4), dtype=np.uint8),
                         bitorder="little").tobytes()
    exact = Anchor("cubic_strut", 1, 0.2, "exact-hash", packed,
                   slot_index=7, attempt_index=1)
    exact_index = SeparationIndex(4, 0.02)
    exact_index.add(exact, "bcc_strut")
    assert exact.family_id == "cubic_strut"
    assert exact_index.accepted_by_family["bcc_strut"] == 1

    twin = Anchor("cubic_strut", 2, 0.3, "canonical-hash", packed,
                  raw_hash="raw-hash", slot_index=8, attempt_index=2)
    twin_index = HammingSeparationIndex(4, 0.02, proper_only=False)
    twin_index.add(twin, "gyroid")
    assert twin.family_id == "cubic_strut"
    assert twin_index.accepted_by_family["gyroid"] == 1


def test_cubic_residual_detects_normal_shear_coupling(config):
    C = np.zeros((6, 6))
    C[:3, :3] = 0.1
    np.fill_diagonal(C, [0.2, 0.2, 0.2, 0.001, 0.001, 0.001])
    C[0, 3] = C[3, 0] = 0.0001
    stored = asdict(golden_properties(C)) | {"rho": 0.5}
    result = validate_labels(C, 0.5, stored, (), **config["base_material"],
                             hs_slack=0.02, limits=LabelLimits(**config["labels"]))
    assert result.diagnostics["cubic_residuals"]["r_cub"] < 0.02
    assert result.diagnostics["cubic_residuals"]["c44"] > 0.02
    assert result.checks["L5"] is False


def test_independent_hex8_solid_cube():
    from src.fea.golden_reference_hex8 import reference_hex8

    C, residuals = reference_hex8(np.ones((4, 4, 4), dtype=np.uint8), E=1, nu=0.3,
                                 relative_tolerance=1e-8, max_iterations=5000)
    np.testing.assert_allclose(C, voigt_isotropic(1, 0.3), atol=1e-12)
    assert max(residuals) <= 1e-8


def test_affine_octet_reference_distinguishes_directional_and_hill_moduli():
    from src.fea.golden_benchmarks import axial_truss_reference

    C = axial_truss_reference('octet_truss')
    values = golden_properties(C)
    assert pytest.approx(1 / 9) == values.E100
    assert values.E_Hill == pytest.approx(53 / 333)
    bcc = axial_truss_reference('bcc_strut')
    assert bcc[0, 0] == pytest.approx(bcc[0, 1])
    assert bcc[3, 3] == pytest.approx(1 / 9)


def test_fft_preconditioned_reference_homogeneous():
    from src.fea.golden_reference_hex8 import reference_hex8

    C, residuals = reference_hex8(np.ones((4, 4, 4), dtype=np.uint8), E=1, nu=0.3,
                                 relative_tolerance=1e-8, max_iterations=5000, void_ratio=1e-6)
    np.testing.assert_allclose(C, voigt_isotropic(1, 0.3), atol=1e-12)
    assert max(residuals) <= 1e-8


def test_same_physics_crosscheck_reports_contrast_separately():
    from src.fea.golden_benchmarks import independent_comparison

    solid = voigt_isotropic(0.1, 0.3)
    report = independent_comparison(solid, solid.copy(), solid * 1.01, solid * 1.0001,
                                    tolerance=1e-4)
    assert report['passed']
    assert report['nominal_void_errors']['max_invariant'] == pytest.approx(0.01)
    assert report['sensitivity_void_errors']['max_invariant'] == pytest.approx(0.0001)
    assert not independent_comparison(solid, solid * 1.001, solid, solid, tolerance=1e-4)['passed']
    assert not independent_comparison(solid, solid, None, solid, tolerance=1e-4)['passed']


def test_laminate_reference_axis_rotation():
    from src.fea.golden_benchmarks import laminate_reference_report

    C = laminate_stiffness(0.5, 1.0, 0.3, 0.5, 0.3)
    assert laminate_reference_report(C, E=1, nu=0.3, phase_scale=0.5, fraction=0.5,
                                     axis=0, tolerance=1e-6)['passed']
    indices = [1, 0, 2, 4, 3, 5]
    rotated = C[np.ix_(indices, indices)]
    assert laminate_reference_report(rotated, E=1, nu=0.3, phase_scale=0.5, fraction=0.5,
                                     axis=1, tolerance=1e-6)['passed']
    assert not laminate_reference_report(C, E=1, nu=0.3, phase_scale=0.5, fraction=0.5,
                                         axis=1, tolerance=1e-6)['passed']
