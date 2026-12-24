"""Focused regression checks for the v1.2 geometry diagnostic path."""
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from src.data import probe_golden_capacity as probe
from src.data.probe_golden_capacity import (
    HammingSeparationIndex,
    SeparationIndex,
    _anchor_records,
    _batched_hamming_minima,
    _candidate_anchor_memberships,
    _derive_orbit_magnitudes,
    _eps_values,
    _fixtures,
    _patch_histogram,
    _restore_anchors,
    _spectral_landmarks,
    _spectral_subset_indices,
    _thin_feature_false_negative_report,
)
from src.geometry.golden_families import (
    MASTER_SEED,
    RESOLUTION,
    _closest_threshold,
    sample_and_rasterize,
    sample_recipe,
)
from src.geometry.golden_similarity import (
    apply_cube_op,
    canonicalize,
    cube_group_operations,
    delta_nd,
)
from src.validation.golden_geometry import (
    base_geometry_gates,
    full_integer_lattice,
    periodic_component_labels,
    pinch_count,
    winding_translations,
)


def test_delta_nd_is_zero_for_cube_symmetry_and_periodic_translation():
    rng = np.random.default_rng(91)
    original = (rng.random((16, 16, 16)) < 0.28).astype(np.uint8)
    axes, signs = next(iter(cube_group_operations()))
    twin = np.roll(
        apply_cube_op(original, axes, signs), (3, -5, 2), axis=(0, 1, 2))

    assert delta_nd(original, twin) == 0.0


def test_spectral_subset_bound_is_below_all_oriented_magnitude_deltas():
    rng = np.random.default_rng(117)
    left = rng.integers(0, 2, size=(8, 8, 8), dtype=np.uint8)
    right = rng.integers(0, 2, size=(8, 8, 8), dtype=np.uint8)
    left_magnitudes = _derive_orbit_magnitudes(left, 8)
    right_magnitudes = _spectral_landmarks(right, 8)
    selected = _spectral_subset_indices(8)
    assert len(selected) < left.size
    right_magnitude = np.abs(np.fft.fftn(right.astype(np.float64)))
    for index, (axes, signs) in enumerate(cube_group_operations()):
        oriented = apply_cube_op(left, axes, signs)
        magnitude = np.abs(np.fft.fftn(oriented.astype(np.float64)))
        exact_magnitude_energy = float(np.sum(
            (magnitude - right_magnitude) ** 2))
        lower_bound = float(np.sum(
            (left_magnitudes[index].astype(np.float64)
             - right_magnitudes.astype(np.float64)) ** 2))
        assert lower_bound <= exact_magnitude_energy + 1e-8
        np.testing.assert_allclose(
            left_magnitudes[index], magnitude.ravel()[selected], rtol=2e-6, atol=2e-5)


def test_thin_feature_false_negative_report_uses_selected_v4_threshold():
    fixture_report = {
        "thin_wall": {
            "expected_pass": False,
            "metrics": {
                "solid_removed_fraction": 0.0,
                "void_removed_fraction": 0.0,
                "opened_solid_v2": True,
            },
        },
        "thin_neck": {
            "expected_pass": False,
            "metrics": {
                "solid_removed_fraction": 0.05,
                "void_removed_fraction": 0.0,
                "opened_solid_v2": True,
            },
        },
        "valid_control": {
            "expected_pass": True,
            "metrics": {
                "solid_removed_fraction": 0.0,
                "void_removed_fraction": 0.0,
                "opened_solid_v2": True,
            },
        },
    }

    result = _thin_feature_false_negative_report(fixture_report, 0.02)

    assert result["eps_open"] == 0.02
    assert result["known_thin_feature_fixture_count"] == 2
    assert result["false_negative_count"] == 1
    assert result["false_negative_rate"] == 0.5
    assert result["passes_by_fixture"] == {
        "thin_wall": True,
        "thin_neck": False,
    }


def test_contract_v4_fixtures_fail_at_the_exhaustive_sweep_upper_bound():
    fixture_report = _fixtures(RESOLUTION)

    assert fixture_report["all_expected"] is True
    for name in ("thin_wall", "thin_neck"):
        assert fixture_report[name]["pre_opening_v2"] is True
        assert fixture_report[name]["pre_opening_v6"] is True
        assert fixture_report[name]["pass_at_0.04"] is False

    false_negatives = _thin_feature_false_negative_report(fixture_report, 0.04)
    assert false_negatives["known_thin_feature_fixture_count"] == 2
    assert false_negatives["false_negative_count"] == 0


def test_delta_nd_matches_brute_force_over_group_and_all_translations():
    rng = np.random.default_rng(93)
    first = (rng.random((4, 4, 4)) < 0.35).astype(np.uint8)
    second = (rng.random((4, 4, 4)) < 0.42).astype(np.uint8)
    brute = min(
        np.mean(first != np.roll(
            apply_cube_op(second, axes, signs), shift, axis=(0, 1, 2)))
        for axes, signs in cube_group_operations()
        for shift in product(range(4), repeat=3)
    )

    assert delta_nd(first, second) == brute


def test_separation_index_rejects_a_translated_cube_symmetry_twin():
    rng = np.random.default_rng(92)
    original = (rng.random((16, 16, 16)) < 0.31).astype(np.uint8)
    axes, signs = next(iter(cube_group_operations()))
    twin = np.roll(
        apply_cube_op(original, axes, signs), (-2, 4, 1), axis=(0, 1, 2))
    first, _, first_hash = canonicalize(original)
    second, _, second_hash = canonicalize(twin)

    index = SeparationIndex(16, 0.01)
    first_prepared = index.prepare(first)
    second_prepared = index.prepare(second)
    separated, anchor = index.separated(
        first_prepared, 0, float(first.mean()), first_hash)
    assert separated and anchor is not None
    index.add(anchor, "fixture")

    separated, _ = index.separated(
        second_prepared, 0, float(second.mean()), second_hash)
    assert not separated


def test_separation_index_keeps_spectrally_distinct_equal_density_cells():
    rng = np.random.default_rng(95)
    first = np.zeros((8, 8, 8), dtype=np.uint8)
    second = np.zeros_like(first)
    first.ravel()[rng.choice(first.size, first.size // 3, replace=False)] = 1
    second.ravel()[rng.choice(second.size, second.size // 3, replace=False)] = 1
    assert delta_nd(first, second) > 0.02
    canonical_a, _, hash_a = canonicalize(first)
    canonical_b, _, hash_b = canonicalize(second)

    index = SeparationIndex(8, 0.02)
    prepared_a = index.prepare(canonical_a, raw_grid=first)
    prepared_b = index.prepare(canonical_b, raw_grid=second)
    separated, anchor = index.separated(prepared_a, 3, float(first.mean()), hash_a)
    assert separated and anchor is not None
    index.add(anchor, "fixture")
    separated, _ = index.separated(prepared_b, 3, float(second.mean()), hash_b)
    assert separated


def test_patch_histogram_is_orbit_invariant_and_its_bound_is_safe():
    rng = np.random.default_rng(96)
    first = (rng.random((4, 4, 4)) < 0.35).astype(np.uint8)
    axes, signs = next(iter(cube_group_operations()))
    twin = np.roll(apply_cube_op(first, axes, signs), (1, 2, 3), axis=(0, 1, 2))
    np.testing.assert_array_equal(_patch_histogram(first), _patch_histogram(twin))

    for _ in range(4):
        second = (rng.random((4, 4, 4)) < 0.35).astype(np.uint8)
        tau = 0.02
        lower_bound = np.abs(_patch_histogram(first) - _patch_histogram(second)).sum()
        if lower_bound > 16 * tau * first.size:
            assert delta_nd(first, second) > tau


def test_twin_audit_separates_proper_rotations_from_reflections():
    rng = np.random.default_rng(94)
    original = (rng.random((16, 16, 16)) < 0.27).astype(np.uint8)
    reflected = np.flip(original, axis=0).copy()
    first, _, first_hash = canonicalize(original)
    second, _, second_hash = canonicalize(reflected)
    assert first_hash == second_hash

    index24 = HammingSeparationIndex(16, 0.01, proper_only=True)
    first_prepared = SeparationIndex.prepare(first, raw_grid=original)
    second_prepared = SeparationIndex.prepare(second, raw_grid=reflected)
    separated, anchor = index24.separated(
        first_prepared, 0, float(first.mean()), first_hash)
    assert separated and anchor is not None
    index24.add(anchor, "fixture")
    separated24, _ = index24.separated(
        second_prepared, 0, float(second.mean()), second_hash)
    assert separated24

    index48 = HammingSeparationIndex(16, 0.01, proper_only=False)
    separated, anchor = index48.separated(
        first_prepared, 0, float(first.mean()), first_hash)
    assert separated and anchor is not None
    index48.add(anchor, "fixture")
    separated48, _ = index48.separated(
        second_prepared, 0, float(second.mean()), second_hash)
    assert not separated48


def test_batched_twin_distances_match_direct_hamming(monkeypatch):
    rng = np.random.default_rng(123)
    raw = rng.integers(0, 2, size=(8, 8, 8), dtype=np.uint8)
    other = rng.integers(0, 2, size=raw.shape, dtype=np.uint8)
    canonical, _, canonical_hash = canonicalize(raw)
    candidate = SeparationIndex.prepare(canonical, raw_grid=raw)
    anchors = []
    for grid in (np.flip(raw, axis=0), other):
        prepared = SeparationIndex.prepare(grid, raw_grid=grid)
        _, anchor = HammingSeparationIndex(8, 0.02, True).separated(
            prepared, 0, float(grid.mean()), canonical_hash)
        anchors.append(anchor)
    for proper_only in (True, False):
        source = raw if proper_only else canonical
        expected = [
            min(float(np.mean(apply_cube_op(source, axes, signs) != grid))
                for axes, signs in cube_group_operations(proper_only=proper_only))
            for grid in (np.flip(raw, axis=0), other)
        ]
        assert _batched_hamming_minima(candidate, anchors, proper_only, {}, 8) == expected
        with monkeypatch.context() as fallback:
            fallback.delattr(np, "bitwise_count", raising=False)
            assert _batched_hamming_minima(candidate, anchors, proper_only, {}, 8) == expected


def test_hamming_audit_cache_distinguishes_reflections_with_same_canonical_hash():
    rng = np.random.default_rng(97)
    original = (rng.random((16, 16, 16)) < 0.30).astype(np.uint8)
    reflected = np.flip(original, axis=0).copy()
    first, _, first_hash = canonicalize(original)
    reflected_grid, _, reflected_hash = canonicalize(reflected)
    assert first_hash == reflected_hash

    index = HammingSeparationIndex(16, 0.01, proper_only=True)
    first_prepared = SeparationIndex.prepare(first, raw_grid=original)
    reflected_prepared = SeparationIndex.prepare(
        reflected_grid, raw_grid=reflected)
    separated, anchor = index.separated(
        first_prepared, 0, float(original.mean()), first_hash)
    assert separated and anchor is not None
    index.add(anchor, "fixture")

    # The 24-rotation metric excludes reflections, so this candidate is
    # separated at zero shift despite sharing 48-group canonical identity.
    separated, _ = index.separated(
        reflected_prepared, 0, float(reflected.mean()), reflected_hash)
    assert separated
    # The original at zero shift remains an exact twin; a cached answer for
    # the reflected raw grid must not leak across the shared canonical hash.
    separated, _ = index.separated(
        first_prepared, 0, float(original.mean()), first_hash)
    assert not separated


def test_pinch_count_detects_face_diagonal_and_body_diagonal_pairs():
    full = np.ones((8, 8, 8), dtype=np.uint8)
    assert pinch_count(full) == 0

    face_diagonal = np.zeros_like(full)
    face_diagonal[3, 3, 3] = 1
    face_diagonal[4, 4, 3] = 1
    assert pinch_count(face_diagonal) > 0

    body_diagonal = np.zeros_like(full)
    body_diagonal[3, 3, 3] = 1
    body_diagonal[4, 4, 4] = 1
    assert pinch_count(body_diagonal) > 0


def test_vectorized_pinch_count_matches_independent_periodic_enumeration():
    rng = np.random.default_rng(5)
    mask = (rng.random((8, 8, 8)) < 0.35).astype(np.uint8)
    expected = 0
    size = mask.shape[0]
    for start in product(range(size), repeat=3):
        for axis_a in range(3):
            for axis_b in range(axis_a + 1, 3):
                face = []
                for offset_a, offset_b in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    point = list(start)
                    point[axis_a] = (point[axis_a] + offset_a) % size
                    point[axis_b] = (point[axis_b] + offset_b) % size
                    face.append(int(mask[tuple(point)]))
                expected += int(
                    face[0] == face[3] and face[1] == face[2]
                    and face[0] != face[1]
                )

        cube = [tuple((start[axis] + offset[axis]) % size for axis in range(3))
                for offset in product((0, 1), repeat=3)]
        values = [int(mask[point]) for point in cube]
        if sum(values) in (2, 6):
            minority = [point for point, value in zip(cube, values, strict=True)
                        if value == (sum(values) == 2)]
            expected += int(all(
                minority[0][axis] != minority[1][axis] for axis in range(3)
            ))

    assert pinch_count(mask) == expected


def test_edge_touching_load_path_passes_v2_but_fails_v6():
    mask = np.zeros((16, 16, 16), dtype=np.uint8)
    for coordinate in range(16):
        mask[coordinate, 0, 0] = 1
        mask[0, coordinate, 0] = 1
        mask[0, 0, coordinate] = 1
    mask[1, 1, 1] = 1

    gates = base_geometry_gates(mask, float(mask.mean()))

    assert gates["v2"]
    assert not gates["v6"]
    assert gates["n_solid6"] == 2
    assert gates["pinch_count"] > 0


def test_weighted_winding_finds_full_and_diagonal_cycle_lattices():
    full = np.ones((8, 8, 8), dtype=np.uint8)
    labels, count = periodic_component_labels(full, 6)
    cycles = winding_translations(full, 6, labels, count)
    assert count == 1
    assert full_integer_lattice(cycles[1])

    diagonal = np.zeros_like(full)
    diagonal[np.arange(8), np.arange(8), np.arange(8)] = 1
    labels, count = periodic_component_labels(diagonal, 26)
    cycles = winding_translations(diagonal, 26, labels, count)
    assert count == 1
    assert cycles[1]
    assert not full_integer_lattice(cycles[1])


def test_checkpoint_record_regenerates_the_same_anchor():
    family = "gyroid"
    recipe, grid, _ = sample_and_rasterize(
        family, 0, attempt_index=3, resolution=RESOLUTION, master_seed=MASTER_SEED)
    canonical, _, canonical_hash = canonicalize(grid)
    prepared = SeparationIndex.prepare(canonical, raw_grid=grid)
    index = SeparationIndex(RESOLUTION, 0.02)
    separated, anchor = index.separated(
        prepared, recipe.density_bin, float(grid.mean()), canonical_hash)
    assert separated and anchor is not None
    anchor.family_id = family
    anchor.slot_index = 0
    anchor.attempt_index = 3
    anchor.acceptance_mask = 1
    index.add(anchor, family)

    records = _anchor_records({canonical_hash: anchor}, {})
    assert "packed" not in records[0]
    restored = SeparationIndex(RESOLUTION, 0.02)
    exact, twins = _restore_anchors(
        records, {0: restored}, RESOLUTION, MASTER_SEED, len(_eps_values()))

    assert restored.accepted_by_family[family] == 1
    assert dict(restored.accepted_by_family_density) == {(family, recipe.density_bin): 1}
    bucket = restored.by_density_bin[SeparationIndex._bin(float(grid.mean()))]
    assert len(bucket) == 1
    assert bucket[0].packed == anchor.packed
    assert bucket[0].canonical_hash == canonical_hash
    assert bucket[0].slot_index == 0
    assert bucket[0].attempt_index == 3
    assert exact == {canonical_hash: bucket[0]}
    assert not twins


def test_retry_keeps_density_and_advances_mode_using_the_local_slot():
    first = sample_recipe("schwarz_p", 11)
    retry = sample_recipe("schwarz_p", 11, attempt_index=1)
    assert first.slot_id == retry.slot_id
    assert first.density_bin == retry.density_bin == 1
    assert first.target_density == retry.target_density
    assert (first.mode, retry.mode) == ("blend_sheet", "blend_network")
    key = f"v1|schwarz_p|{retry.slot_id}|1|{MASTER_SEED}"
    assert retry.seed() == int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


def test_probe_counts_actual_candidates_in_ascending_slot_retry_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "_fixtures", lambda resolution: {"all_expected": True})
    monkeypatch.setattr(probe, "base_geometry_gates", lambda grid, density: dict.fromkeys(
        ("v1", "v2", "v3", "v6"), False))
    monkeypatch.setattr(
        probe, "sample_and_rasterize",
        lambda family, slot, attempt, resolution, seed: (
            sample_recipe(family, slot, attempt, seed), None, {}),
    )
    report = probe.run_probe((20, 40), tmp_path / "probe.json", progress_every=0)
    assert all(report["family_converged"].values())
    assert report["contract_capacity_schedule"] is False
    assert report["capacity_total_is_converged"] is False
    assert report["release_floor_supported_by_geometry_probe"] is False
    ledger = Path(report["candidate_stream_policy"]["attempt_ledger"])
    records = [json.loads(line) for line in ledger.read_text().splitlines()]
    family_count = len(probe.GOLDEN_FAMILIES)
    assert len(records) == 40 * family_count
    order_rng = np.random.Generator(np.random.PCG64(MASTER_SEED + 6))
    for attempt in range(10):
        order = order_rng.permutation(probe.GOLDEN_FAMILIES).tolist()
        assert report["family_order_by_pass"][attempt]["family_order"] == order
        for slot in range(2):
            start = (2 * attempt + slot) * family_count
            recipes = [record["recipe"] for record in records[start:start + family_count]]
            assert [recipe["family_id"] for recipe in recipes] == order
            assert {recipe["attempt_index"] for recipe in recipes} == {attempt}
            assert {recipe["density_bin"] for recipe in recipes} == {slot}


def test_same_pass_geometry_blocker_applies_without_retention():
    grid = np.zeros((8, 8, 8), dtype=np.uint8)
    candidate = SeparationIndex.prepare(grid)
    index = SeparationIndex(8, 0.02)
    _, blocker = index.separated(candidate, 0, 0.2, "earlier")
    assert blocker is not None
    blocker.acceptance_mask = 0b11
    assert _candidate_anchor_memberships(
        {}, 0b01, 0.2, 0.02, {"earlier": blocker}) == [(blocker, 0b01)]
    assert _candidate_anchor_memberships({}, 0b01, 0.2, 0.02, {}) == []


def test_separation_index_matches_bruteforce_delta_nd():
    """The spectral energy prefilter must never change a separation decision.

    ``delta_nd`` is the definition the contract uses, so the online index is
    checked against it directly. The fixture deliberately mixes independent
    fields, an exact translated/rotated twin, and a small perturbation that the
    energy bound must send down the exact path.
    """
    rng = np.random.default_rng(17)
    grids = []
    for _ in range(6):
        canonical, _, canonical_hash = canonicalize(
            (rng.random((8, 8, 8)) < 0.30).astype(np.uint8))
        grids.append((canonical, canonical_hash))
    twin = np.roll(apply_cube_op(grids[0][0], (1, 2, 0), (1, -1, 1)),
                   (2, -3, 1), axis=(0, 1, 2))
    canonical_twin, _, twin_hash = canonicalize(twin)
    grids.append((canonical_twin, twin_hash))
    perturbed = np.where(rng.random((8, 8, 8)) < 0.01, 1 - grids[1][0], grids[1][0])
    canonical_perturbed, _, perturbed_hash = canonicalize(perturbed)
    grids.append((canonical_perturbed, perturbed_hash))

    for tau in (0.02, 0.15, 0.30):
        index = SeparationIndex(8, tau)
        accepted: list[np.ndarray] = []
        for grid, canonical_hash in grids:
            prepared = index.prepare(grid)
            expected = all(delta_nd(grid, other) > tau for other in accepted)
            separated, anchor = index.separated(
                prepared, 0, float(grid.mean()), canonical_hash)
            assert separated == expected, (tau, canonical_hash)
            if separated and anchor is not None:
                accepted.append(grid)
                index.add(anchor, "fixture")


def test_replay_resume_preserves_decisions(tmp_path, monkeypatch):
    from src.data.golden_capacity_replay import replay

    rng = np.random.default_rng(12)
    grids = [(rng.random((8, 8, 8)) < 0.3).astype(np.uint8) for _ in range(4)]
    grids[1] = np.roll(grids[0], 1, axis=0)
    records = [{"family": "cubic_strut", "slot_index": i, "attempt_index": i // 2,
                "round_index": 0, "density_bin": 0, "rho": float(grid.mean()),
                "canonical_hash": canonicalize(grid)[2]} for i, grid in enumerate(grids)]
    calls = []

    def generate(family, slot, attempt, resolution, seed):
        calls.append(slot)
        if slot == 2 and len(calls) == 3:
            raise KeyboardInterrupt
        return None, grids[slot], {}

    monkeypatch.setattr(probe, "sample_and_rasterize", generate)
    path = tmp_path / "replay.sqlite"
    with pytest.raises(KeyboardInterrupt):
        replay(records, 8, MASTER_SEED, path, "identity", 0, 1)
    resumed, _ = replay(records, 8, MASTER_SEED, path, "identity", 0, 1)
    assert calls == [0, 1, 2, 2, 3]
    uninterrupted, _ = replay(records, 8, MASTER_SEED, tmp_path / "fresh.sqlite", "identity", 0, 1)
    assert resumed.accepted_by_family == uninterrupted.accepted_by_family
    assert resumed.accepted_by_family["cubic_strut"] == 3
    with pytest.raises(ValueError, match="does not match"):
        replay(records, 8, MASTER_SEED, path, "other identity", 0, 1)


def test_threshold_minimizes_achievable_density_with_large_tie_blocks():
    field = np.repeat([0.0, 1.0, 2.0, 3.0], [2, 5, 10, 3])
    threshold, occ = _closest_threshold(field, 0.5)
    assert threshold == 1.0
    assert occ.sum() == 7

    field = np.array([0.0, 0.8e-12, 1.6e-12, 1.0])
    threshold, occ = _closest_threshold(field, 0.5)
    assert threshold == 0.0
    assert occ.sum() == 2


def test_attempt_zero_varies_mode_within_every_density_bin():
    for density_bin in range(10):
        recipes = [sample_recipe("gyroid", density_bin + 10*i) for i in range(4)]
        assert len({r.mode for r in recipes}) == 4
    recipe = sample_recipe("cubic_strut", 0)
    density_position = (recipe.target_density - 0.10) / 0.05
    radius_position = (recipe.m_ax - 0.7) / 0.6
    assert density_position != pytest.approx(radius_position)


def test_conditional_random_field_screen_guards_shortfall(tmp_path):
    with pytest.raises(ValueError, match="converged five-family shortfall"):
        probe.run_probe((20, 40), tmp_path / "invalid.json",
                        screening={"five_family_capacity": 2000})


def test_screened_probe_adds_candidate_to_joint_attempt_order(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "_fixtures", lambda resolution: {"all_expected": True})
    monkeypatch.setattr(probe, "base_geometry_gates", lambda grid, density: dict.fromkeys(
        ("v1", "v2", "v3", "v6"), False))
    monkeypatch.setattr(probe, "sample_and_rasterize", lambda f, s, a, r, seed:
                        (sample_recipe(f, s, a, seed), None, {}))
    monkeypatch.setattr(probe, "rasterize_random_field", lambda recipe, resolution: (None, {}))
    screening = {"five_family_capacity": 1500, "five_family_report_sha256": "synthetic",
                 "random_field": {"max_frequency": 2, "mode_count": 3, "translations": [[0, 0, 0]]}}
    report = probe.run_probe((20, 40), tmp_path / "screen.json", screening=screening,
                             progress_every=0)
    assert report["families"] == [*probe.GOLDEN_FAMILIES, "sym_random_field"]
    assert report["candidate_gate_counts"]["sym_random_field"]["candidates"] == 40
    assert report["random_field_screening"] == screening
    assert report["capacity_total_is_converged"] is False
