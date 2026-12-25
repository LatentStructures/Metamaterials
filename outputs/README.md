# outputs/ — results at a glance

Entry point for reviewers. Each directory has a cite-map; read this first to know what to cite.

## Modular layout

Results are grouped by provenance so tracked, citable evidence is separated from
local workstation diagnostics:

| Module | Directories | Tracked? | Role |
|---|---|---|---|
| Tracked legacy baseline | `acceptance_30k/`, `ablation_30k/`, `synthetic_30k/`, `evaluate/`, `README.md` | Yes | Historical 30k-run evidence; `evaluate/` is stale bug evidence (**never cite**). |
| Cited workstation evidence | `final_acceptance/`, `final_acceptance_v1f/`, `ema_validation/`, `ema_validation_v1f/`, `audit/`, `review/`, plus cited root-level `*.json` / `training_profile.txt` | No (local) | Corrected-proxy V1/V1f results, EMA selection, audits and review packs; see the tables below for exact citations. |
| v1.2 local diagnostics | `phase0_*/`, `golden_*` | No (local) | 64³ Phase 0, pilot, readiness and numerical qualification runs on the workstation. |
| Local scratch | `_scratch/`, `samples/`, `diag/`, `filter_timing/`, `audit_clamp*/`, `audit_sampling_batch/` | No (local) | Reproducible one-off runs, caches and profiles; not citation targets except where noted in `docs/PROJECT_REFERENCE.md` §8.7. |

Only text/tabular/small-JSON evidence inside tracked modules is committed; `.npy`,
`.h5`, `.stl` and large local run directories stay ignored. See `.gitignore` for
the exact rule order.

## Current v1.2 geometry evidence (2026-12-20)

The local 64³ Phase 0 diagnostic completed under DL-6. It processed 16,000 attempts across the five active families and retained 1,560 separated cells at provisional `eps_open = 0.04`, `tau_nd = 0.02`. The ascending-family replay retains 1,559. Both mandatory thin-feature fixtures failed as expected (0/2 false negatives), and report recovery completed in 26 min 17 s. All families remain unsaturated. The report is at [`phase0_local.CSbrgs/phase0_report.json`](phase0_local.CSbrgs/phase0_report.json). The owner approved a smaller provisional pre-release pilot; no v1.2 FEA labels, trained model or qualified golden dataset exist. See [PROGRESS.md](../PROGRESS.md) and the [handoff](../hand-off.md).

**Historical baseline evidence (2026-10-22):** Option-B proxy corrected to periodic boundaries (matching the hard filter). Two matched pipelines: **V1** (original `data/`, 87.7% valid) and **V1f** (gate-only corrected `data/v1f/`, 100% valid).

## Historical V1/V1f results — corrected proxy

| # | result | set | number | details |
|---|---|---|---|---|
| A | **V1 physics-on** | 50 held-out / 108 off-manifold | **88.0%** / **95.4%** (0 failures) | [`final_acceptance/summary.md`](final_acceptance/summary.md) |
| B | **V1 λ₁=0** | 50 held-out / 108 off-manifold | **94.0%** / **98.1%** (0 failures) | [`final_acceptance/summary.md`](final_acceptance/summary.md) |
| C | **V1f physics-on** | 50 held-out / 108 off-manifold | **90.0%** / **95.4%** (0 failures) | [`final_acceptance_v1f/summary.md`](final_acceptance_v1f/summary.md) |
| D | **V1f λ₁=0** | 50 held-out / 108 off-manifold | **94.0%** / **96.3%** (0 failures) | [`final_acceptance_v1f/summary.md`](final_acceptance_v1f/summary.md) |

**Corrected-target multi-draw (V1f, 108 × 5 draws):** physics-on **95.6%** (516/540, [93.5%, 97.6%] target-level CI) / physics-off **96.5%** (521/540, [94.0%, 98.9%]). See [`final_acceptance_v1f/errorbar_k5/summary.md`](final_acceptance_v1f/errorbar_k5/summary.md).

For interpretation, tradeoffs, and caveats, see **[`PROJECT.md` Section 8](../PROJECT.md#8-current-status--whats-left)**.

## Historical results — legacy zero-padded proxy (2026-10-20/21)

| # | result | set | number | directory |
|---|---|---|---|---|
| 1 | **On-manifold acceptance** | 50 held-out targets | **92.0%** valid (46/50), 0 FEA failures; E 3.6% / ρ 1.5% / ν 1.0%; R² 0.995/0.998/0.958 | `acceptance_30k/evaluate_live/` |
| 2 | **Off-manifold control** | 108 synthetic targets | **97.2%** valid (105/108), 0 FEA failures | `synthetic_30k/evaluate/` |
| 3 | **λ₁=0 ablation (on-manifold)** | 50 held-out targets | **94.0%** valid (47/50), 0 FEA failures | `ablation_30k/evaluate/` |
| 4 | **λ₁=0 ablation (off-manifold)** | 108 synthetic targets | **98.1%** valid (106/108), 0 FEA failures | `ablation_30k/evaluate_synthetic/` |

Supporting: the legacy 5-draw result is 92.2%, sample-level 95% CI [90.0%,
94.5%] over 540 samples (`synthetic_30k/evaluate_k5/`). Corrected V1f also has
a 5-draw result on the fixed 108-target set (see above); its target-level
intervals are the more relevant uncertainty summary across targets.

## Look at these files first

The numbers above are backed by rendered images and printable geometry. These are
the ones worth opening:

| file | what you're looking at |
|---|---|
| `acceptance_30k/samples_live/sample_grid.png` | generated metamaterial grids, physics-ON baseline |
| `acceptance_30k/evaluate_live/parity.png`, `relerr.png` | effective-property reconstruction: predicted vs FEA |
| `acceptance_30k/export_final/montage.png` | the top-5 designs, ready to print |
| `acceptance_30k/evidence/reference_vs_generated.png` | **target's reference cell vs the generated grid**, all 50 targets |
| `acceptance_30k/evidence/selected_pair.png` | one candidate end-to-end: requested vs FEA-verified + validity + STL status |
| `acceptance_30k/evidence/selected_candidate_3d.png` | 3D render of the selected candidate |
| `acceptance_30k/evidence/export_montage.png` | reproducible 3D montage of the exported top-5 |
| `acceptance_30k/evidence/evidence_manifest.json` | machine-readable index: every displayed claim → its source artifact |
| `acceptance_30k/export_final/*.stl` (5 files) | **watertight 3D meshes** — open these in a viewer to see the structures |
| `final_acceptance/periodic_physics_on/sample_grid.png` | generated grids, corrected-proxy physics-on |
| `final_acceptance_v1f/v1f_physics_on/sample_grid.png` | generated grids, corrected-dataset physics-on |
| `final_acceptance*/evaluate_*/parity.png`, `relerr.png` | reconstruction parity for each corrected arm |
| `ablation_30k/samples_live/paired_vs_physics_on.png` | physics-off vs physics-on, side by side (legacy) |
| `ablation_30k/thin_wall_off_vs_on.png` | wall-thickness analysis (the legacy ablation mechanism) |
| `synthetic_30k/evaluate/parity.png`, `relerr.png` | off-manifold reconstruction (no cell to copy) |

## What each top-level directory is

| dir | contents | cite? |
|---|---|---|
| `final_acceptance/` | **V1 corrected-proxy pipeline**: both arms, 4 evaluations, satisfiable-subset + family/density reports, summary | ✅ current evidence (results A, B) |
| `final_acceptance_v1f/` | **V1f corrected-dataset pipeline**: matched evaluations plus corrected-target 5-draw follow-up | ✅ current evidence (results C, D) |
| `ema_validation/`, `ema_validation_v1f/` | sampler-weight selection on the 90-target validation set (V1 → ema-0.9999 both arms; V1f → ema-0.9995 on, live off) | ✅ when discussing EMA selection |
| `audit/` | run audits (`verify_*.json`: 30k iters, grad_clip, EMA shadows, non-finite), dataset integrity, validity cache, dataset-derivation report | ✅ provenance |
| `acceptance_30k/` | **legacy** physics-ON baseline: on-manifold acceptance, EMA A/B, STL exports, evidence pack | ✅ results 1 (historical) |
| `ablation_30k/` | **legacy** λ₁=0 ablation: on- and off-manifold, STL export | ✅ results 3, 4 (historical) |
| `synthetic_30k/` | **legacy** physics-ON off-manifold control + 5-draw error bar | ✅ result 2 (historical) |
| `evaluate/` | ⚠️ **STALE 0.0%** report kept only as documented evidence of the pre-fix connectivity bug — **never cite** | ❌ see `evaluate/STALE_DO_NOT_CITE.md` |

## Do not cite

- `acceptance_30k/evaluate/` — 54%; same grids as `evaluate_live/`, but judged
  **before** the periodic-connectivity/wall filter fix. Superseded by result 1.
- `acceptance_30k/evaluate_ema/` — 14%; the legacy single-decay EMA arm, a
  documented decay/schedule artefact (see `PROJECT.md` Section 8). Only citable when
  discussing the EMA A/B. The multi-decay selection in `ema_validation*/` is
  the current implementation.
- `outputs/evaluate/` — 0.0%; pre-fix. Kept deliberately as bug evidence.

## How to read the results responsibly

- The **50 held-out targets are exact dataset cells** (nearest-cell distance 0.0),
  so an on-manifold result alone could be consistent with copying. The 108-target
  off-manifold control uses targets built *between* dataset cells and is what
  rules out memorization — it passes in every corrected arm (95.4–98.1%).
- **Every corrected run is single-seed** (seed 0). The physics-off advantage is
  consistent across 2 pipelines × 2 target sets, but it is not seed-replicated.
  The V1f corrected-target multi-draw follow-up uses five draws per target, but
  does not measure between-seed variability.
- **Off-manifold E R² still misses 0.85 in every corrected arm** (0.719–0.792
  physics-on, 0.825–0.849 physics-off). Disclosed, not hidden: the E *error*
  gate passes everywhere (≤ 16.2%) and the gap is target-spread. See
  `PROJECT.md` Section 8.
- **V1f requires `--train-config configs/train_baseline_v1f.yaml` at sampling
  time** — different conditioning statistics from V1; the default config
  silently samples with the wrong ones.

Detail and citations: `final_acceptance/README.md`,
`final_acceptance_v1f/README.md`, `acceptance_30k/README.md`,
`ablation_30k/README.md`, `synthetic_30k/README.md`, plus `PROJECT.md`,
`docs/PROJECT_REFERENCE.md` §8.7, and `data/*/data_card.md`.

## Golden v1.2 provisional numerical qualification — 2026-12-22

The DL-6 bounded experiment used `configs/golden_pre_release_pilot.yaml` at 64³, 1 worker and 1 thread. Artifacts are in `outputs/golden_pre_release.ZEFM1X/`. Results are experimental qualification evidence, with the historical Phase 0 capacity still unconverged.

| Suite | Result | Wall time | Evidence |
|---|---|---:|---|
| Solid cube | Pass; maximum entry relative error 1.86e-11 | 10.18 s | [cube.json](golden_pre_release.ZEFM1X/reports/cube.json) |
| Periodic cubic symmetry | All five families pass; largest tested residual 1.70e-12 | 108.81 s | [symmetry.json](golden_pre_release.ZEFM1X/reports/symmetry.json) |
| Low-density scaling | All 15 solves converge; cubic, BCC and octet analytic criteria fail | 149.44 s | [scaling.json](golden_pre_release.ZEFM1X/reports/scaling.json) |
| Bounded pilot | 213/500 separated cells; 15/15 solves converge; 14/15 pass labels | 605.77 s | [pilot.json](golden_pre_release.ZEFM1X/pilot/pilot.json) |

The cubic axial ratio E100/(rho/3) ranges from 1.233 to 1.359, the BCC Hill-modulus fitted exponent is 1.450 versus 2 ± 0.2, and the octet E_Hill/(rho/9) ratio ranges from 1.962 to 2.315. Scaling qualification fails. The pilot family's label failure is a Schwarz-P blend with L5 cubic residual failure, including 8.25% shear residual. The observed Poisson-ratio span is 0.1094 across 14 eligible solves; all bootstrap strata are singletons, so its collapsed interval carries no population-range information. Numerical convergence and cubic symmetry alone are insufficient to establish solver accuracy or production readiness.

Independent FFT comparison ([cross-check.json](golden_pre_release.ZEFM1X/reports/cross-check.json), 988.80 s) completed all 60 FFT load cases across the 1e-6 and 1e-8 void contrasts. One of five cells met both the 5% Frobenius and per-invariant limits. The maximum of the two errors, by family, was BCC 7.96%, cubic 3.61%, diamond nodal 17.20%, gyroid 6.61%, Schwarz-P 9.39%. The largest measured void-contrast sensitivity across invariants was 0.0155%, so this contrast change does not account for the observed solver disagreements. Independent comparison qualification fails.

The 128³ mesh-refinement diagnostic was stopped at the owner's direction after 286.70 s, during a fine-grid CG solve. It produced no completed report or calibrated `hs_slack`. Production resolution remains 64³. The refinement qualification is deferred to the server. No experimental or frozen configuration was emitted because scaling and independent comparison failed.

### Parallel local readiness smoke — 2026-12-22

Separate bounded configuration [golden_local_smoke.yaml](../configs/golden_local_smoke.yaml) uses 64³, four independent workers, one numerical thread per worker and one pilot solve per family. Artifacts are in `outputs/golden_local_smoke.I09RTb/`.

| Check | Result | Wall time | Evidence |
|---|---|---:|---|
| Solid cube and five symmetry fixtures | 6/6 pass, four distinct worker PIDs, 321% average CPU utilization | 79.88 s | [fixtures.json](golden_local_smoke.I09RTb/fixtures.json) |
| 50-attempt pilot | 37/50 separated; 5/5 FEA convergence and label acceptance | 50.21 s | [pilot.json](golden_local_smoke.I09RTb/pilot/pilot.json) |
| Code regression | 47 focused tests pass; Ruff passes | 1.97 s (pytest) | local test invocation |

Serial cube and symmetry suites took 118.99 s, compared with 79.88 s in the parallel fixture run (1.49× wall-time speedup). Each numerical worker remains single rank and single thread. The smoke pilot is deliberately tiny and does not qualify yields, solver agreement, capacity, or release eligibility. The new smoke source/configuration identity is recorded independently of the earlier serial campaign.

## 2026-12-22 local dataset readiness

[Integrated smoke report](golden_readiness.2026-12-22/local.json): 20 attempts, 9 accepted, 133.75 s first run; HDF5 readback and independent uninterrupted replay pass. A copied journal extended to 25 attempts and 10 accepted, exported to [verified_staging](golden_readiness.2026-12-22/verified_staging/). The 8/1/1 HDF5 splits, Parquet manifests, config hash, voxel identities and stiffness were reconciled. The evaluation adapter also loaded the diagnostic dataset. A test copy with a modified stiffness entry correctly failed reconciliation. These are real converged 64³ local diagnostic cells, with provisional filters.

[Independent reference results](golden_readiness.2026-12-22/reference.json): same-discretization relative Frobenius differences for diamond-nodal and BCC are 6.01e-9 and 5.43e-13. The former was the largest original FFT discrepancy. See [scientific review](../docs/PHASE0_2_DIAGNOSTICS.md) for the analytic directional/Hill distinction and remaining validation requirements.

### Corrected scaling and independent FFT diagnostic

[Re-scored scaling report](golden_readiness.2026-12-22/scaling_corrected_metrics.json) uses E100 for the BCC power law and octet ratio in accordance with DL-7. All three corrected criteria still fail. On the worst diamond-nodal cell the fully integrated FFT reference gave relative Frobenius and maximum invariant errors of 7.24e-5 and 1.30e-4 at [1e-6 void](golden_readiness.2026-12-22/reference_fft_1e-6.json), and 7.25e-7 and 1.30e-6 at [1e-8 void](golden_readiness.2026-12-22/reference_fft_1e-8.json). The 1e-6 weak-mode criterion remains failed; a full representative comparison is pending. Final focused regression: 51 passed, Ruff passed.

## 2026-12-22 production readiness follow-up

[Ten-cell same-physics comparison](_scratch/golden_production_readiness.iMgjy5/reference_10.json) covered two prior pilot cells per family (five families), using four independent reference workers. All ten solid-only comparisons satisfy the approved `1e-4` accuracy criterion on Frobenius and maximum invariant errors. Worst errors were 6.01e-9 and 2.53e-9, respectively. Wall time 205.92 s. These are diagnostic comparisons against existing provisional pilot labels; the mandatory representative qualified-pilot and two positive-void contrasts remain to be completed.

[64³ lower-density scaling study](_scratch/golden_production_readiness.iMgjy5/scaling_slender.json), 27.40 s, requested densities 0.025–0.10: simple cubic passes the 25% provisional ratio criterion (ratios 1.098–1.233); BCC directional exponent is 2.320 (outside 2 ± 0.2); all octet samples fail V6 and are skipped before FEA. All cubic and BCC geometries are V2/V6 compliant. These densities are diagnostic and do not alter the dataset density bounds.

[Exact heterogeneous laminate fixture](_scratch/golden_production_readiness.iMgjy5/laminate.json), two parallel 64³ x/y solves: all 12 load cases converged, all 36 entries in each tensor agree with the analytical solution, with maximum relative errors 3.85e-11 and 3.81e-11. The directly calculated rotation Frobenius difference is 1.22e-13. Wall time 22.84 s. The benchmark-only heterogeneous material function is separate from production geometry and does not alter the locked void convention.

[Approved comparison protocol smoke](_scratch/golden_production_readiness.iMgjy5/cross_check_protocol.json), 286.17 s: the complete primary, independent solid-only and two positive-void reference solves on the previously most-discrepant diamond cell converged. The same-physics comparison passed with Frobenius error 6.01e-9 and maximum invariant error 4.48e-10. The positive void max invariant differences were 1.30e-4 and 1.30e-6, respectively; the larger-contrast warning remains recorded. This validates the actual new entry point locally; the ≥10-cell qualified-pilot run including both contrasts remains required.

[Revised scheduler smoke](_scratch/golden_production_readiness.iMgjy5/schedule.json), 25 attempts and 10 accepted, 151.94 s first journal; 302.42 s with independent replay. The quota target terminated the attempt stream early, readback and exact resume-equivalence passed. [Staging export](_scratch/golden_production_readiness.iMgjy5/staging/) includes 8/1/1 splits and captured environment packages. Full geometry, label, normalization and reconciliation audit on the prior diagnostic ten-cell export passed again in ledger order. No qualified data release exists.

[Final exact laminate run](_scratch/golden_production_readiness.iMgjy5/laminate_final.json): both axes pass with max entry errors 3.85e-11 and 3.81e-11, and the recorded Kelvin rotation error is 1.90e-13. Wall time 21.82 s. The full approved numerical gate now records rotation directly. Final focused suite: 56 passed; Ruff and diff checks passed.

[Expanded staging audit](_scratch/golden_production_readiness.iMgjy5/staging_final_audit.json): final diagnostic export [staging_final](_scratch/golden_production_readiness.iMgjy5/staging_final/) includes extended quota/bin coverage; full geometry, labels, normalization and file reconciliation passed for ten cells. The held-out lookup reproduced the stored report exactly (one local test cell). This exercises G11/G12 plumbing, with qualified 20-cell evaluation and complete capacity/coverage evidence pending.

## 2026-12-22 final local Phase 0–2 audit campaign

The owner authorized the remaining workstation checks and excluded the qualified server campaigns. `outputs/golden_local_audit.q66rIf/` contains the fresh source-bound 64³ campaign using four independent CPU workers and one numerical thread per worker. Numerical reports share implementation SHA-256 `eadf7296c7ae6105b043b071c126876d550fb275139572dff5196d257ffff39e` and the run includes an actual environment lock.

| Check | Measured result | Evidence |
|---|---|---|
| Parallel cube and symmetry | All 6 fixtures pass | [fixtures.json](golden_local_audit.q66rIf/fixtures.json) |
| Exact heterogeneous laminates | x/y maximum entry errors 3.85e-11 and 3.81e-11; Kelvin rotation error 1.90e-13 | [laminate.json](golden_local_audit.q66rIf/laminate.json) |
| Bounded pilot | 50 recipes; 37 separated; all 5 selected solves converge and pass labels | [pilot.json](golden_local_audit.q66rIf/pilot/pilot.json) |
| Integrated dry run | 25 attempts, 10 accepted, 155.57 s primary journal; successful full deterministic replay and HDF5 readback | [local.json](golden_local_audit.q66rIf/local.json) |
| Diagnostic export | 8/1/1 split; geometry, label, normalization, file reconciliation and loadability checks pass | [staging-audit.json](golden_local_audit.q66rIf/staging-audit.json) |
| Evaluation adapter | Eight training cells and one held-out test cell materialized | [manifest.json](golden_local_audit.q66rIf/eval_inputs/manifest.json) |

All raw voxel blobs also matched byte-for-byte in the two 25-attempt journals. The 10,000-replicate runtime calculation returned zero cells at the joint 97.5% feasibility criterion for this tiny diagnostic sample. The source Phase 0 capacity remains provisional and the qualified capacity and throughput decision requires the server dry run. The diagnostic export is development evidence, with `qualification_status: diagnostic` and `local_smoke: true`.

Final CPU regression suite **236 passed (186.55 s)**, including all real legacy FEniCSx fixtures. The independent environment smoke test had 5.59e-15 relative error. Ruff and Git whitespace checks passed. See the [local audit](../docs/PHASE0_2_DIAGNOSTICS.md#local-audit-completion-and-runtime-workflow-2026-12-22) for the cleanup and three new regression cases.

The revised Conda manifest resolved successfully in a [clean-prefix dry run](golden_local_audit.q66rIf/environment-resolve.json) (403 packages). The installed workstation environment passed `pip check` and satisfies every remaining declared Conda requirement.
