# Phase 0–2 diagnostics and readiness

Single consolidated record of the v1.2 64³ local diagnostics, scientific/code audits, and Phase 2
numerical readiness checks (2026-12-06 through 2026-12-22). Supersedes the separate dated Phase 0
diagnostic, exit checklist, code audit, and Phase 2 readiness notes.

**Authority:** [`DATASET_SCOPE.md`](../DATASET_SCOPE.md) governs all scientific and release values,
including DL-6 (local diagnostic closure / provisional pilot), DL-7 (scaling observable), DL-8
(same-physics independent solver), and DL-9 (exact laminate gates; scaling disclosed). Current
status and deferred commands are in [`PROGRESS.md`](../PROGRESS.md); measured artifacts are indexed
in [`outputs/README.md`](../outputs/README.md); the qualified campaign sequence is
[`SERVER_QUALIFICATION.md`](SERVER_QUALIFICATION.md).

**Current bottom line:** local implementation, regression, and bounded 64³ numerical/integrated
checks are complete (236 CPU tests, exact laminate and symmetry fixtures, reproducible ten-cell
diagnostic export). The qualified Phase 0–2 exit remains open pending server-scale capacity,
pilot, independent comparison, refinement, dry run, and configuration freeze.

## Phase 0 — geometry diagnostic, similarity, and capacity

### Initial diagnostic and similarity-metric correction (2026-12-06)

A first geometry-only 300-candidate diagnostic (5 recipes per family × 10 density bins) tested
recipe rasterization, V1–V6, V4 thresholds, duplicate handling, and family ordering. Its duplicate
retention and selected `eps_open` were **invalidated** by a defect in the similarity metric:
origin-anchored representatives under the 48 cube symmetries were compared over translations,
which does not minimize over **relative** 48-way orientation and translation. At `tau = 0.04`, the
old report retained 94 cells under its purported full `delta_nd` check but 93 under 48-group
Hamming alone (the full metric cannot retain more cells). `delta_nd` and `SeparationIndex` now
evaluate all 48 relative cube symmetries and cyclic translations. A corrected 60-candidate sample
retained 31 cells at each of `tau = 0.01, 0.02, 0.04` under 24-rotation, 48-group, and full
metrics; this small sample only confirms monotone behavior, not capacity.

Online separation pruning now uses provable lower bounds before exact 48-orientation FFT
comparison: zero-shift Hamming upper bound, full-spectrum energy bound
`(na+nb)V − 2·Σ|Fa||Fb| > tau·V²` with correct half-spectrum weights, an exact translation- and
cube-invariant 2×2×2 patch histogram bound (`L1 > 16·tau·R³`), and a cube-invariant ~12%
low-frequency Parseval landmark subset. Candidate orbit spectra and exact pair distances are
reused across thresholds. A 100→200-per-family diagnostic took 408.7 s including a 733-candidate
ascending-order replay; it retained 309 cells (`bcc_strut=31`, `cubic_strut=27`,
`diamond_nodal=55`, `gyroid=103`, `schwarz_p=93`) at diagnostic `eps_open=0.04`, `tau=0.02`.
Throughput fell from 5.8 to 3.9 candidates/s over the first 500; exact pair evaluation was needed
for 148/200/326 of 5,329/7,620/9,223 candidate-anchor pairs at `tau=0.01/0.02/0.04`. A
progress-rate numerator/timer mismatch was fixed. Periodic winding now uses weighted disjoint sets
over finite components plus boundary-crossing edges, with full-lattice membership checked by the
gcd of all 3×3 minors of cycle generators (replacing 3×3×3 tiling); focused fixtures cover solid
and diagonal-cycle winding. `tests/test_golden_geometry.py` checks 48-group × all-shifts distance,
twin rejection (16³ rotated/translated twin returns `delta_nd = 0`), the pinched-cell counter, and
bounded separation decisions against brute force.

### Octet V6 bottleneck and DL-4 exclusion

In a 50-recipe octet audit, all cells had one 6-connected solid component and the required cycle
lattice, but 49/50 failed V6 (`pinch_count > 0`): 25/25 plain `octet` and 24/25
`hybrid_octet_axial` recipes. A 10-slot × 10-attempt retry audit yielded only 2/100 V1–V3+V6
passes (both `hybrid_octet_axial`, `(m_diag, f_diag) ≈ (0.734, 1.073)` and `(0.709, 1.394)`).
Enums and hand-built face/body-diagonal fixtures agree with the vectorized pinch counter. This
is a recipe/V6 compatibility result, not a reason to relax V6: DL-4 excludes `octet_truss` from
the active release set and keeps it only for diagnostics and solver benchmarks.

### V4 fixtures and exit criteria

The two mandatory 64³ thin-feature fixtures (`three_voxel_wall`, `three_voxel_neck`) pass V1–V3
and V6 before opening and fail at `eps_open = 0.04`; at that threshold the wall loses 31.91% of
solid and the neck 0.67%, and both lose full periodic connectivity. A direct 2026-12-08
regression asserts both fail (fixture false-negative rate 0/2 — literal §6.1 minimum, not a
statistical estimate). Both fixtures fail the opened-solid winding clause and the flat wall lacks
three-axis winding; stronger pre-opening V2-passing examples and a thick passing control would be
needed to test the screen on otherwise eligible geometry.

Qualified Phase 0 exit requires: candidate stream matching the scope (ascending-slot retry passes,
fresh slot cohorts at boundaries, same-pass geometry blockers, 16,000-attempt ledger audit); V1–V6
and V5 uniqueness with decision-exact checkpoint/resume; V4 fixture and ≥90% strut-family pass
constraints; throughput/memory review of exact separation; converged capacity and selected
production `eps_open` per `DATASET_SCOPE.md` §§5.4, 6.1–6.2, 9.0, 14; and conditional
`sym_random_field` screening **only** if converged five-family capacity is <2,000. Smaller runs
report observed counts and growth only; an unsaturated result is a lower bound.

### Pre-run review rules (capacity campaign)

- **Sampling:** requested bin cycles over 10 bins by family-local slot index; requested density is
  drawn from the attempt-0 seed and held fixed on retries; mode cycle uses family-local slot index
  for `j` and retry index for `a`. Each budget increment allocates fresh slots at 10 attempts per
  slot, rounded up, keeping slots through scheduled passes. One family permutation per pass from
  `PCG64(master_seed + 6)`. The ledger records exact §3.3 seeds and recipe parameters.
- **Separation:** checks retained anchors from all passes plus earlier geometry passers in the
  current pass; ascending replay changes only family order within each slot position.
- **Stopping:** stop check and final selection use the same deterministic sweep on the final
  completed doubling, with both growth sides using that doubling's selected threshold.
- **Runtime/memory:** historical linear extrapolations were ~2.8 h at 5k and ~22.7 h at 40k per
  family (arithmetic baselines; anchor accumulation can increase cost). Each packed 64³ grid is
  32 KiB and each exact anchor retaining spectral landmarks adds ~121 KiB. Report elapsed time,
  peak RSS, anchor counts, and FFT fallback rates per completed stage.

### Completed local diagnostic and DL-6 closure (2026-12-20)

The historical two-hour wall-clock cap covered the entire five-family diagnostic including
checkpointing and reporting. The final local report (`outputs/phase0_local.CSbrgs/phase0_report.json`)
contains 16,000 candidate attempts: **1,560 retained under seeded order, 1,559 under ascending
order**. The 11,499-record ascending-order replay finished in 26 min 17 s (1,577.39 s) after the
reporting optimization. The diagnostic `eps_open` is **0.04 (provisional)**; both mandatory thin
features fail as expected. All five families remain unsaturated (>5% growth at the final
doubling), so the Phase 0 convergence and release-floor flags are false.

| DL-6 review item | Result |
|---|---|
| Attempt ledger and seeds | Pass: 16,000 unique family/slot/attempt tuples; 320 recipes per family/bin; no seed or held-density discrepancies |
| Geometry and density coverage | All 10 bins per family reviewed; separation count below five in BCC bin 1 and Diamond bin 0 |
| Opening screen | 0.04 provisional; 99.5% of cubic and 98.0% of BCC pre-V4/V6 passers pass V4; both mandatory fixtures fail |
| Duplicate sensitivity | At tau 0.01/0.02/0.04, full metric retains 2,868/1,560/602; two Hamming-only audits retain 2,868/1,560/603 |
| Family order | 1,559 ascending vs 1,560 seeded |
| V3 density truncation | Highest-bin V3 pass counts: cubic 320/320, BCC 320/320, gyroid 272/320, Schwarz P 191/320, Diamond 296/320 |
| Runtime and memory | All candidate rounds saved; peak 1.61 GiB; report recovery 26 min 17 s |
| Convergence | Unmet; all five families grow above 5% at the final doubling |
| Conditional random field | Deferred: converged five-family shortfall not established |

**Closure:** owner approved the smaller provisional pre-release pilot on 2026-12-20 (DL-6).
Phase 1/2 experimental work may use 64³, the five active families, and the diagnostic 0.04 opening
value, explicitly marked provisional. Qualified release capacity, supported bins, target size, and
production `eps_open` remain unresolved; further full-scale capacity runs are deferred, and no FEA
campaign was launched by this closure.

Earlier small diagnostic checkpoints (2→4 smoke 7.0 s, zero capacity; 10→20 split 100 attempts
reconciled; 20→40 per family 200 attempts in 91.8 s, 873 MiB RSS, 87 anchors, 20 exact FFT pairs;
focused geometry suite 21 tests, combined v1.2 36 tests) served code-path checks only and were
superseded by the 16,000-attempt report.

## Phase 1 — solver and numerical code audit

### Scientific code corrections (2026-12-21)

Implementation defects were repaired before any new solver campaign; no capacity estimate for the
repaired geometry stream, real hex8 qualification, completed integrated dry run, or released
dataset existed at that point.

| Severity | Phase | Finding | Implemented correction |
|---|---|---|---|
| Critical | 0 | Threshold search could skip the closest attainable density when a plateau straddled the requested count; reusing the final included value could pull in another tolerance-adjacent voxel group | Search monotone achievable counts with the actual `1e-12` tie rule; keep the selected threshold |
| High | 0 | Attempt-zero density and first radius multiplier shared a draw; mode cycling locked modes to density bins; hybrid axial radii enlarged diagonal-only nodes | Consume shared density draw before shape parameters; cycle modes within bins; separate class-specific node distances; stable slot IDs/seeds |
| Critical | 0 | Thin-feature fixtures failed periodic connectivity before opening, so apparent V4 success did not test the feature screen; small diagnostic referenced excluded octet counters and merged reflections in a rotation-only audit | Require V1–V3 and V6 before opening; test spanning sub-three-voxel walls and necks; correct family sets, rotation-only comparisons, same-pass blockers, family-order replay |
| High | 0–2 | Capacity bins counted the last round even when family capacity was defined at earlier saturation; pilot/dry-run duplicate filtering omitted geometry-passing near-duplicate blockers from the same pass | Per-bin saturation snapshots reconciled against family totals; retain required blockers until pass end; evidence-gated conditional random-field screening with candidate symmetry check |
| High | 1 | Cubic residual checks missed cross-coupling between normal deviatoric and shear modes; global Frobenius error hid weak-mode corruption | Full Kelvin residual actions and induced subspace norms; reject indefinite tensors in benchmarks; report void-contrast sensitivity |
| High | 1–2 | Scaling could pass with unverified cubic/octet analytic ratios; BCC affine actions assumed; one shift per operation did not guarantee a group average | Evaluate all scaling anchors, test BCC symmetry, enumerate all exact affine actions in allowed shift lattice, verify benchmark grid hashes against pilot; draft 25% tolerance for approximate ratios pending review |
| High | 2 | Three-cell pilot from first density/mode partitions; cubic-only checks could include unphysical tensors; empirical span bootstrap could spuriously demote ν on a tiny sample | Spread bounded selection across density strata; apply L1–L6 and physical bounds; stratify span bootstrap; retain ν provisionally |
| High | 2 | Reports did not bind actual pilot code/configuration or benchmark membership; pooled throughput could hide nonproductive families | SHA-256-bind source/configuration; verify Phase 0 report and benchmark grid identities; require 200-attempt readback/resume-equivalent dry run and 10,000-replicate capacity-constrained projection; check 120-hour and 10-attempt-per-target limits |
| Performance | 0–2 | Exact FFT comparisons recalculated 48 mostly repeated orientations; invalid grids entered pair scans; pilot checkpoint writes re-serialized every preceding attempt | Reuse Phase 0 safe separation bounds; reduce to distinct orientations; cache geometry descriptors and TPMS fields; row-level transactional SQLite checkpoint; compact node IDs, half-spectrum FFTs, diagonal preconditioner scaling, direct isotropic stress evaluation, cached density |

Verification at that stage: original Phase 0 report SHA-256 pinned (`dcc9c652…`), historical
report-only reproduction byte-for-byte; 46 focused tests passed, repository-wide Ruff and
`git diff --check` passed. A synthetic 64³ axial-cross pair, three repetitions on local CPU,
measured 203.9 ms → 9.9 ms (20.7×) exact `delta_nd` median with equal distance
`0.03033447265625` — a symmetry-rich microbenchmark, not a campaign speedup (asymmetric
geometries may have 48 distinct orientations). The suite did not execute a real hex8 campaign.

Remaining scientific qualification at that point: new contract-sized geometry probe only for the
qualified-release path (`--screen-from` conditional six-family screening implemented but not run
at scale); fresh source-bound numerical fixtures and actual FEniCSx cube, translated symmetry,
BCC/octet scaling, independent solver and refinement qualification; bounded pilot cannot establish
family yield, ν population range, or a reliable 95% interval for an unobserved extreme; time
projection assumes stationary yield/cost/throughput and cannot replace the integrated dry run;
the 25% approximate scaling-ratio tolerance remained a draft assumption.

### Repository audit follow-up (2026-12-22)

Inventory of 251 initially tracked or non-ignored untracked files retained all maintained entry
points, legacy comparison code, independent numerical implementations, fixtures, configs, and
historical artifacts; two identical historical export reports were kept for provenance and four
empty `.gitkeep` placeholders in populated packages were removed. Two links to an absent
worksheet in `RESEARCH.md` were corrected.

Evidence-validation corrections: integrated dry-run replay now compares the complete deterministic
attempt payload (raw/canonical geometry identities, recipes, label decisions, solver results)
excluding measured timing; finalization reconstructs the original dry-run configuration and checks
the entire config, explicitly enforcing the 10,000-cell ceiling; regression tests verify timing
variation does not invalidate replay while changed geometry identity or label decision does. These
changes bind source identity to qualification reports: historical measurements remain valid for
their original code, while a new qualified campaign must use the current implementation.

Verification: 118 Phase 0–2/supporting tests (47.60 s), 85 separate CPU-only legacy tests
(10.45 s), Ruff, and non-ignored JSON/YAML/Python parsing passed.

### Local audit completion and runtime workflow (2026-12-22)

| Location | Inventory before the fresh local campaign | Size |
|---|---:|---:|
| `data/` | 2,415 | 85.2 MiB |
| `outputs/` | 10,904 | 603.9 MiB |
| `runs/` | 22 | 1,764.0 MiB |
| `figures/` | 34 | 4.8 MiB |

Hashing matching-size files found 763 duplicate-content groups with 1,817 additional copies
(74,996,359 bytes), chiefly repeated legacy voxel grids; scientific artifacts and paths were
retained for provenance. Integrity checks read all 12,918 NumPy headers, 20 HDF5 containers, 16
Parquet metadata records, 126 JSON reports, and 8 SQLite `quick_check` results. Unused direct
Gmsh and tqdm requirements were removed from `environment.yml`; remaining Conda requirements
satisfied the installed environment (`pip check` passed), and a clean-prefix Micromamba dry run
resolved 403 packages without installing anything. Twelve disposable cache directories were
removed.

Additional code corrections: production/dry-run geometry blockers now preserve original attempt
order within the current retry pass (including rejected near-duplicates and solver/label failures)
so resumed runs do not change blocker IDs; runtime projection evaluates seeded quota prefixes
against joint wall-time and attempt-count probability (fixing false zero-feasible reports) and
shares the seeded quota sequence with production allocation; the obsolete pooled-rate
`target_from_capacity` shortcut was removed. Regression cases cover blocker order at batch
boundaries, jointly feasible smaller targets, and synthetic config-freeze/evidence verification.

Verification: 233 CPU tests (210.07 s), expanded Phase 0–2 suite 59 tests (4.29 s), synthetic
freeze workflow 2.04 s, and final full suite **236 tests in 186.55 s** with real FEniCSx
regression fixtures. Ruff, Git whitespace, duplicate-key YAML, and relative Markdown links passed.

The fresh local campaign repeated the 64³ cube and five symmetry fixtures, exact laminate tensors,
and 50-recipe pilot with four single-thread CPU workers; every fixture passed. The primary
integrated journal reached 10 accepted cells in 25 attempts, and an uninterrupted replay verified
every deterministic payload and stored raw voxel blob. Export and audit passed all ten cells
(8/1/1 split, training normalization); the evaluation adapter loaded the train/test inputs. All
numerical reports bind the same implementation fingerprint and environment lock. The bounded
10,000-replicate runtime projection returned zero at the 97.5% joint time/attempt threshold due
to sparse family-level evidence; it remains a diagnostic report, not a qualified sizing decision.

## Phase 2 — pilot, independent solver, and scientific readiness

### Local end-to-end execution

The 64³ workflow operated through geometry generation, real FEA, label acceptance, SQLite
checkpoint/resume, HDF5/Parquet staging, and held-out evaluation-manifest loading
(`outputs/golden_readiness.2026-12-22/`). A 20-attempt run with four workers retained 9 cells and
an uninterrupted replay reproduced every attempt identity, outcome, and stiffness; extending a
copy to 25 attempts retained 10 cells with an 8/1/1 diagnostic export. Readback validated
configuration, raw/canonical voxel hashes, and stiffness against the manifest and rejected a
controlled corrupted-tensor copy. The local diagnostic uses the provisional 0.04 opening threshold
and an uncalibrated 0.01 L7 warning slack; finalization refuses the local-smoke marker. No
qualified `config_frozen.yaml` or released `data/golden/` exists.

### Analytic truss scaling and DL-7 / DL-9

For slender equal-volume axial pin-jointed rods, normalized strain energy is the average of
`(n · epsilon · n)²/2` over rod directions, so `C/(rho E_s) = mean(n⊗n⊗n⊗n)` — a low-density
idealization excluding finite joints, voxel resolution, bending, and non-affine relaxation.

- Simple cubic axial directions give `C11 = 1/3`, vanishing `C12/C44`; directional axial modulus
  approaches `rho E_s/3`, with finite-density voxel results larger and increasing with density.
- Octet ⟨110⟩ directions give `C11 = 1/6`, `C12 = C44 = 1/12`, so directional
  `E100/(rho E_s) = 1/9`; Hill averaging gives `K/(rho E_s) = 1/9`, `GV = 1/15`, `GR = 5/84`,
  `GH = 53/840`, and `E_Hill/(rho E_s) = 53/333`. Applying 1/9 to `E_Hill` is a
  directional/averaged mismatch. Measured finite-density octet: `E100/(rho E_s) = 0.158–0.194`,
  `E_Hill/(rho E_s) = 0.218–0.257`.
- BCC ⟨111⟩ directions give `C11 = C12 = C44 = 1/9` (zero tetragonal stiffness in the ideal
  axial model) and limiting Hill modulus `rho E_s/11` because the Voigt contribution retains
  stretching stiffness. A bending-sensitive directional or tetragonal mode is needed to test
  quadratic scaling. Measured 64³ slopes: 1.450 for `E_Hill`, 2.477 for `E100`.

The analytic tensor construction lives in `src.fea.golden_benchmarks.axial_truss_reference` and
reports directional and Hill quantities separately. DL-7 corrected the scaling observable to
`E100` for both BCC exponent and octet coefficient. Holding existing tolerances fixed, recomputed
scores from converged directional labels still fail: cubic `E100` ratios 1.233–1.359, BCC `E100`
exponent 2.477, octet `E100` ratios against `rho E_s/9` 1.419–1.748. A 64³ slender-geometry
feasibility check at requested densities 0.025/0.04/0.06/0.08/0.10 passed V2/V6 for simple cubic
and BCC on all five fixtures, while all five octet fixtures failed V6 (192–1,584 pinch motifs).
DL-9 therefore makes exact heterogeneous laminate verification mandatory, skips invalid fixtures
before FEA, and retains finite-density truss scaling as a disclosed diagnostic.
References: [Deshpande, Fleck and Ashby, *J. Mech. Phys. Solids* (2001)](https://citeseerx.ist.psu.edu/document?doi=5546579e06284674cac15a22212d79500d1462ce&repid=rep1&type=pdf);
[voxel-based FE with hourglass control in FFT homogenization](https://onlinelibrary.wiley.com/doi/full/10.1002/nme.7114).

### Independent solver discrepancy and DL-8

The original forward-difference FFT method failed agreement for four of five cells despite
convergence and negligible void-contrast sensitivity. Independent explicit solid-only trilinear
element assembly at 64³ agrees with the FEniCSx tensor on the tested diamond-nodal and BCC cells
to relative Frobenius errors 6.01e-9 and 5.43e-13, confirming the discrete hex8 calculation. A
fully integrated FFT-preconditioned reference with positive void contrast was implemented to test
the same discretization while retaining contrast sensitivity. On the most discrepant diamond-nodal
cell (all six load cases converged):

| Reference model | Relative Kelvin Frobenius error | Maximum invariant error |
|---|---:|---:|
| Original forward-difference, 1e-6 void | 0.17205 | 0.16360 |
| Fully integrated, 1e-6 void | 7.24e-5 | 1.30e-4 |
| Fully integrated, 1e-8 void | 7.25e-7 | 1.30e-6 |
| Independent solid-only hex8 | 6.01e-9 | 4.48e-10 |

The near-linear contrast sensitivity in the fully integrated calculation is consistent with
fictitious void stiffness; the old forward-difference discrepancy is dominated by discretization
on this cell. DL-8 approved independently assembled solid-only hex8 at zero void stiffness as the
primary independent gate (1e-4 on both Kelvin Frobenius and every required invariant), with both
fully integrated positive-void FFT solves (`1e-6`, `1e-8`) mandatory and reported as
material-contrast diagnostics. Configured in `configs/golden_phase1.yaml` and connected to pilot
and G5 release-audit entries; historical reports retain their original method.

### Readiness follow-up and final local verification

Ten provisional reference cells (two per active family) passed the independent solid-only
comparison with maximum Frobenius 6.01e-9 and maximum invariant 2.53e-9. Exact two-phase
laminate x/y benchmarks are implemented and pass at 64³ with maximum full-tensor entry errors
below 3.9e-11. The local lower-density study gives BCC exponent 2.320; the simple-cubic ratio
test passes, and all octet fixtures fail V6 and are skipped. The approved full comparison entry
point passed the same-physics tolerance on the worst prior diamond-nodal example with all four
solver/load sets and reported the positive-void warning. Verification: 51 focused tests, Ruff,
and `git diff --check` passed.

The final 2026-12-22 local campaign reproduced the cube, five symmetry, and both exact laminate
fixtures; the 50-recipe pilot retained 37 separated candidates and all five FEA selections
converged and passed label gates; the corrected scheduler reached ten accepted cells in 25
attempts; an uninterrupted run reproduced the complete deterministic ledger and packed voxel
data; and the ten-cell export passed geometry, label, and split audits. Source fingerprint and
environment lock are captured in the run directory.

### Readiness checklist and remaining qualified exit

**Golden v1.2 status.** Local Phase 0–2 diagnostics are complete. Phase 3 production requires qualified server evidence and a verified configuration freeze. See the [Phase 3 entry checklist](../PROGRESS.md#before-starting-phase-3).

- [x] Local cube, symmetry, geometry/label pilot, production-style journal, replay, and ten-cell export/readback.
- [x] Independent same-discretization check on two real 64³ cells and analytic truss references.
- [x] Correct directional observables and bounded slender-limit study; DL-9 replaces strict asymptotic acceptance with exact laminate verification while retaining disclosed scaling diagnostics.
- [x] Validate the fully integrated protocol at both contrasts on one local cell and the solid-only reference on ten representative provisional cells.
- [ ] Full qualified independent comparison including both contrast solves for every selected cell on the server.
- [ ] Converged corrected-stream Phase 0 capacity, production opening threshold, and family shortlist (including conditional shortfall screening if triggered).
- [ ] Qualified pilot families/bins, mesh sensitivity on server, `hs_slack` calibration, 200-attempt integrated dry run, conservative runtime projection, and frozen evidence-bound configuration.

| Phase | Server work remaining for qualified exit |
|---|---|
| 0 | Corrected-stream converged geometry capacity, opening calibration, and family shortlist, including conditional shortfall screening if triggered. |
| 1 | Source-bound analytical benchmarks and full independent representative numerical comparisons during Phase 2. |
| 2 | Qualified 100-per-bin pilot and 30 solves per family, family/bin and Poisson decisions, DL-8 contrast diagnostics, DL-9 scaling disclosure, 20-cell refinement and slack calibration, real 200-attempt integrated dry run with replay, 10,000-replicate time projection, and verified config freeze. |

The qualified dataset and production-readiness claim remain contingent on those measured gates;
see [`SERVER_QUALIFICATION.md`](SERVER_QUALIFICATION.md) for the execution sequence.
