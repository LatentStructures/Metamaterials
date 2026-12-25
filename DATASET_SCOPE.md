# Dataset Scope and Plan — Periodic Cubic Metamaterial Unit Cells (v1.2)

**Status:** Revision 1.2, 2026-11-24, produced from a second independent technical review of v1.1 (Appendix B; capacity probe at 32³ and symmetry/translation checks at 48³). Changes are recorded in deviation log DL-2 (Section 12) and mapped finding-by-finding in Appendix B. **DL-1 through DL-6 are approved (Section 12); v1.2 is the active contract and supersedes v1.1.** DL-6 closes the local diagnostic and permits an explicitly provisional experimental pilot. DL-4 drops `octet_truss` from the active release set on Phase 0 geometry evidence, leaving five active families; the generator is retained for diagnostics and solver benchmarks. This document is the complete, standalone contract for generating, validating, splitting, and releasing the replacement dataset. It supersedes all earlier dataset specifications and prior dataset choices. This is a fresh dataset: prior datasets, derived datasets, checkpoints, and run results are not training inputs, labels, split assignments, or acceptance evidence; they may be retained only as historical records or debugging controls. All fixed decisions and pilot decision rules are stated here. Before production, record the pilot-resolved values in the frozen configuration defined below.

**Ordering rule introduced in v1.2.** The geometry-only capacity probe (Section 9.0) and the V4 calibration are *blocking, first actions*. The hex8 solver, the cross-check solver, the full gate set and production are not built or run until that probe has produced a converged capacity estimate. This reverses the v1.1 build order, where the solver and gates preceded the probe. DL-6 permits a separate, explicitly provisional pre-release pilot after the completed local diagnostic.

**Words used as rules:** MUST / MUST NOT are requirements. SHOULD is a recommendation. Anything else is explanation.

---

## 0. Decision register

| # | Decision | Adopted answer or pilot rule | Section |
|---|---|---|---|
| 1 | Family set | **Five** frozen active families: cubic strut, BCC strut, gyroid, Schwarz-P, Diamond-type nodal approximation. `octet_truss` is excluded from the active release set by DL-4 (Phase 0 geometry-only evidence) and retained only for diagnostics and solver benchmarks. Within-family variety is expanded (per-strut-class radii, hybrid strut modes, TPMS blends). One additional candidate family, cubic-symmetrised random periodic fields (`sym_random_field`), is screened only if five-family converged capacity is below the 2,000 floor; it enters only if it passes Section 5.5 and adds enough separated capacity to clear the floor, with the decision recorded in `config_frozen.yaml` | 5.1–5.3, 9, 12 |
| 2 | Resolution | **Fixed at 64³** (`R % 4 == 0`) so translated cubic symmetries are exact on the grid. 48³ is not a fallback; any change of resolution requires Section 12 change control | 3.3, 9 |
| 3 | Density | Requested 0.10–0.60; accepted achieved 0.09–0.61. Truncated per-family ranges are reported, not filled by relaxing filters | 5, 6, 9 |
| 4 | Cubic-symmetry limit | Residual ≤ 2% globally **and on each cubic invariant**; pilot reports distribution and flags a solver symmetry defect above a median of 1e-3 | 3.2, 6.4, 9 |
| 5 | Variety within a family | Mode (sheet/network/blend), joint factor, sheet offset **sampled only in `a ∈ [0, 0.5]`**, per-strut-class radius multipliers, hybrid strut modes, TPMS blend weight. `k` remains removed; `k=2` is diagnostic only | 5.1–5.4 |
| 6 | Trapped-void rule | Hard filter V3 (additive-manufacturing-motivated screen; does not change labels). Its effect on `octet_truss` density is part of the DL-4 exclusion evidence | 6.1, 9 |
| 7 | Near-duplicate control | **Translation- and reflection-invariant** separation: min Hamming over the 48-element cube group and all cyclic shifts, computed by FFT cross-correlation. `τ_nd = 0.02`, density window 0.02, across all families; plus a post-FEA property-duplicate check on `C_cub` | 3.3, 6.2, 6.4 |
| 8 | Base material | Dimensionless, E = 1, ν = 0.3; all ν labels are tied to this ν_s | 3.2, 4 |
| 9 | Size | Ceiling 10,000; target from **converged** capacity (`floor(0.9 × capacity_total)`), floor 2,000; the exact target is frozen by the pilot, not chosen in advance; if converged capacity cannot support the floor, there is no release | 2, 5.4, 9 |
| 10 | Split fractions | 80 / 10 / 10 | 7 |
| 11 | Hard test flag | Top 25% farthest from train | 7 |
| 12 | Discretisation error | Reported in the data card: hex-mesh refinement, `k=2` diagnostic, **per-invariant errors**, and the separate voxel-vs-smooth-geometry limitation | 3.2, 9, 16 |
| 13 | Resolution time limit | 120 wall-hours for the configured target, projected end-to-end from pilot throughput and converged capacity | 9 |
| 14 | Data licence | CC-BY-4.0 | 8 |
| 15 | Code licence | MIT | 8 |
| 16 | Independent review | A teammate who did not generate the data, plus the supervisor | 11 |
| 17 | Backups | Two verified copies on separate storage | 16 |
| 18 | Learning-curve check | Run after release as a report; not a gate | 16 |
| 19 | Model conditioning | **`[log10 E_Hill, rho, nu_Hill, log10 A]`** (nu dropped by a pilot rule if uninformative). Raw labels remain authoritative; directional constants stored | 4, 7, 8 |
| 20 | Schedule | No dates in this file; phases only (Section 14) | 14 |
| 21 | Digital connectivity | 26/6 pair is used for the percolation/cycle-lattice metric; **acceptance additionally requires solid 6-connectivity and `pinch_count == 0` (V6)** so no load path relies on a point weld | 3.1, 6.1 |
| 22 | Element type | Trilinear hexahedra (hex8), one per solid voxel | 6.3 |
| 23 | Evaluation protocol | Generated cells are cubic-symmetrised (48-group **plus the family translation set**) before binarisation and labelling; L5 is not relaxed | 7.1 |
| 24 | L7 status | **Warning, not a rejection**, with the smallest slack that covers the measured 95th-percentile per-invariant discretisation error, clamped to [0.01, 0.05] | 6.4, 11 |
| 25 | Poisson target | Pilot measures ν span early with a 95% CI; if the CI lies entirely below 0.05, ν is demoted to a stored label and removed from conditioning. **Demotion is pre-approved (2026-12-06) to fire automatically when the CI rule is met; no further owner approval is needed.** | 4, 9 |
| 26 | Reporting | All metric reports (capacity, coverage, lookup, leakage, hard subset, ν/Zener ranges) carry 95% bootstrap CIs | 7, 9, 11, 16 |
| 27 | Process size | Narrowed right-sizing approved 2026-12-06: DL-9 reinstates both laminate benchmarks as mandatory; only the `k=2` period diagnostic is deferred. All G1–G12 remain mandatory (Section 12.1) | 11, 12 |

---

## 1. Purpose and claim boundary

**Purpose.** Build one immutable fresh dataset of periodic 3D unit cells (ceiling **10,000**, capacity-determined target, minimum release size **2,000**), each stored as a binary voxel grid with its homogenized linear-elastic stiffness. It exists to train and evaluate the project's conditional generative model against target effective Young's modulus, relative density, Poisson's ratio, and Zener ratio, and to provide a nearest-neighbour lookup baseline on the newly generated data. No prior dataset row or label may be carried into this release.

**What the dataset supports.**
- The effective stiffness of the **stored voxel geometry** (not a smooth or as-built geometry), for the stated base material, under periodic boundary conditions, to the numerical accuracy reported in the data card.
- Coverage statements by family and density, with counts and confidence intervals.
- Leakage-safe train / validation / test comparisons *at the level of translation- and reflection-invariant voxel similarity* (no two released cells are within the near-duplicate threshold). Property-level similarity between neighbouring cells on the same parametric curve remains and is quantified (Section 7).
- Interpolation and conditional-generation experiments *within the expanded parametric recipes of the five active families*.

**What it does not support (state these in the data card).**
- Physical truth for a fabricated part. Labels are simulation results for an idealised material and a **voxelised** geometry. The gap between the voxel solid and any smooth geometry is expected to be **larger than the FE mesh error**; it is not measured by the refinement test and is not corrected here.
- Printability for any named process. The geometric checks are screens, not manufacturing limits.
- Nonlinear, buckling, fatigue, dynamic, thermal or acoustic behaviour.
- Design of materials without cubic elastic symmetry. Cubic materials may still be elastically anisotropic; that degree of cubic anisotropy is represented by the Zener ratio.
- **Novel-topology discovery / inverse design.** All cells come from low-dimensional parametric recipes (Section 5). Even with the expanded variety axes the effective dimension is a handful of curves/sheets, not an open topology space. Results show interpolation only. A diffusion model can be expected to memorise this space; the lookup baseline will be strong and model claims MUST be framed against it.
- **Auxetic or near-zero Poisson's ratio design.** No auxetic recipe is included. All ν values are tied to `nu_s = 0.3`. The achieved ν range (Hill and directional), with a CI, MUST be measured; no claim outside it is permitted. If the span is below the pilot threshold in Decision 25, ν is not a usable steering target.
- Directional stiffness targets via the four-number conditioning vector. Hill averages are isotropic summaries of an anisotropic tensor (Section 4).
- Any claim of being larger, newer or better than other published datasets.

---

## 2. Locked dataset scope at a glance

| Item | Adopted requirement / pilot rule |
|---|---|
| Cells | **Ceiling 10,000 accepted; target = floor(0.9 × converged capacity_total); floor 2,000.** Below the converged capacity needed for the floor there is no release, only a documented pre-release |
| Geometry | Periodic binary voxel unit cell at the fixed resolution `R = 64`; `R % 4 == 0` so translated cubic symmetries are exact |
| Symmetry | Cubic only. A cell whose stiffness is not cubic within the global and per-invariant budget in Section 6.4 is rejected |
| Families | **Five** frozen active families: cubic strut, BCC strut, gyroid, Schwarz-P, Diamond-type nodal approximation. `octet_truss` is excluded from release by DL-4 and kept only for diagnostics and solver benchmarks. One candidate (`sym_random_field`) is screened only if five-family converged capacity is below the 2,000 floor, and added only if it passes Section 5.5 and closes the shortfall. A family failing Section 5.5 is dropped, never replaced |
| Density | Requested 0.10–0.60; accepted achieved 0.09–0.61, with per-family truncation reported |
| Labels | Full 6×6 stiffness tensor `C` (authoritative) plus derived `E_Hill`, `rho`, `nu_Hill`, Zener ratio, and directional `E100`, `E111`, `nu100` |
| Solver | A periodic finite-element homogenization solver (hex8 elements, one per solid voxel, six load cases). New or reused code is acceptable; it passes Section 9 verification including an independent cross-check and low-density scaling-law validation |
| Splits | 80/10/10 train/val/test, plus a `hard` flag on test cells |
| Release | One immutable, checksummed, read-only release directory `data/golden/` |
| Licences, review, backups | Data CC-BY-4.0; code MIT; reviewed by a teammate and the supervisor; two verified copies |
| Schedule | Three phases plus a blocking Phase 0 (Section 14); dates are set outside this file |

**Explicitly out of scope (not v1.2, not "later in v1.2"):** a new GPU solver; topology-optimised or learned-generator cells as released families (the single `sym_random_field` pilot candidate is the only exception, and only on a capacity shortfall); mutation/crossover or quality-diversity search; non-cubic cells; more than six families (five are active after DL-4) unless the Phase 0 shortfall rule admits the one named candidate; resolutions other than 64³; 128³ or other "gold" re-labels; out-of-distribution topology holdouts; comparison against other datasets; experimental, nonlinear or thermal labels; data augmentation stored on disk.

---

## 3. Conventions (read once; used everywhere)

### 3.1 Geometry
- **Cell:** unit cube `[0,1)³`, periodic in x, y and z.
- **Grid:** `R×R×R` voxels. Voxel `(i,j,k)`, `0 ≤ i,j,k < R`, has centre `((i+½)/R, (j+½)/R, (k+½)/R)`.
- **Array layout:** NumPy C-order, axis 0 = x, axis 1 = y, axis 2 = z. `occ[i,j,k] = 1` solid, `0` void, dtype `uint8`.
- **Relative density:** `rho = occ.mean()`, recomputed from the stored grid. The requested density is only a generation target; the achieved density is the label.
- **Periodic indexing:** indices wrap modulo `R`.
- **Connectivity (digital-topology pair 26/6).** Solid voxels are connected if they share a face, edge or corner (**26-connectivity**); void voxels are connected only if they share a face (**6-connectivity**). The 26-neighbour graph is used to compute the periodic cycle lattice (V2), which tests load-bearing percolation in the infinite tiling. **Acceptance is stricter (V6):** the solid MUST also be **6-connected** and `pinch_count == 0`. Rationale (Appendix B): the FE model welds edge/corner node contacts, but a continuum point contact carries no stiffness; a label that relies on a pinch would not converge under refinement.

### 3.2 Tensor convention
- Voigt order `[11, 22, 33, 23, 13, 12]` with **engineering shear strain** (`gamma = 2·epsilon`). Store `C_V` in this convention.
- Kelvin representation: `C_K = D C_V D`, `D = diag(1,1,1,sqrt(2),sqrt(2),sqrt(2))`; shear diagonal is `2G` for an isotropic material. Apply Frobenius norms and spectral tests to Kelvin matrices.
- Relative tensor error is `||C_K,test − C_K,ref||_F / ||C_K,ref||_F`. **This norm alone is not sufficient** (Appendix B): for slender cubic-strut cells `c44 ≪ c11`, so a 100% shear error can be ~1% in Frobenius norm. Define the **per-invariant error tuple**:
  `inv_err = ( |K−K_ref|/K_ref, |(c11−c12)−(c11'−c12')|/(c11−c12)_ref, |c44−c44_ref|/c44_ref, |E_Hill−E_Hill_ref|/E_Hill_ref )`,
  with `K`, `c11−c12`, `c44` taken from `C_cub` (Section 6.4). All cross-check, refinement, L5 and G5 comparisons MUST report `inv_err` and use `max(inv_err)` in addition to the Frobenius error.
- Base material: isotropic, `E_s = 1`, `nu_s = 0.3` (dimensionless), `K_s = E_s/(3(1−2nu_s))`, `G_s = E_s/(2(1+nu_s))`. Void elements are omitted, not given a small stiffness in production.
- **All `nu` targets depend on `nu_s = 0.3`** and have no meaning independent of it; the data card MUST state this. Stiffness values are dimensionless ratios to `E_s`.

### 3.3 Hash, identity and similarity
- `voxel_sha256` = SHA-256 of the concatenation of ASCII `v1|R=<decimal R>|` and `np.packbits(occ.ravel(order="C"), bitorder="little")`.
- `canonical_hash` = the smallest `voxel_sha256` over the **48-element cube group** (the 24 orientation-preserving rotations plus the 24 orientation-reversing compositions with reflections). Index maps are fixed: an axis sign flip maps `i → R−1−i` (`np.flip`, equivalently `np.take` with a modular index array); an axis permutation is `np.transpose`. **`np.roll` MUST NOT be used here.** Recipes are origin-anchored and the offset range is restricted to `a ∈ [0, 0.5]` (Section 5.3), so the ±c translation/inversion twins reported in Appendix B2 are not generated; spatial translation invariance is enforced by the separation metric below, not by a shifted hash.
- **Separation metric (v1.2).** For grids `A, B`, define
  `delta_nd(A,B) = min over g ∈ G48, s ∈ Z_R³ of HammingFraction(A, shift(g(B), s))`.
  Implement with FFT cross-correlation: for each group element `g`, `corr = IFFT(FFT(A) · conj(FFT(g(B))))`; the maximum over all shifts and group elements gives the maximum overlap, and `delta_nd = (|A| + |B| − 2·overlap_max)/R³`. This catches rotated-and-shifted copies, mirror images, and the gyroid `c`/`−c` inversion pair. Density is invariant under the group and shifts, so the `|rho_1 − rho_2| ≤ tau_nd` prefilter remains lossless.
- `sample_id` = first 32 lowercase hex characters of SHA-256 of `canonical_hash + "|" + family_id`. IDs never depend on row order.
- All seeds derive from SHA-256 (never Python's `hash()`): `seed = int(SHA256("v1|" + family_id + "|" + str(slot_id) + "|" + str(attempt_index) + "|" + str(master_seed)).hexdigest()[:16], 16)`. Use NumPy `Generator(PCG64(seed))`. Additional deterministic generators use seeds `master_seed + k` as specified in the section that names them. `slot_id` is a stable family-and-density-bin slot index assigned before generation; retries increment `attempt_index` from zero. `master_seed = 20261108`.

---

## 4. Derived quantities (exact formulas)

Given a cubic-symmetric stiffness with constants `c11 = C[0,0]`, `c12 = C[0,1]`, `c44 = C[3,3]` from `C_cub` (Section 6.4):

- Bulk modulus: `K = (c11 + 2·c12) / 3`.
- Shear bounds: `G_V = (c11 − c12 + 3·c44) / 5`; `G_R = 5·(c11 − c12)·c44 / (4·c44 + 3·(c11 − c12))`; Hill shear `G_H = (G_V + G_R) / 2`.
- **`E_Hill = 9·K·G_H / (3·K + G_H)`**; **`nu_Hill = (3·K − 2·G_H) / (2·(3·K + G_H))`**.
- Zener ratio `A = 2·c44 / (c11 − c12)`.
- **Directional constants (stored labels):** `E100 = (c11 − c12)(c11 + 2·c12) / (c11 + c12)`; `nu100 = c12 / (c11 + c12)`. Compliances `s11 = (c11 + c12) / ((c11 − c12)(c11 + 2·c12))`, `s12 = −c12 / ((c11 − c12)(c11 + 2·c12))`, `s44 = 1/c44`; `E111 = 1 / (s11 − (2/3)(s11 − s12 − s44/2))`.
- **Conditioning vector, fixed order: `[log10 E_Hill, rho, nu_Hill, log10 A]`.** E and A are log-scaled because the lookup distance was already defined in log space (v1.1) while the model input was standardised in raw space; conditioning on the logs removes that mismatch (Appendix B). `rho` and `nu_Hill` remain linear (`nu_Hill` may be negative). Raw `E_Hill`, `rho`, `nu_Hill`, `A` and the directional constants remain authoritative stored labels; the vector is the model input only. If the pilot demotes ν under Decision 25, the vector is `[log10 E_Hill, rho, log10 A]` and this is recorded in the frozen config.
- Distance space for the lookup baseline and the hard flag is **the standardised conditioning vector** (train-only mean and `ddof=0` standard deviation).

---

## 5. Geometry families

### 5.1 Common rules
- Each family is a deterministic, parameterised recipe (canonical JSON, UTF-8, sorted keys, no insignificant whitespace, finite numbers, `ensure_ascii=false`) rasterising to `occ` with no randomness inside the rasteriser. All randomness is in parameter sampling and is seeded (Section 3.3). The same recipe and `R` MUST give a bit-identical grid in the frozen environment. Cross-platform bitwise identity is not promised; a qualified environment and regeneration check are required per supported platform.
- Rasterisation uses voxel-centre sampling in float64. A voxel is solid if its value is **≤ threshold + 1e-12** (tie rule, also keeps symmetry-equivalent voxels together).
- The primary scale parameter (strut radius `r`, or level `t`) is selected by the order-statistic rule of v1.1: sort the per-voxel values (`d_i`, `|F − c|`, or `F`), choose the threshold whose occupancy density is closest to the requested density, include ties, break equal-distance ties toward the lower density. Reject `rejected_unreachable` if the best density differs by more than 0.01 or leaves the accepted range. Targets are never clamped.
- **Expanded variety axes (v1.2).** Symmetry is never assumed: base recipes are cubic by construction, but blend and hybrid recipes may break it, and L5 (Section 6.4) decides — any cell failing the cubic budget is rejected, including blends. Variety MUST come from real geometric changes, not from loosening `tau_nd`:
  - **Per-strut-class radii:** where a recipe has axial (⟨100⟩) and diagonal (⟨110⟩/⟨111⟩) strut classes, each class has its own radius multiplier `m_class ~ Uniform(0.7, 1.3)` applied to the density-derived scale `r`; the joint factor `f` applies within each class. This is a genuine extra parameter at fixed density.
  - **Hybrid strut modes:** axial and diagonal strut sets may be combined within the parent family (Section 5.2), with independent class multipliers.
  - **TPMS blends:** a blend weight `w ~ Uniform(0.05, 0.95)` mixes two cubic fields (Section 5.3). Endpoints are excluded to avoid duplicates of the pure families.
  - **`sym_random_field` candidate:** a cubic-symmetrised random periodic field (random Fourier modes projected onto the cubic group, including the translation set). It is generated only in the Phase 0 pilot, and included only if five-family converged capacity is below the 2,000 floor and it passes Section 5.5 with enough separated cells to close the shortfall.

### 5.2 Strut families (three definitions; two active)
A voxel is solid if `d_i ≤ r_class`, where `d_i = min(d_segment_i, d_node_i/f_class)`; distances are minimum-image distances on the periodic torus, node distance is over all nodes and images. Parameters: density-derived `r`, per-class multipliers `m_class`, joint factor `f_class ~ Uniform(1.0, 1.6)`. `octet_truss` is defined here for completeness and for solver benchmarks, but DL-4 excludes it from the active release set.

| Family ID | Nodes (unit-cell coordinates) | Struts / modes |
|---|---|---|
| `cubic_strut` | origin | `axial`: three axis-aligned lines through the origin (length 1), radius `m_ax·r`. `hybrid_cbcc`: the same three lines plus the four body diagonals of the BCC set, diagonal radius `m_d·r` |
| `octet_truss` (DL-4: not released) | `(0,0,0)`, `(½,½,0)`, `(½,0,½)`, `(0,½,½)` (FCC) | `octet`: every nearest-neighbour FCC segment (length `√2/2`), radius `m_d·r`. `hybrid_octet_axial`: the same segments plus the three axial lines, axial radius `m_ax·r` |
| `bcc_strut` | `(0,0,0)`, `(½,½,½)` | `bcc`: body node to eight corner images, radius `m_d·r`. `hybrid_bcc_cubic`: the same diagonals plus three axial lines, axial radius `m_ax·r` |

### 5.3 Sheet/network families (three, all active)
Let `x = 2π·u`, `u ∈ [0,1)³`. **Exactly one period per cell edge (`k = 1`).** A `k = 2` cell is a 2×2×2 tiling, has identical continuum stiffness and differs only by discretisation; it MUST NOT appear in the dataset and is used only as a diagnostic.

| Family ID | Field `F(x,y,z)` |
|---|---|
| `gyroid` | `sin x cos y + sin y cos z + sin z cos x` |
| `schwarz_p` | `cos x + cos y + cos z` |
| `diamond_nodal` | `cos x cos y cos z − sin x sin y sin z` (Diamond-type nodal approximation, **not** the standard Schwarz-D field; name it so in the data card and any paper) |

- **Offset range (v1.2 fix).** Sheet offset is `c = a·σ_F` with **`a ~ Uniform(0, 0.5)`** and `σ_F` the population standard deviation of `F` over voxel centres. v1.1 sampled `(−0.5, 0.5)`, which generated exact translation twins for P and diamond (`c` and `−c`) and inversion/mirror twins for gyroid; the halved range removes these while retaining the two-labyrinth volume-ratio variety.
- **Blend mode (v1.2).** For `gyroid` and `schwarz_p`, mode `blend_sheet` / `blend_network` uses `F_w = (1−w)·F_own + w·F_other`, with `w ~ Uniform(0.05, 0.95)` and `F_other` the other family's field. Density inversion uses `F_w`. Blend cells keep the parent family ID; the manifest records `w` and `F_other`.
- Modes: **sheet** (`|F − c| ≤ t`, `t > 0` solved for density), **network** (`F ≤ t`), and the blend variants. Mode selection is in Section 5.4.
- Cubic elastic symmetry is measured, not assumed: an offset sheet may lose operations that map `F → −F`; L5 decides. The `diamond_nodal` network mode may fail and will be rejected.

**Effective diversity (state in the data card).** Recipes are now: three strut families with (density, class multipliers, mode, joint factors), three TPMS families with (density, mode, offset, blend weight), plus one pilot-only random-field candidate. This is still a low-dimensional parametric space; capacity, not attempt count, limits the dataset (Section 9.0).

### 5.4 Sampling plan (how the cells are drawn)
- **Capacity-limited quotas:** let `target_cells` be the pilot-determined target from **converged** capacity (Section 9.0) and `capacity_f` the converged capacity estimate for included family `f`. Allocate evenly across included families, cap each family at `min(capacity_f, 2,000)`, and redistribute one cell at a time in **round-robin order determined by `Generator(PCG64(master_seed + 6))` per pass**, not fixed ascending family-ID order (v1.1 bias toward alphabetically early families; Appendix B16).
- **Density strata:** half-open bins `[0.10,0.15)`, …, `[0.55,0.60]`. A bin is supported if ≥15 of the 100 pilot recipes pass V1–V6 and are unique **and** the converged capacity probe retains ≥5 separated cells in it. Unsupported bins are dropped and reported.
- **Other parameters:** modes cycle as in v1.1 with `modes[(j+a) % len(modes)]`; sheet `a ~ Uniform(0,0.5)`; blend `w ~ Uniform(0.05,0.95)`; class multipliers `m ~ Uniform(0.7,1.3)`; joint factors `f ~ Uniform(1.0,1.6)`. Store the exact seed and parameters for every attempt.
- **Slot and retry rules:** as in v1.1 — stable slot IDs, one requested density drawn with `attempt_index=0` and held fixed, ≤10 attempts per slot, total attempts ≤ `10 × target_cells`, passes in ascending slot ID with replacement slots after pass 9. **Resumed determinism caveat (Appendix B):** outcomes near solver tolerances MUST be recorded with their residual and the final label re-solved single-threaded in a fresh process (G5); worker count and reduction order are frozen in config (Section 6.3).
- **Near-duplicate decision is one-way:** a candidate rejected because its blocking anchor later failed FEA is **not** reconsidered in v1.2; this preserves the fixed-order determinism of Section 6.2. The number of such cases MUST be counted and reported in G11/data card as a known efficiency loss.
- **Shortfalls:** as in v1.1 (fewest-accepted family first, tie-break by round-robin order recorded in config), stop at target/eligibility/caps, and do not qualify a release below 2,000.

### 5.5 Family inclusion rule (frozen)
A family stays only if, at the selected resolution, it has all of:
1. Bit-identical regeneration of all pilot recipes in the frozen environment.
2. ≥400 of 1,000 pilot attempts pass V1–V6 and are unique.
3. ≥30 geometry-passing pilot cells available for FEA, with ≥27 of 30 solves converging.
4. At least half of converged cells pass the cubic budget in Section 6.4 (`2*n_cubic >= n_converged`). **L7 is a warning and does not reject** (Decision 24); its warning rate is reported per family.
5. The **converged** geometry-only capacity probe (Section 9.0) retains ≥150 separated cells for the family.
If fewer than 30 cells are available the family fails for insufficient evidence. Partition passing pilot cells by `(density_bin, mode)` (plus blend/class mode where applicable), sort by seed, round-robin across lexicographically sorted nonempty partitions until 30 are selected. A failed family is dropped with no replacement; releasing fewer than five active families is acceptable and documented.

---

## 6. Acceptance pipeline (cheap checks first)

Every attempt, accepted or rejected, is one row in an append-only ledger with a stable reason code (Section 8.3). FEA runs only on cells that pass geometry and separation checks.

### 6.1 Geometry filters (before FEA)
| ID | Check | Pass condition |
|---|---|---|
| V1 | Density | achieved `rho` in `[0.09, 0.61]` and within 0.01 of requested |
| V2 | Solid connectivity | exactly one **26-connected** solid component whose periodic cycle lattice equals `Z³` |
| V3 | No trapped void | every 6-connected void component has cycle-lattice rank ≥ 1. This truncates high-density octet ranges; report it, do not relax it |
| V4 | Minimum feature | opening of solid and void by the 19-voxel ball `B = {o ∈ {−1,0,1}³ : |o|² ≤ 2}` removes ≤ `eps_open` of each phase, opened solid remains one 26-component with cycle lattice `Z³`. **`eps_open` is selected by an exhaustive pilot sweep** (Section 9) over `{0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04}`, then one refinement pass around the best value with multipliers `{0.5, 0.75, 1, 1.5, 2}` clipped to `[0, 0.04]`. Choose the value that maximizes retained unique V6-passing cells across included families subject to: ≥90% of geometry-passing strut-family pilot cells pass V4, the connectivity-after-opening clause holds, and all hand-built V4 fixtures produce the expected result. The fixture set MUST include must-fail thin-neck and thin-wall cases at the intended 3-voxel feature scale; report the thin-feature false-negative rate at the selected value. Yield-maximizing is bounded by those must-fail fixtures, not by pass rate alone. Tie-break to the smallest `eps_open`; if none qualifies, use `0.02` and report. Record the full sweep, not just the selected value. Until the pilot resolves it the skeleton value `0.005` is provisional |
| V5 | Exact uniqueness | `canonical_hash` (48-group) not already present among accepted/pending cells |
| V6 | **No point-weld load path (v1.2)** | solid is **6-connected** (face-connected) with cycle lattice `Z³` **and** `pinch_count == 0` |

**Cycle lattice (V2/V3).** As in v1.1: flood fill while recording integer cell offsets; differences across wraps are cycle vectors; V2 requires the lattice to be `Z³` (3×3 minors have GCD 1), V3 requires rank ≥ 1 per void component. V3 is a manufacturing-motivated screen and excludes closed-cell structures; state this.

**Why V4 has a tolerance.** As in v1.1: opening removes sharp concave crease tips, so a zero-tolerance test rejects essentially every strut junction. `eps_open` tolerates tips while rejecting thin features; the connectivity-after-opening clause catches thin necks. V4 is a resolution-specific geometric screen (3 voxels = `3/R`), not a printable-feature limit.

**Pinch metric and V6.** Store `pinch_count`, the number of 2×2×1 checkerboards (three orientations) and 2×2×2 opposite-corner configurations. Under v1.1 this was recorded only; v1.2 makes `pinch_count == 0` and 6-connectivity a hard gate because point contacts carry no stiffness in the continuum limit (Appendix B). Update the filter fixtures accordingly: the "edge-touching blobs" fixture MUST now **fail** V6 (it may still pass V2).

### 6.2 Near-duplicate control (before and after FEA)
- **Metric:** `delta_nd` from Section 3.3 (min Hamming over the 48-element cube group and all cyclic shifts, by FFT cross-correlation). `tau_nd = 0.02`, density window `0.02`, across all families. Record both the raw Hamming distance and `delta_nd` so the effect of translation/reflection canonicalisation is auditable.
- **Rule (before FEA):** in the fixed attempt order, a candidate passing V1–V6 is rejected as `rejected_near_duplicate` if `delta_nd ≤ tau_nd` to any accepted cell or to any earlier cell of the same pass that passed geometry. A cell that later fails FEA or labels no longer blocks later passes (but rejected candidates are not reconsidered, Section 5.4).
- **Consequences:** (a) no two released cells are within `tau_nd` under the strengthened metric; (b) `group_id = sample_id`, no groups; (c) decisions depend only on earlier decisions in a fixed order; (d) FEA is spent only on separated cells. This replaces v1's transitive grouping (cap 20).
- **Order fairness:** the capacity probe and production separation use the round-robin family order from Section 5.4; the pilot reports retained counts under fixed ascending order as a sensitivity check.
- **Post-FEA property duplicate (L8, Section 6.4):** catches distinct grids with identical cubic invariants that `delta_nd` cannot detect.

### 6.3 Homogenization (FEA labelling)
As in v1.1, with the following v1.2 hardening:
- Mesh: one hex8 per solid voxel, full 2×2×2 Gauss integration, nodes shared across faces, edges and corners (26-welded model), voids omitted. hex8 preserves cubic symmetry; the Kuhn tet mesh of v1 does not.
- Periodic fluctuation BCs with one master per periodic equivalence class; zero-mean constraint on `u'`; no arbitrary physical restraint.
- Six unit macroscopic strain cases in Voigt order; assemble `C_V` from full volume-averaged stress over solid domain divided by total cell volume; use all stress components, not only energy.
- Linear solver relative residual `≤ 1e-8` per load case; zero RHS invalid; stagnation/iteration limit ⇒ `rejected_solver`. Record residual, iterations, per-case status, mesh size, runtime, solver/library versions, **worker count, thread count and reduction order**.
- **Determinism under threading (Appendix B):** worker count and per-worker thread count are frozen in config; no dynamic scheduling may change reduction order for a given cell. Any cell whose residual lies within `10×` the convergence tolerance is flagged `near_tolerance` in the manifest, and G5 re-solves 100 cells single-threaded in a fresh process to confirm bit-stability. Two heavy FEA campaigns MUST NOT run concurrently on the same machine.
- **Known behaviour:** hex8 over-stiffens features only ~3 voxels thick (shear locking). Section 9 refinement measures it per invariant; labels are not recomputed.

### 6.4 Label checks (after FEA, every cell)
| ID | Check | Pass condition |
|---|---|---|
| L1 | Finite | no NaN/Inf in `C` or derived values |
| L2 | Symmetric | Kelvin `‖C − Cᵀ‖_F / ‖C‖_F ≤ 1e-6`; symmetrise and record pre-symmetrisation asymmetry |
| L3 | Positive definite | smallest Kelvin eigenvalue ≥ `1e-6` |
| L4 | Voigt bound | `rho·C_s − C` PSD in Kelvin within `−1e-6·rho` |
| L5 | **Cubic symmetry** | global `r_cub = ‖C_K − C_cub,K‖_F / ‖C_K‖_F ≤ 0.02` **and each of the three invariant residuals (K, c11−c12, c44) computed from `C_K` vs `C_cub` ≤ 0.02**. Report all four numbers |
| L6 | Scalar consistency | derived values recomputed from `C_cub` match stored to relative `1e-9` |
| L7 | **Hashin–Shtrikman Warning** | `K ≤ K_HS·(1 + hs_slack)`, `K_HS = 4·G_s·K_s·rho / (3·(1−rho)·K_s + 4·G_s)`. **`hs_slack` is pilot-calibrated from the measured 95th-percentile per-invariant refinement error, clamped to [0.01, 0.05].** A violation sets `L7_warning` with the cell's `K`, `K_HS` and `hs_slack`; it **does not reject**. Reason (Appendix B): conforming FE is over-stiff relative to the exact voxel solid (shear locking at 3-voxel features) and TPMS sheets sit close to the HS bound, so a 1e-6 slack would flag legitimate cells. §5.5(4) and G4 no longer require "none violates L7" |
| L8 | **Property duplicate (v1.2)** | reject as `rejected_property_duplicate` if any previously accepted cell has all three `C_cub` invariants within relative `1e-3` of this cell's and `|rho−rho'| ≤ 0.001`. This catches grids that `delta_nd` treats as distinct but that have identical elastic response |

`E_Hill`, `nu_Hill`, Zener and directional constants are computed from `C_cub`. Full `C`, `r_cub`, per-invariant residuals and L7 status are stored. The v1.1 claim that an L7 violation indicates a solver defect is **withdrawn**.

---

## 7. Splits, leakage control and targets

As in v1.1, with these v1.2 changes:
- **Unit of assignment = cell** under `delta_nd` (Section 3.3); `group_id = sample_id`.
- Fractions and stratification unchanged (80/10/10, family × 5 density bins, PCG64 assignment, ±1 percentage point global tolerance).
- **Normalization** uses train only, on the **conditioning vector of Section 4 (log-scaled)** and on the stored raw labels separately; zero standard deviation fails release. Store feature order and train hash.
- **`hard` flag:** top `ceil(0.25·N_test)` by distance in standardised conditioning space, tie-break by `sample_id`.
- **Confidence intervals (Decision 26):** with ~130 test and ~33 hard cells, every reported metric (lookup error, leakage fraction, hard-subset metrics, coverage, ν/Zener ranges) MUST carry a 95% bootstrap CI with 2,000 replicates using `Generator(PCG64(master_seed + 5))`, resampling cells within the relevant stratum. Report point estimates and intervals; do not present point estimates alone.
- **Property-space leakage report (mandatory, not a gate):** distribution of nearest-train distance and the fraction of test cells with a train cell within 2% relative `E_Hill` and 0.01 in `rho`, with CIs.
- **Model-input rule:** `family_id`, `parameter_json`, mode and recipe parameters are metadata only. Conditioning is the log vector of Section 4 (or its ν-dropped form).
- **Targets** are stored held-out labels; never interpolated.
- **Lookup baseline:** nearest train cell in standardised conditioning space; report mean relative error for `E`, `rho`, Zener, MAE/RMSE for `nu`, overall and on `hard`, with CIs. State the near-zero `nu` convention if a relative metric is shown. The baseline is expected to be strong; model claims MUST be framed against it.
- **Augmentation:** the 24 proper cube rotations MAY be applied during training only, with stiffness rotated consistently. **Mirror-reflection augmentation remains excluded** (ROADMAP.md "never implement"); using the 48-element group for *dedup* and for the §7.1 symmetrisation protocol does not authorise mirror augmentation or stored reflected copies.

### 7.1 Evaluation protocol for generated cells
1. **Binarise** the generated soft grid at 0.5 at resolution `R`, **after cubic symmetrisation** (next step). No post-hoc smoothing/repair unless applied and reported for all methods.
2. **Symmetrisation (v1.2 decision, Appendix B12).** A generated grid is not exactly cubic by construction, and an origin-centred symmetrisation cannot represent gyroid-type cells whose cubic operations include translations. Apply `S(g) = mean over the 48-element cube group and the family's recorded translation set` to the soft occupancy before binarisation. The pilot records the required translation set per family (quarter-cell shifts for gyroid/diamond; identity for origin-centred struts/P). Report `r_cub` before and after symmetrisation. L5 is **not relaxed**; cells still failing L5 after symmetrisation count as failures.
3. **Validity:** apply V1–V6 (V1 without requested-density tolerance) and report validity rate; invalid cells are excluded from property metrics and counted as failures.
4. **Labelling:** same production solver; report `r_cub` and the per-invariant residuals; compute derived properties from `C_cub`. L1–L6 and L8 failures count as failures; **L7 is a warning**. Report how many fail only L5.
5. **Accuracy:** per-invariant errors and `E_Hill` error alongside the Frobenius error, against each held-out target, overall and on `hard`, next to the lookup baseline, with 95% CIs.
6. **Novelty:** minimum `delta_nd` to train; cells within `tau_nd` count as copies.
7. **Diversity:** mean pairwise `delta_nd` and number of separated cells for repeated generation at one target.
8. Report sample counts per target and random seeds.

---

## 8. Release contents

### 8.1 Directory (immutable and read-only after qualification)
Unchanged from v1.1:
```
data/golden/
  dataset_train.h5  dataset_val.h5  dataset_test.h5
  manifest.parquet          one row per accepted cell
  ledger.parquet            one row per attempt (accepted or rejected)
  splits.parquet            sample_id, split, group_id, hard
  normalization.json        train-only statistics + feature order + train hash
  config_frozen.yaml        every number in this file, resolved
  data_card.md  checksums.sha256  environment.lock  qa/ (reports, incl. converged capacity probe, V4 calibration and cross-check)
  eval/ (evaluation harness, Section 7.1)
  LICENSE_DATA (CC-BY-4.0)  LICENSE_CODE (MIT)  CITATION.cff
```

### 8.2 HDF5 schema (each split file)
| Key | Shape | Type | Meaning |
|---|---|---|---|
| `/voxels` | `(N,R,R,R)` | uint8 | binary solid mask |
| `/stiffness_tensor` | `(N,6,6)` | float64 | symmetrised effective `C` |
| `/conditioning_vector` | `(N,D)` | float64 | `D=4` (or 3 if ν demoted): `[log10 E_Hill, rho, nu_Hill, log10 A]` |
| `/directional_constants` | `(N,3)` | float64 | `[E100, E111, nu100]` |
| `/sample_id`, `/voxel_sha256`, `/family_id` | `(N,)` | UTF-8 string | identity; family IDs never truncated |
| `/parameter_json` | `(N,)` | UTF-8 string | all recipe parameters, canonical JSON (metadata only) |

File attributes: schema version **1.2**, release ID, split, resolution, axis order, Voigt order, shear convention, base-material constants, solver ID, config hash, code revision.

### 8.3 Manifest and ledger
- **Manifest columns:** as in v1.1 plus `pinch_count` (now gate V6), `V6` result, per-invariant residuals, `inv_err` where applicable, `L7_warning` + `hs_slack`, `near_tolerance` flag, `blend_weight`/`strut_class_multipliers`/`mode` where applicable, worker/thread/reduction settings, and 95% CIs for report-level aggregates.
- **Ledger columns:** as in v1.1.
- **Outcomes:** `accepted`, `rejected_unreachable`, `rejected_geometry` (V1–V6), `rejected_duplicate` (V5), `rejected_near_duplicate`, `rejected_solver`, `rejected_label` (L1–L6, L8). L7 warnings are recorded as a secondary field, not an outcome. `attempts = accepted + all primary rejection classes`.

---

## 9. Pilot (bounded study; decides only what is listed)

### 9.0 Blocking first step — geometry-only capacity probe (no FEA)
Run this **before** the hex8 solver, cross-check solver or gate implementation (v1.2 ordering, Section 14 Phase 0). At the fixed production resolution (64³), for each candidate family, generate candidates stratified over the 10 density bins using the production attempt order, parameter distributions and round-robin family order (Section 5.4), apply V1–V6, then apply Section 6.2 separation using `delta_nd` (48-group + translations) jointly across families. Screen `sym_random_field` only if the five-family converged capacity is below the 2,000 floor. A 48³ run MAY be used as a cost/sensitivity diagnostic only; it cannot become the production resolution without Section 12 change control.

- **Local pilot budget:** at most **two wall-clock hours total across all five families**, including checkpointing and report or summary work. Run in stages and stop with enough time to preserve the latest complete checkpoint and matching attempt ledger. Report actual elapsed time, attempts and retained counts by family, and the stop reason. A time-capped result provides diagnostic evidence. Capacity, production `eps_open`, and release sizing stay provisional when convergence evidence is incomplete. A later session requires a separate decision.
- **Pre-release exception (DL-6, approved 2026-12-20):** close the local diagnostic after the completed 16,000-attempt report and permit a smaller experimental pilot using the observed geometry counts and provisional `eps_open = 0.04`. The run remains unsaturated. Its outputs must be identified as provisional pre-release evidence, with no qualified golden release or frozen converged capacity. The original capacity and release criteria remain binding for a qualified release.
- **Capacity qualification, if pursued:** start at 5,000 per family; double (10k, 20k, 40k) while the retained count grows by ≥5% between successive counts. Define `capacity_f` as the retained count at the first doubling where growth < 5%; if growth is still ≥5% at 40k, report that retained count as an unsaturated lower bound. The 40k point is the ceiling of the qualification schedule. The local diagnostic may end earlier.
- **Report per family and density bin:** candidates, V1–V6 pass count, retained count at each τ ∈ {0.01, 0.02, 0.04}, V4 pass rate versus the full `eps_open` sweep in Section 6.1, V3 truncation of high-density bins, and the cross-family composition of retained cells.
- **Twin audit:** report retained counts with (a) 24-rotation-only Hamming, (b) 48-group Hamming, (c) full `delta_nd`. This quantifies the duplicate problem in Appendix B2 and verifies the fix.
- **V4 rule application:** apply the Section 6.1 exhaustive-sweep rule to freeze `eps_open`; report the selected value, tie-break, fixture results and the full pass-rate curve.
- `capacity_total = Σ min(capacity_f, 2,000)` over included families, using converged values only.

### 9.1 Pilot recipes and FEA
For each of the five active families (plus the screened candidate, if the capacity shortfall triggers it), generate 100 recipes in each of 10 requested-density bins (1,000 per family) at the fixed production resolution (64³), solve the density threshold at that `R`, run V1–V6, then FEA on 30 stratified geometry-passing cells per family (Section 5.5). Report attempt counts, accept counts, FEA identities and rejection reasons. A 48³ run is an optional cost/sensitivity diagnostic using the same recipes; it is reported separately and never enters capacity or release sizing.

**Early ν check (Decision 25):** from the pilot `C_cub`, report the achieved `nu_Hill` span per family and overall with a 95% CI. If the overall CI lies entirely below 0.05, ν MUST be removed from the conditioning vector and retained as a stored label; this demotion is pre-approved and recorded in `config_frozen.yaml`. Report this before any model work. Also report directional `nu100` ranges.

### 9.2 What the pilot decides
1. **Target size at the fixed resolution.** Resolution is fixed at 64³ (Decision 2) and is not re-selected. Determine eligible families using Section 5.5 with converged capacity. Release requires `capacity_total ≥ 2,000`. Target rule: `target_cells = min(10,000, floor(0.9 × capacity_total))`, reduced by the 120-wall-hour time rule below; the exact target in `[2,000, 10,000]` is a pilot-frozen value. Estimate outcomes/runtime by the v1.1 10,000-replicate bootstrap (`PCG64(master_seed + 1)`), now using converged capacity for slot supply and **fixed worker/thread/reduction settings**; report the limitation that FEA is pooled by family (per-bin observations published). If the time rule cannot fit 2,000 cells at 64³, add compute/time through change control; do not change resolution. No solver switch or GPU within v1.2.
2. **Family inclusion** under Section 5.5, supported bins, and the `sym_random_field` capacity-shortfall screening: it enters only if five-family capacity is below 2,000 and the candidate passes Section 5.5 with enough separated cells to clear the floor.
3. **Near-duplicate sensitivity** at τ ∈ {0.01, 0.02, 0.04} including cross-family pairs and the translation/reflection/twin audit of Section 9.0. Production τ stays 0.02.
4. **Solver verification (all MUST pass before production, except the `k=2` diagnostic deferred by §12.1; truss scaling is a required disclosed diagnostic under DL-9):**
   - solid cube: all 36 entries vs isotropic analytic tensor, relative `1e-6`;
   - two-layer equal-volume laminate normal to x (E₁=1, E₂=0.5, ν=0.3): all 36 engineering stiffness entries against the exact traction-continuity solution within relative `1e-6` (tensor-scale absolute criterion for analytic zeros); benchmark-only multi-material option disabled in production;
   - same laminate rotated to y: all 36 entries against the rotated analytic solution within `1e-6`, and full tensor vs x-axis permutation, relative Kelvin Frobenius `1e-6`;
   - **symmetry exactness (v1.2 expansion):** Schwarz-P and cubic strut (origin-centred, easy cases) **plus gyroid and `diamond_nodal` using their translated symmetry operations**, each with `r_cub ≤ 1e-6`. This requires `R % 4 == 0` (64 is the production resolution); state this constraint in the report;
   - **low-density scaling diagnostic (DL-9):** with void contrast fixed at `E_void = 0` for production and `E_void = 1e-6·E_s` for the FFT cross-check (report sensitivity at `1e-8`), verify simple-cubic `E100 ≈ ρ/3` and BCC directional `E100 ∝ ρ²` (fitted exponent within ±0.2 of 2) on active families, and octet directional `E100 ≈ ρ/9` on the retained octet generator as a solver benchmark (octet is not a released family under DL-4). These are slender-truss asymptotic reference laws. Report directional and Hill moduli separately, because the affine octet Hill coefficient is `53/333` and the ideal BCC axial tensor has zero tetragonal stiffness. Publish achieved density, voxel radius, V2/V6 validity, pinch counts, both modulus labels, fitted exponents and ideal-reference discrepancies; skip invalid geometry before FEA and disclose it. The diagnostic uses asymptotic references as context, while the exact cube/laminates and independent same-physics comparison provide numerical acceptance. See [the scientific review](docs/PHASE0_2_DIAGNOSTICS.md);
   - **bounds sanity:** pilot cells satisfy L4; L7 is a warning, report its rate and calibrate `hs_slack`;
   - **independent cross-check (DL-8):** ≥10 pilot cells covering every included family. The primary independent reference uses separately assembled, fully integrated solid-only hex8 elements at zero void stiffness, so both solvers model the same material and discretisation. Both positive-void FFT-preconditioned comparisons (`1e-6` and `1e-8`) must converge and be reported as material-contrast diagnostics. The primary tensor comparison uses the same-discretisation limit below. Report Frobenius error **and `inv_err`** per cell. Required: ≤`1e-4` (same discretisation) or ≤5% (differing discretisation) on **both** Frobenius and `max(inv_err)` (including `E_Hill`); a 5% tolerance without the per-invariant comparison is not acceptable (Appendix B). Larger disagreement blocks production until explained. G5's same-solver re-run proves repeatability only; this check catches systematic shear-factor or periodic-pairing errors;
   - **discretisation sensitivity:** refine 20 pilot geometries by splitting each hex into 8 (no resampling), report Frobenius **and per-invariant** differences and medians. If median `max(inv_err)` >5%, the data card MUST state this sensitivity; production labels are not recomputed. This is mesh convergence on the voxel solid, **not** the voxel-vs-smooth-geometry error;
   - **period-invariance diagnostic:** `k=2` supercell for 10 TPMS recipes at the same resolution, report `inv_err` vs `k=1`; diagnostic only.
5. Freeze the pilot target, families, supported bins, τ, `eps_open`, `hs_slack`, conditioning dimension, solver settings, worker/thread/reduction settings and checkpoint interval in `config_frozen.yaml` only after the integrated dry run and final time projection. Resolution is already frozen at 64³.

**Integrated dry run and time rule:** as in v1.1 — 200 attempts at 64³ exercising generation, all filters, separation, real FEA, checkpoint/write/read/resume and reporting; replace provisional runtime terms with observed throughput/overhead and rerun all 10,000 bootstrap replicates. The latter determines the frozen target.

**Time and stop conditions:** the integrated pilot is planned for seven working days. The current local geometry diagnostic has a separate two-hour total cap under §9.0. If evidence is incomplete, record the outstanding decisions and use change control for any extension. Production requires completed pilot decisions and passing solver checks.

---

## 10. Production run

As in v1.1, with:
1. Validate frozen config; refuse if output exists or a required value is empty.
2. Confirm the Section 9 integrated dry-run report is present and passes; do not regenerate it into the production path.
3. Fixed attempt order; sequential geometry/separation then parallel FEA; checkpoint every 50 completed attempts with verified temporary files; resumed runs MUST produce the same accepted cells. Enforce the frozen worker/thread/reduction settings; flag `near_tolerance` cells; do not reconsider rejected near-duplicates (Section 5.4).
4. Never keep a partial or failed solve as a label.
5. Reconcile ledger/manifest/HDF5, run Section 11, checksum, set read-only.

---

## 11. Release gates (every gate is mandatory; §12.1 as amended by DL-9 defers the period diagnostic)

| Gate | Pass condition |
|---|---|
| G1 Freeze | config, code revision and environment lock written/hashed before production |
| G2 Geometry | 100% accepted cells pass V1–V6; independent second implementation agrees on 100% of a reproducible `ceil(0.05N)` sample (seed `master_seed + 2`). **Fixtures updated:** edge-touching blobs fail V6; a gyroid translated-symmetry fixture passes only with the translation set |
| G3 Identity | 100% unique `canonical_hash` (48-group), recompute from stored grids; IDs unique; `delta_nd` audit recomputed |
| G4 Labels | 100% pass L1–L6 and L8; solver statuses converged; no missing values; **L7 warnings reported, not gated** |
| G5 Solver | Section 9 verification passed; 100 accepted cells re-solved single-threaded from stored voxels in a fresh process agree to relative `1e-6` **and `max(inv_err) ≤ 1e-4`**; ≥10 accepted cells agree with the independent implementation within Section 9 tolerances |
| G6 Splits | No exact, rotated, reflected or translated copies across splits under `delta_nd`; fractions within tolerance; train-only normalization; split file hashed; property-space leakage report with CIs published |
| G7 Reconciliation | Ledger, manifest, HDF5, checksums agree on counts and IDs |
| G8 Loadability | Clean-checkout loader reads all splits with expected shapes/dtypes/units |
| G9 Reproduction | Three batches (`master_seed + 4`) regenerate bit-identically and `C` within `1e-6`/per-invariant tolerance on the same machine type |
| G10 Review | Teammate reproduces ≥3 accepted rows per included family; supervisor signs off |
| G11 Coverage report | Counts by family × density bin, unfilled slots, dropped bins, **converged capacity and saturation curve**, V3-truncated ranges, `eps_open`/`hs_slack`, ν/Zener ranges with CIs, near-duplicate reconsideration count, family-order sensitivity, and all L7 warnings published (report, not a pass threshold) |
| G12 Evaluation harness | Section 7.1 harness runs end to end on the lookup baseline and 20 held-out cells (labels recomputed equal stored within `1e-6`/per-invariant tolerance) |

A failed gate blocks release. Fix and re-run the affected gate plus regressions. Thresholds are never relaxed to reach the cell count; shortfalls are handled by fewer cells (down to the floor) or documented unsupported regions.

---

## 12. Change control

Everything above is frozen at the start of the pilot. A change to Sections 2, 5, 6 or 7 needs a written request stating (a) the change, (b) cost in weeks, (c) what is dropped to pay for it, (d) owner approval, recorded in a dated deviation log copied into the data card. After production begins, any change to labels, geometry, thresholds or splits is a new release with its own ID.

### 12.1 Process right-sizing (owner decision 2026-12-06: narrowed)
Appendix B21 argues the v1.1 process outweighs the modelling time. **The owner approved only a narrow right-sizing.** **Deferred to a post-release report:** the `k=2` period diagnostic. DL-9 reinstates both laminate benchmarks as mandatory exact numerical gates and retains truss scaling as a disclosed diagnostic. **Everything else remains mandatory:** G1–G12, G2's independent filter implementation, G8 (loadability), G9 (clean-checkout reproduction), the solid-cube analytic benchmark, the independent cross-check, the hash, the ledger, the hand-built fixtures, and every other Section 9 solver check. Deferring a check never permits a weaker correctness claim in the data card; the data card records deferred diagnostics and their reasons.

### Deviation log

| ID | Date | (a) Change | (b) Cost | (c) Dropped to pay for it | (d) Owner approval |
|---|---|---|---|---|---|
| DL-1 | 2026-11-09 | v1 → v1.1 from technical review: remove `k`; add sheet offset; rename `diamond` → `diamond_nodal`; online separation pruning; capacity probe and pilot-determined target; floor 5,000 → 2,000; V4 tolerance; 26/6 connectivity; hex8; L7 and directional constants; independent cross-check; density 0.09–0.61; evaluation protocol/G12; pilot 5 → 7 days | **Revised 2026-11-24:** original ≈1 week was optimistic; combined with DL-2 the realistic build/pilot estimate is **3–6 weeks** (hex8 solver, second solver, filters, capacity probe, bootstrap) | `k=2` variety; fixed 10,000 target; group-wise splitting; Kuhn-tet solver | **APPROVED 2026-12-06** |
| DL-2 | 2026-11-24 | v1.1 → v1.2 from the 2026-12 technical review (Appendix B): (1) capacity probe first and converged capacity; (2) offset `a ∈ [0,0.5]`, 48-group + FFT-translation dedup, L8 property duplicate; (3) L7 → calibrated warning; (4) V6 pinch/6-connectivity gate; (5) per-invariant errors in L5/cross-check/refinement/G5; (6) scaling-law cross-check validation and void contrast; (7) gyroid/diamond translated-symmetry benchmarks, `R % 4 == 0`; (8) pilot-calibrated `eps_open`; (9) V3 truncation reported; (10) log-space conditioning and early ν decision; (11) generated-cell symmetrisation protocol; (12) 95% CIs; (13) threaded-solve determinism, one-way near-dup rejection, round-robin family order, voxel-vs-smooth and ν_s limitations promoted; (14) variety expansions (class radii, hybrids, TPMS blends, `sym_random_field` candidate); (15) right-sizing proposal in §12.1 | **3–6 weeks total with DL-1** (capacity probe ~minutes at 64³ is cheap; the cost is solver + cross-check + gates); no 1-week estimate is defensible | Fixed `tau_nd` as a variety lever; v1.1 full gate set if §12.1 is approved; fixed 1e-6 L7 slack; 24-rotation-only dedup | **APPROVED 2026-12-06** |
| DL-3 | 2026-12-06 | Owner decisions: activate v1.2 (DL-1 + DL-2 approved); fix production resolution at 64³ (48³ diagnostic only); leave target size to the pilot within [2,000, 10,000]; screen `sym_random_field` only on a six-family capacity shortfall; select `eps_open` by an exhaustive pilot sweep with tie-break to the smallest value; narrow §12.1 to defer only the two laminate benchmarks and the `k=2` diagnostic; keep the ν-demotion and `hs_slack` pilot rules unchanged | None beyond the approved 3–6-week build; the denser `eps_open` sweep adds geometry-only pilot time | 48³ fallback; pre-approved `sym_random_field`; fixed four-point `eps_open` grid; broad §12.1 deferrals | **APPROVED 2026-12-06** |
| DL-4 | 2026-12-06 | Drop `octet_truss` from the active release set, leaving five active families; keep its generator in the frozen family order for diagnostics, solver benchmarks and a possible replay; `sym_random_field` shortfall screening now applies to five-family capacity. Evidence: the Phase 0 octet retry audit (`outputs/phase0_octet_retry_audit_2026-12-06.json`, 100 attempts) and the 50-recipe audit found 49/50 pinched candidates (all 25 plain `octet` recipes), 2/100 passing V1–V3 plus V6, and only 1 of the 300-candidate diagnostic cells reaching that combined gate. V4/V6 geometry, not label quality, drives the exclusion; no filter is relaxed | None: the probe iterates one fewer family, so Phase 0 geometry time falls. The octet generator and its tests remain, and octet's low-density scaling law stays as a solver benchmark | A sixth released family; octet-specific density-range reporting as a release input | **APPROVED 2026-12-06** |
| DL-5 | 2026-12-08 | Cap the current local Phase 0 diagnostic at two wall-clock hours total across five families, including checkpointing and reporting | At most two wall-clock hours for this diagnostic | Full capacity qualification deferred for the current local run | **APPROVED 2026-12-08** |
| DL-6 | 2026-12-20 | Close the completed local Phase 0 diagnostic and permit a smaller provisional pre-release pilot on the observed geometry evidence. The 1,560 retained cells and diagnostic `eps_open = 0.04` are provisional. All release gates and the 2,000-cell release floor remain binding for any qualified release. | Avoid further contract-sized capacity runs at this stage; pilot execution budget to be established | Capacity convergence and production threshold freeze deferred until a qualified release is pursued | **APPROVED 2026-12-20** |
| DL-7 | 2026-12-22 | Correct scaling observable in Section 9.2: use directional E100 for BCC and octet, with the same density schedule and tolerances. The octet coefficient 1/9 follows from the directional compliance; Hill averaging gives 53/333. Corrected gates remain failed and finite-density validation is required. | Targeted scientific benchmark review and rerun | Nothing; all qualification gates remain mandatory | Owner directed scientifically correct criteria; derivation and open validation recorded in [Phase 2 readiness review](docs/PHASE0_2_DIAGNOSTICS.md) |
| DL-8 | 2026-12-22 | Use independently assembled, fully integrated solid-only hex8 as the primary independent solver comparison, with the existing `1e-4` Frobenius and invariant limits. Retain fully integrated FFT-preconditioned positive void comparisons at `1e-6` and `1e-8` as mandatory converged and reported material-contrast diagnostics. Retain the ≥10 representative sample requirement. | Reference assembly and contrast runs | No accuracy threshold, sample count or other gate removed | APPROVED by owner on 2026-12-22 |
| DL-9 | 2026-12-22 | Reinstates exact full-tensor laminate x/y and rotation benchmarks as mandatory Section 9 numerical gates at `1e-6`; retains truss scaling as a mandatory disclosed diagnostic, with all results and invalid geometry recorded. Fixed-resolution voxel trusses do not justify strict slender-limit acceptance thresholds, and the octet fixture is pinched. | Two exact heterogeneous benchmark solves and scaling report | Asymptotic scaling pass requirement replaced by stronger exact analytical checks; independent comparison, all release gates, dataset geometry and sample minima preserved | APPROVED by owner on 2026-12-22 |

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| FEA at 64³ slower than hoped | Pilot measures it; resolution/target fall back by rule; no new solver; separation prunes FEA work |
| Capacity too low for the floor | Converged capacity probe first (§9.0); if below the floor there is no release; no attempt-count increase can fix a Hamming-limited curve — add real variety (§5.1) or change objective |
| Capacity estimate unstable with probe size/greedy order | Doubling-to-saturation rule; round-robin family order; sensitivity report; unsaturated values are lower bounds only |
| Duplicate/twin structures leak | `a ∈ [0,0.5]`; 48-group + translation-invariant FFT dedup; L8 property duplicates; G3/G6 recompute |
| L7 flags legitimate TPMS cells | `hs_slack` calibrated from measured discretisation error, clamped [0.01,0.05]; warning not rejection |
| Point welds produce non-convergent labels | V6 hard gate (`pinch_count == 0`, 6-connected solid); fixtures updated |
| Frobenius norm hides shear errors | Per-invariant comparisons everywhere; scaling-law validation anchors c44 |
| Cross-check tolerance unjustified | Void contrast specified; low-density scaling laws; 1e-4/5% on both norms and invariants |
| Symmetry benchmark too easy | Gyroid/diamond with translated symmetries; `R % 4 == 0` |
| V4 rejects thin struts; V6 rejects pinched joints at 64³ | Pilot-calibrated `eps_open`; V3/V6 truncation reported, not relaxed; `octet_truss` excluded on this evidence (DL-4) |
| Conditioning/normalisation mismatch; uninformative ν | Log-space conditioning; early ν span check with CI and pilot demotion rule |
| Generated cells fail L5 symmetrically | Cubic symmetrisation with translation set before binarisation; residual reported; L5 not relaxed |
| Small test/hard subsets | 95% bootstrap CIs on every reported metric |
| Threaded-solve nondeterminism | Frozen worker/thread/reduction settings; `near_tolerance` flags; G5 single-threaded re-solve |
| Family-order bias in greedy separation | Round-robin order seeded from `master_seed + 6`; sensitivity report |
| Voxel-vs-smooth gap understated | Explicit claim boundary (§1) and data-card statement; labels describe voxel geometry only |
| ν tied to base material | Stated in §3.2/§4 and data card |
| Process outweighs modelling | Narrow §12.1 right-sizing approved; the local Phase 0 diagnostic operates within the shared two-hour budget in §9.0 |
| Few cells for the model | Learning-curve report after release; no inverse-design/novelty claims (§1) |
| Filters vacuous | Hand-built fixtures: closed void, one-voxel bridge, **edge-touching blobs (must now FAIL V6)**, two-labyrinth sheet, slab, sharp-crease junction, thin neck, translated gyroid symmetry |
| Scope creep | §2 exclusions, §12 change control |

---

## 14. Phases (no dates in this file)

| Phase | Work | Exit |
|---|---|---|
| **0. Capacity and filter calibration (blocking, new in v1.2)** | Geometry-only converged capacity probe at the fixed 64³ (48³ optional diagnostic) with 48-group + translation-aware dedup and twin audit; V4 `eps_open` sweep; confirm `R % 4 == 0` | Converged capacity, selected `eps_open`, geometry-only family shortlist and resolution confirmed; do not build the FEA solver or gates before this exit |
| 1. Build and test | Five active generators plus the retained octet reference generator, `sym_random_field` shortfall candidate, filters V1–V6, separation, label checks L1–L8, hex8 solver, independent cross-check solver, evaluation harness, fixtures, config draft | Fixtures pass; config drafted |
| 2. Pilot | Pilot, solver verification (incl. scaling laws and translated symmetries), ν-span check, final family inclusion, integrated dry run, time projection | Config frozen (ν decision, target size, final family set) |
| 3. Production and release | Production, audit, gates, review, data card | Release qualified and read-only |

Each phase starts only when the previous exit is met. Calendar dates and durations are set outside this file.

---

## 15. Frozen configuration skeleton

```yaml
dataset_version: 1.2.0
master_seed: 20261108
resolution: 64               # fixed; must satisfy resolution % 4 == 0
target_cells: PILOT          # min(10000, floor(0.9*converged_capacity_total)), then time rule; floor 2000
ceiling_cells: 10000
floor_cells: 2000
candidate_families: [cubic_strut, octet_truss, bcc_strut, gyroid, schwarz_p, diamond_nodal]
active_families: [cubic_strut, bcc_strut, gyroid, schwarz_p, diamond_nodal]   # DL-4
families: PILOT_SELECTED     # exact included IDs; sym_random_field only on a five-family capacity shortfall
family_cap_cells: 2000
density: {requested: [0.10, 0.60], accepted: [0.09, 0.61], tolerance: 0.01, bin_width: 0.05}
tpms: {periods: 1, modes: [sheet, network, blend_sheet, blend_network],
       sheet_offset_sigma_range: [0.0, 0.5], blend_weight_range: [0.05, 0.95], tie_epsilon: 1.0e-12}
struts: {modes: [axial, hybrid_cbcc, octet, hybrid_octet_axial, bcc, hybrid_bcc_cubic],
         joint_factor: [1.0, 1.6], class_multiplier: [0.7, 1.3]}
attempts_per_slot: 10
total_attempt_cap_multiplier: 10
base_material: {E: 1.0, nu: 0.3}
filters:
  min_feature: {ball: digital_ball_19, eps_open: PILOT_RULE, require_connectivity_after_opening: true}
  connectivity: {solid: 26, void: 6, acceptance_solid: 6, require_pinch_count_zero: true}
  solid_cycle_lattice: Z3
  void_min_rank: 1
near_duplicate: {rule: online_separation, metric: delta_nd_fft_48group_translations,
                 tau: 0.02, density_window: 0.02, property_duplicate: {relative_invariants: 1.0e-3, density: 1.0e-3}}
solver:
  element: hex8
  gauss: 2x2x2
  load_cases: 6
  rel_tol: 1.0e-8
  workers: PILOT
  threads_per_worker: PILOT
  reduction_order: FIXED
  void_contrast_cross_check: {E_void: 1.0e-6, sensitivity: 1.0e-8}
labels:
  sym_tol: 1.0e-6
  lambda_min: 1.0e-6
  cubic_residual_max: 0.02
  cubic_invariant_residual_max: 0.02
  cubic_residual_median_flag: 1.0e-3
  hs_bound: {status: warning, slack: PILOT_CALIBRATED, clamp: [0.01, 0.05]}
  near_tolerance_factor: 10
splits: {fractions: [0.8, 0.1, 0.1], density_bins: 5, hard_fraction: 0.25, unit: cell, ci_replicates: 2000}
conditioning: [log10_E_Hill, relative_density, nu_Hill, log10_zener]  # nu dropped if pilot rule fires
stored_directional: [E100, E111, nu100]
resolution_rule: {fixed: 64, max_projected_wall_hours: 120, require_mod4: true}
capacity_probe: {local_diagnostic_wall_hours_total: 2, start_candidates_per_family: 5000,
                 doublings_to: 40000, saturation_growth: 0.05,
                 tau_sensitivity: [0.01, 0.02, 0.04], dedup_variants: [rot24, group48, delta_nd]}
checkpoint_every_attempts: 50
pilot: {recipes_per_family_density_bin: 100, fea_per_family_resolution: 30,
        capacity_probe_start: 5000, capacity_probe_max_doublings: 3,
        integrated_attempts: 200, duration_workdays: 7, bootstrap_replicates: 10000,
        cross_check_cells: 10, refinement_cells: 20, period_invariance_cells: 10,
        scaling_cells_per_family: 5, ci_replicates: 2000}
release: {data_licence: CC-BY-4.0, code_licence: MIT, copies: 2, reviewers: [teammate, supervisor]}
```

---

## 16. Definition of done

- All gates G1–G12 pass and G11 is published. The only approved numerical deferral is the `k=2` diagnostic (§12.1). Truss scaling remains a mandatory disclosed diagnostic under DL-9.
- Phase 0 converged capacity, `eps_open` and a geometry-only family shortlist are recorded before solver build; `hs_slack`, the ν decision, final family inclusion and target size are frozen at the Phase 2 exit.
- A learning-curve report (25%, 50%, 100% of train) is produced after release; it informs but does not gate.
- Two verified copies on separate storage; `data/golden/` complete, checksummed, read-only.
- The data card states: families kept/dropped (and the `sym_random_field` decision), actual size and **converged** capacity that limited it, resolution, solver and **per-invariant** discretisation error (explicitly mesh convergence, **not** voxelisation error), the voxel-vs-smooth limitation, cubic-residual distribution, rejection counts by reason (with solver rejections by family/bin and `near_tolerance` flags), coverage by family/density including V3-truncated bins, unsupported regions, achieved ν (Hill and directional) and Zener ranges **with 95% CIs**, the ν_s dependence, the property-space leakage report **with CIs**, the lookup baseline results **with CIs**, the effective-diversity statement, the interpolation-only claim boundary, the Diamond-type naming, the L7 warning rate and `hs_slack`, the near-duplicate one-way rejection count, both deviation logs, and every limitation in Section 1.

---

## Appendix A. Review findings and where they are handled (v1 review → v1.1)

| # | Finding | Handled in |
|---|---|---|
| 1 | Period count `k` adds no physics | 5.3, 5.4, 9 (diagnostic), 0 #5 |
| 2 | Low effective dimension; lookup near-unbeatable | 1, 5.3, 7, 13, 16 |
| 3 | Transitive grouping collapses yield | 6.2, 5.4, 9, 10 |
| 4 | V4 "zero removed" rejects strut creases | 6.1, 9 |
| 5 | Kuhn tets break symmetry and over-stiffen | 6.3, 9 |
| 6 | 6-connectivity filters vs welded mesh | 3.1, 6.1, 6.1 (pinch) |
| 7 | No independent label check; weak bound | 9, 6.4 (L7), 11 (G5) |
| 8 | Time projection omitted label/near-dup losses | 9 |
| 9 | Compute step-up risk | 9, 13 |
| 10 | Hill averages vs directional; narrow ν | 1, 4, 8.2, 16 |
| 11 | Unreachable density interval | 0, 2, 6.1, 7, 15 |
| 12 | Density prefilter not lossless | 6.2 |
| 13 | Hash maps/translations unspecified | 3.3 |
| 14 | `diamond` field naming | 0 #1, 5.3 |
| 15 | No evaluation protocol | 7.1, G12 |
| 16 | Laminate multi-material option | 9 |
| 17 | Mesh convergence ≠ voxelisation error | 9, 16 |
| 18 | Solver-rejection bias | 6.3, 16 |
| 19 | Process weight vs timeline | 13, 14 |
| 20 | Trapped-void filter excludes closed cells | 6.1 |

## Appendix B. Historical technical-review findings and where they are handled (v1.1 → v1.2)

This table consolidates the 2026-12 independent review of v1.1, including its 32³ geometry-only
capacity probe (retained ≈30 cubic-strut / ≈310 diamond-nodal / ≈400 gyroid / ≈420 Schwarz-P cells
— far below the 2,000-cell floor and sensitive to probe size and greedy order) and 48³
symmetry/translation checks (Schwarz-P and diamond-nodal ±offset sheets are exact translations;
gyroid ±offset cells are inversion twins; only 3 of 24 origin rotations leave the gyroid grid
invariant). `DATASET_SCOPE.md` itself is the authoritative record of the resulting decisions.

| # | Review finding | Handled in |
|---|---|---|
| B1 | Spec rules probably cannot produce a releasable dataset (strut capacity ~30; TPMS ~400 each; retention depends on probe size/greedy order) | 0 #9, 2, 5.4, 5.5(5), **9.0**, 14 Phase 0, 16 |
| B2 | Exact/mirror twins from ±offset; 24-origin-rotation hash misses them; gyroid needs rotation + translation | 0 #7, 3.3, 5.3, 5.5, 6.2, 9.0 (twin audit), G3/G6 |
| B3 | L7 "solver defect only" claim wrong; 1e-6 slack flags TPMS | 0 #24, 5.5(4), 6.4 (L7), 9.2, G4, 11, 13 |
| B4 | Point contacts weld in FE but carry no continuum stiffness | 0 #21, 3.1, 6.1 (V6), 7.1, G2, 13 |
| B5 | Frobenius norm hides c44 errors | 0 #4, 3.2 (`inv_err`), 4, 6.4 (L5), 9.2, G5, 13 |
| B6 | 5% cross-check tolerance unjustified | 9.2 (void contrast + scaling laws), 0 #7 decision note, 13 |
| B7 | Symmetry benchmark only covers easy cases | 0 #2, 9.2 (gyroid/diamond translated symmetries, `R % 4`), G2 |
| B8 | `eps_open` fixed despite pilot | 0 #27, 6.1 (V4 rule), 9.0, 15, 16 |
| B9 | V3 caps octet density | 5.4, 6.1 (V3), 9.0, G11, 16 |
| B10 | Conditioning scale mismatch | 0 #19, 4, 7, 8.2, 15 |
| B11 | ν nearly uninformative | 0 #25, 1, 4, 9.1, G11, 16 |
| B12 | §7.1 L5 requirement unachievable for generated cells; origin-centred symmetrisation cannot represent gyroid | 0 #23, 7.1 (symmetrisation with translation set), 9.2, G12 |
| B13 | Small test/hard subsets need CIs | 0 #26, 7, 9, 11 (G11), 16 |
| B14 | Threaded tolerances not bit-stable | 5.4, 6.3, 9.2, 10, G5, 13 |
| B15 | Rejected near-dup of later FEA failure not reconsidered | 5.4 (one-way, counted), 6.2, G11, 16 |
| B16 | Greedy family-ID order bias | 5.4 (round-robin, `master_seed + 6`), 6.2, 9.0, G11 |
| B17 | Voxel vs smooth geometry gap understated | 1, 9.2, 16 |
| B18 | ν tied to ν_s = 0.3 | 0 #8, 1, 3.2, 4, 16 |
| B19 | ~1-week effort estimate optimistic | 12 (DL-1 revised, DL-2), 13 |
| B20 | Low variety / lookup wins / no novelty claims | 1, 5.1 (variety expansions), 7, 13, 16 |
| B21 | Right-size the process | 12.1, 0 #27, 11 |
