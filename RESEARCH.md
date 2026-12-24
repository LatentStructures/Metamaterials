# Research Master Plan

> **HYPOTHESES ONLY — not evidence, not current status.**
> This file records the post-baseline research direction. Measured results live in
> [`PROJECT.md`](PROJECT.md) §8 and [`outputs/README.md`](outputs/README.md); binding scope is
> [`ROADMAP.md`](ROADMAP.md). The robustness method described here remains a hypothesis until a
> matched-budget experiment supports it. See [`docs/README.md`](docs/README.md) and [`PROGRESS.md`](PROGRESS.md) for the current dataset work.

**Tolerance-Robust, Feasibility-Aware Inverse Design of Periodic Mechanical Metamaterials**

| Field | Value |
|---|---|
| **Status** | Proposed post-baseline research plan. Planning and review only. |
| **Version** | 1.2, 2026-10-28. |
| **Evidence and literature cut-off** | 2026-10-25. |
| **Baseline authority** | [`BASELINE.md`](BASELINE.md) is the active baseline execution plan; [`ROADMAP.md`](ROADMAP.md) defines baseline scope and acceptance. |
| **Current blocker** | The baseline construction pilot, `data/golden/` release, clean training matrix, and lock-in gates are not complete. |
| **Decision requested now** | Approve the research direction **for investigation**, not for execution. |
| **Working rule** | No claim in this document is a result or a novelty claim until the named experiment and literature audit support it. |

> **Scope.** This is the single working research document. It does **not** override `BASELINE.md`, `ROADMAP.md`, `PROJECT.md`, or `docs/PROJECT_REFERENCE.md` §8.7, and it does not reopen any baseline decision. Where project documents conflict, the resolution is recorded in Section 2.4.

---

## 0. How to read this document

### 0.1 One-page summary

1. **The baseline comes first.** The clean rebuild in `BASELINE.md` owns the construction-library pilot, the production resolution, the single `data/golden/` release, the fresh physics-on/off training matrix, strict evaluation, and baseline lock-in. The research track starts only after that handoff, including the human lock-in gates.
2. **The current results are historical evidence, not the research control.** V1 and V1f are single-seed legacy controls. They establish the direction of the physics-loss ablation and the low-density failure pattern. They are **not** candidates for `data/golden/` and must not be used as the research control or as training data for the clean baseline.
3. **One primary research question.** At matched candidate-generation and FEA budgets, does adding calibrated geometric-feasibility and tolerance-robust selection to conditional diffusion increase the rate of designs that meet target tolerances after perturbation, without an unacceptable loss in nominal accuracy or diversity?
4. **The minimum publishable unit is the selection benchmark**, not a new architecture. It can be run around the frozen baseline generator and is falsifiable on its own. Learned guidance, uncertainty surrogates, and directional conditioning are optional, gated extensions.
5. **Claims are earned in order.** Baseline working → best-of-N benefit at counted cost → geometric-feasibility benefit → tolerance-robustness benefit → learned-guidance benefit → physical/manufacturing claim. No level may be skipped, and no level is claimed without replication.

### 0.2 Authority hierarchy

| Priority | Document | What it owns | Relationship to this plan |
|---:|---|---|---|
| 1 | [`BASELINE.md`](BASELINE.md) | Active baseline execution: pilot, freeze, single `data/golden/` release, fresh training matrix, strict evaluation, lock-in, export qualification | **Binding.** This plan inherits its frozen decisions and never amends them. |
| 2 | [`ROADMAP.md`](ROADMAP.md) | Baseline scope tags, acceptance criteria, lock-in checklist, research-track bridge | **Binding for scope.** This plan is a *Research track* item and is not baseline work. |
| 3 | [`PROJECT.md`](PROJECT.md) Section 8 | Current results, caveats, and limitations of the legacy pipeline | **Evidence only.** Its Section 7 "locked" legacy decisions are superseded by `BASELINE.md` for the clean rebuild. |
| 4 | [legacy evidence appendix](docs/PROJECT_REFERENCE.md#87-legacy-evidence-appendix) | Detailed audits, failure analysis, historical implementation notes | **Evidence only.** Legacy mechanisms are not transferred to the corrected proxy or the clean baseline. |
| 5 | `CONSTRUCTION_STUDY.md` (historical, absent) | Supplemental construction-pilot worksheet | **Supplemental.** `BASELINE.md` is canonical; its older `data/v2_clean/` path and metadata-only family statement are superseded. |
| 6 | **This document** | Post-baseline research question, protocol, gates, and claims | **Governs research choices only**, within priorities 1–5. |

### 0.3 Current state (what is actually true today)

| Item | State | Consequence for this plan |
|---|---|---|
| `data/golden/` | **Absent.** | No research experiment may use it yet. Do not fabricate a substitute. |
| `configs/dataset.yaml` | **Provisional**: 3 control families, `resolution: 32`, 800 cells/family, legacy paths. | The library, resolution, count, and paths are **not frozen**. |
| Construction pilot | Not complete. | Family list and feasible density ranges are open. |
| Clean physics-on/off matrix | Not run. | There is no frozen research control checkpoint. |
| Baseline lock-in human gates | Open: clean-checkout reproduction by all four members; supervisor sign-off. | Research execution is blocked until these close. |
| Deadline | Not confirmed. | All schedules below are planning ranges, not commitments. |
| `data/golden/` family conditioning | Required by `BASELINE.md`, but the current loader exposes family only as metadata. | This is a **baseline implementation gap** to close before freeze, not a research assumption. |

### 0.4 Execution boundary

`BASELINE.md` defines the current stage as **planning and design qualification only**: no golden dataset generation and no server jobs. The research track inherits that boundary. During the current stage, permitted research work is limited to:

- literature and prior-work analysis;
- protocol drafting and review;
- paper walk-throughs, analytic checks, and fixture design;
- read-only inspection of existing artifacts.

Not permitted: generating `data/golden/`, launching training or FEA campaigns, creating a parallel research dataset, or claiming results.

---

## 1. Research direction

### 1.1 Working title

**Tolerance-Robust, Feasibility-Aware Inverse Design of Periodic Mechanical Metamaterials with Conditional Diffusion and FEA-Verified Selection**

### 1.2 Practical problem

Given a feasible target for effective elastic response and relative density, produce several distinct periodic unit cells that:

1. meet the target under the project's periodic homogenization protocol;
2. meet explicit geometric acceptance criteria; and
3. remain acceptable when geometry is perturbed within a stated tolerance model;

and report the computation required per successful design.

The baseline output is a binary periodic unit cell at the single production resolution selected by the pilot. Its conditioning is `[E, relative_density, nu]` plus a categorical construction ID, with an `any` mode, as specified by `BASELINE.md`; the categorical family input is a **baseline implementation gap to close before freeze**, not an existing capability. The authoritative response is the retained full stiffness tensor `C6`; `[E, nu]` are documented Hill-derived scalar summaries. The exact family set, resolution, solver/error budget, data support, and model checkpoint are those frozen by `BASELINE.md` and `data/golden/`.

**Language discipline.** Until a material, process, tolerance distribution, and physical fabrication/measurement study are specified, this plan uses **geometric feasibility** and **tolerance robustness under a stated perturbation model**. It does not claim "manufacturability", "printability", or physical performance.

### 1.3 Central question

> At equal candidate-generation and FEA budgets, does adding calibrated geometric-feasibility and tolerance-robust selection to conditional diffusion increase the rate of designs that meet target tolerances after perturbation, without an unacceptable loss in nominal accuracy or diversity?

### 1.4 Falsifiable hypotheses

| ID | Hypothesis | Falsified when |
|---|---|---|
| **H1a** | A candidate pool with geometric-feasibility screening beats nominal best-of-N on robust success at matched budget. | Feasibility-only selection (C) does not beat nominal best-of-N (B). |
| **H1b** | Tolerance-aware ranking adds value beyond feasibility-only screening. | Tolerance-aware selection (D) does not beat feasibility-only (C). |
| **H1c** | The combined diverse Pareto selector (E) beats both B and C, with no pre-registered unacceptable loss in nominal accuracy or diversity. | E fails either comparison or breaches a non-inferiority margin. |
| **H2** | Any gain is not merely due to drawing more candidates or running more FEA. | The gain disappears under matched candidate/FEA budgets. This is a **null result**, not evidence for the method. |
| **H3** *(optional)* | Calibrated learned guidance reduces FEA calls per verified robust success, or increases robust success at equal high-fidelity FEA budget, without reducing final validity. | Guidance fails at equal FEA budget or its uncertainty is not calibrated under family/density shift. |

The primary comparison is **E versus B and E versus C**. H1b isolates the tolerance component; H1a isolates the feasibility component. Reporting only E versus B would not establish that the tolerance model, rather than ordinary filtering, produced the gain.

### 1.5 Scope and definitions

| Term | Definition used in this plan |
|---|---|
| **Target** | A feasible `(E, rho*, nu)` triple plus a requested construction ID or `any`. Scalar targets are valid only for constructions that meet the frozen cubic-symmetry criterion. |
| **Candidate** | A binary periodic voxel cell at the production resolution, generated by the frozen baseline model with recorded seed and initial noise. |
| **Geometric feasibility** | Passing the frozen checks: periodic connectivity in the infinite tiling, minimum feature/thickness in physical unit-cell units, finite contact area, periodic-face compatibility, and mesh/FEA eligibility. Each check and failure reason is recorded separately. "One connected component" alone is **not** sufficient. |
| **Tolerance model** | A frozen, documented family of periodic geometric perturbations, with magnitudes stated in physical unit-cell length `L`. It represents controlled geometric uncertainty, not a calibrated manufacturing defect distribution. |
| **Robust success** | For a target, the selected design passes all frozen geometric criteria **and** remains within pre-declared property tolerances for at least a pre-declared fraction `q` of perturbation realizations. |
| **Matched budget** | The same number of candidate draws and the same number of high-fidelity FEA solves per target across compared arms, counting nominal and perturbed solves. Surrogate screening cost is reported separately. |
| **Nominal accuracy** | Target error before perturbation, measured against FEA-verified properties. |
| **Diversity** | Distinctness among selected designs: exact-unique fraction, pairwise voxel/SDF distance, duplicate-to-training rate, and property-space spread. |

**Intended use and exclusions** (from `BASELINE.md` Section 7.1). The system generates periodic, cubic-symmetry unit-cell geometries for target effective elastic summaries under a specified linear-elastic base material and periodic homogenization setup. Fatigue, plasticity, buckling, impact, thermal response, process-induced defects, and real-world printability are excluded unless separately studied. Scalar conditioning is valid only for constructions that meet the frozen cubic-symmetry criterion; it does not support arbitrary anisotropic design.

---

## 2. Baseline alignment contract

### 2.1 What the research track inherits and must not change

These are frozen by `BASELINE.md` before the research track starts. The research track consumes them; it does not renegotiate them.

| Inherited item | Source | Research use |
|---|---|---|
| Selected construction library, stable family IDs, named per-family parameters | `BASELINE.md` Section 3; construction pilot | Conditioning, stratification, per-family reporting |
| Single production voxel resolution | `BASELINE.md` resolution pilot | Candidate representation and perturbation grid |
| Periodic rasterization and tiling convention | `ROADMAP.md` Section 3.2; `src/geometry/voxelize.py` | Perturbation generator must preserve it |
| Base-material law and constants | `BASELINE.md` Section 7.2; `configs/dataset.yaml` at freeze | FEA labels for nominal and perturbed cells |
| Periodic FEA solver, tolerances, mesh/refinement policy, error budget | `BASELINE.md` Section 3, Section 7.2 | Final authority for every reported candidate |
| `C6` authoritative label; Hill-derived `E`, `nu`; cubic-symmetry residual budget | `BASELINE.md` Section 1; `src/fea/property_extraction.py` | Property targets, tolerances, and verification |
| Conditioning order `["E", "relative_density", "nu"]` | `BASELINE.md`; `src/config.py` | Locked invariant |
| Categorical construction ID plus `any` mode | `BASELINE.md` Section 3, Section 5 | Family-conditioned and mixed-family arms |
| Exact-hash and near-duplicate grouping; grouped stratified splits; sealed test | `BASELINE.md` Section 4, Section 7.2 | No leakage; no test tuning |
| Selected physics-on/off arm and checkpoint | `BASELINE.md` Section 5; decision rule Section 8 | Frozen research control |
| Baseline acceptance metrics and denominators | `ROADMAP.md` Section 7.1; `BASELINE.md` Section 8 | Non-inferiority reference |
| STL/3MF export contract and object declaration | `BASELINE.md` Section 7.4 | Final artifact qualification |

**Baseline acceptance benchmarks** (`ROADMAP.md` Section 7.1): structural validity ≥80% as a starting benchmark and ≥90% for lock-in; mean relative property error ≤15% on validity-passing samples; R² ≥0.85 on FEA-verified reconstruction; generation time reported but not gated; physics-loss ablation documented even if the effect is small. The current corrected arms do **not** uniformly meet these criteria (see Section 3.1 row 13), so the research control inherits both the benchmark and its open caveats.

**Architecture clarification.** The baseline architecture is the 3D conditional U-Net/DDPM with FiLM conditioning and bottleneck self-attention (`ROADMAP.md` Section 4.2, `BASELINE.md` Section 5). The clean-baseline matrix selects the **physics-on/off arm and checkpoint**, not a new architecture. The research track must not present an architecture change as a baseline result.

### 2.2 What the research track owns

| Research-owned decision | Must be frozen before the principal test | Default if unresolved |
|---|---|---|
| Target property tolerances and scaling | Per property and per target region | No robust-success claim; report sensitivity only |
| Geometric-feasibility thresholds in physical units | Every check, threshold, and reason code | Report pass/fail descriptively; no feasibility claim |
| Perturbation family, magnitude grid, and count | Distribution, range, periodicity, and validation on tiled cells | Label the work a **sensitivity study**, not robustness |
| Robust-success definition `q` | Required fraction of perturbation realizations | Report the full curve; do not pick `q` post hoc |
| Candidate pool size `N` and FEA budget `K` | Per arm and per target | No matched-budget claim |
| Selector form and tie-breaking | Pareto/lexicographic/scalarized; validation-only thresholds | Use a simple pre-declared rule and label it exploratory |
| Statistical comparison | Primary endpoint, paired test, CI method, multiplicity policy | No confirmatory claim |
| Optional surrogate and guidance | Calibration targets, FEA-call accounting, stop rules | Drop the extension |

### 2.3 Explicit non-goals

Do **not** do any of the following in this research track without a separately reviewed scope change:

- generate a second "research" dataset, a `data/v2_clean/`, or a sequential golden release;
- change the production resolution, family library, voxel convention, base material, or solver settings chosen by the baseline;
- change the diffusion architecture or add a training-time physics term as the primary intervention;
- condition on the full `C6` tensor or directional/anisotropic targets;
- implement SDF, neural-operator, latent-diffusion, or diffusion-transformer replacements;
- claim printability, manufacturing robustness, or physical accuracy;
- tune any threshold, checkpoint, or method on the sealed test set;
- use V1/V1f checkpoints as the research control;
- present best-of-N, filtering, connectivity penalties, uncertainty estimates, or tolerance-aware topology optimization as novel by themselves.

### 2.4 Resolved conflicts across project documents

These are the concrete misalignments across the project documents. The resolution column is authoritative for this plan.

| Topic | Conflicting statement | Resolution in this plan |
|---|---|---|
| Active baseline plan | `ROADMAP.md` Section 0 records that `BASELINE.md` supersedes the earlier fixed 32³ and three-family restrictions | **`BASELINE.md` is the active execution plan.** `ROADMAP.md` remains binding for scope and acceptance. |
| Resolution | `PROJECT.md` Section 7 lists 32³ as locked; `configs/dataset.yaml` still says 32 | **Pilot-selected** (32/48/64 are comparison points, not a mandate). `PROJECT.md` Section 7 describes the legacy baseline and is superseded for the clean rebuild. |
| Family library | `PROJECT.md` Section 7 says exactly three families; `CONSTRUCTION_STUDY.md` says family is metadata only | **Pilot-selected library.** `BASELINE.md` Section 3/Section 5 requires explicit family metadata **and** an optional categorical family condition with `any`; the supplemental worksheet's metadata-only line is superseded. |
| Dataset for research | `PROJECT.md` Section 8 recommends V1f as a candidate replacement baseline | **V1 and V1f are historical evidence only.** `BASELINE.md` Section 2 forbids `data/v1f/` as the final base; `ROADMAP.md` Section 7.3 says they are not candidates for the golden dataset. The clean baseline supplies the research control. |
| Dataset path | `CONSTRUCTION_STUDY.md` refers to `data/v2_clean/` | **`data/golden/` only.** One release, audited in place, read-only, checksummed. |
| Deduplication | Deduplication and reweighting can look like research work | **Baseline-owned.** `BASELINE.md` Section 4 mandates global exact-hash deduplication and family-specific feasible ranges. The research track must not regenerate the dataset; residual near-duplicate or weighting questions become a baseline change request. |
| Physics loss | A connectivity penalty "has not shown a benefit" | **Single-seed direction, not a general verdict.** The corrected-proxy λ₁=0 control led on validity in both pipelines and both target sets. Keep physics-on/off as an empirical ablation; do not re-tune it as the default research intervention. |
| Research start | Starting from "the existing model" | **Begins from the frozen clean-baseline control.** Legacy checkpoints are not reusable (`BASELINE.md` Section 2). |
| Effort units | Planning effort has been expressed in both days and weeks | **Days only for pre-work/quick wins; weeks for the gated study.** All values are planning ranges. |
| Novelty menu | Five candidate directions were considered; one became the gated study | **One primary study** (tolerance-robust, feasibility-aware selection) plus explicitly gated extensions. |
| "Manufacturable" | `PROJECT.md` uses the word for filter-passing designs | **No manufacturing claim.** Use "geometric feasibility" unless a process and experimental calibration exist (`BASELINE.md` Section 7.5). |

---

## 3. Evidence base

All numbers below are copied from the current evidence documents and artifacts. They describe the **legacy V1/V1f pipeline**, not `data/golden/`.

### 3.1 Measured findings

| # | Finding | Measured value | Source | Strength and limits |
|---:|---|---|---|---|
| 1 | The corrected-proxy λ₁=0 control led on validity | V1: 94.0% (off) vs 88.0% (on) held-out; 98.1% (off) vs 95.4% (on) off-manifold. V1f: 94.0% (off) vs 90.0% (on) held-out; 96.3% (off) vs 95.4% (on) off-manifold | `outputs/final_acceptance*/summary.json`; `PROJECT.md` Section 8.1 | Consistent across 2 pipelines × 2 target sets; **single seed** per arm. |
| 2 | The λ₁=0 control also led on most property metrics | Lower E and ν error / higher R² in all 8 E/ν property × dataset × target-set cells; including density it wins 10 of 12 (density loses V1 off-manifold and V1f held-out) | `outputs/final_acceptance*/summary.json`, recomputed | Single seed; property metrics computed on valid samples only. |
| 3 | The legacy gradient mechanism does **not** transfer to the corrected proxy | Corrected max pre-clip gradient: 37.2 (V1 on), 23.2 (V1f on) vs 5.91 / 6.04 (off). Legacy peak was 4,229 | `PROJECT.md` Section 8.1; `docs/PROJECT_REFERENCE.md` §8.7 (legacy proxy) | The *outcome* reproduces; the legacy "adversarial clipped updates" explanation belongs to the legacy zero-padded proxy. |
| 4 | Low density is the dominant validity axis in the historical pipeline | Legacy pooled physics-on (n=698): ρ<0.15 → 89.3% fail; 0.15–0.25 → 14.3%; 0.25–0.40 → 2.0%; 0.40–0.55 → 0.4%; >0.55 → 0%. ρ<0.25 is 21.1% of samples but carries 85.7% of failures; above ρ=0.25, validity is 98.7% (544/551) | `docs/PROJECT_REFERENCE.md` §8.7 (density bins) | Pooled legacy sets; the corrected runs repeat the pattern (ρ≥0.25 is 100% on held-out, 97–99% off-manifold). |
| 5 | Thin walls were the dominant historical failure reason | 93%+ of legacy failures were `min_wall_thickness`; rare connectivity failures sat at ρ=0.18–0.455; no overhang failures | `docs/PROJECT_REFERENCE.md` §8.7 (failure reasons) | Legacy V1 failure taxonomy. |
| 6 | The corrected dataset shifted the failure mode | V1 physics-on held-out: `min_wall` 5 + `connectivity` 1. V1f physics-on held-out: `connectivity` 5 + `min_wall` 0. Physics-off moved similarly (V1: `min_wall` 3 → V1f: `connectivity` 3) | `PROJECT.md` Section 8.1 | Thin walls are **not** the only failure mode after dataset correction. Do not design the research around one reason code. |
| 7 | Row count overstates geometric diversity | V1: 1,023 unique grids / 2,400 rows; family split octet 140, gyroid 368, cubic 515 (each out of 800 rows), largest duplicate group 54. V1f: 935 / 2,400; family split octet 134, gyroid 286, cubic 515 (each out of 800 rows), largest group 10. Octet is worst in both | `PROJECT.md` Section 8.1; `docs/PROJECT_REFERENCE.md` §8.7 (duplicates); `data/manifest.parquet`; `data/v1f/manifest.parquet` | Duplicate groups never cross splits; duplicates carry bitwise-identical labels, so they act as implicit loss weights, not label noise. |
| 8 | The legacy effective training set is much smaller than its row count | 658 unique grids of 1,920 train rows in V1 | `docs/PROJECT_REFERENCE.md` §8.7 (duplicates) | Historical; the golden dataset must be unique by construction. |
| 9 | TPMS and network families have hard voxel-scale density floors | Gyroid 2-voxel sheet: analytic ρ=0.2215, measured failure maximum 0.2217; 100% failure below 0.20, 0% at ρ≥0.24 (0/559); 175 rows guaranteed invalid. Octet: 100% failure below ρ=0.14, 0% from ρ=0.15; floor ≈0.15 | `docs/PROJECT_REFERENCE.md` §8.7 (density floors) | Specific to the legacy 32³ rasterization and filter. The golden pilot must re-measure at the selected resolution. |
| 10 | Dataset correction is a trade-off, not a strict improvement | V1f vs V1, 50 held-out physics-on: validity 90.0% vs 88.0%; E R² 0.989 vs 0.961; ν R² **0.564 vs 0.765**. Physics-off arms are nearly unchanged | `PROJECT.md` Section 8.1 | Single seed; the ν regression is a hypothesis about the physics-on × corrected-dataset combination, not a mechanism. |
| 11 | Multi-draw intervals overlap | V1f, 108 targets × 5 draws: physics-on 95.6% (516/540), target-level 95% CI [93.5%, 97.6%]; physics-off 96.5% (521/540), [94.0%, 98.9%] | `outputs/final_acceptance_v1f/errorbar_k5/summary.md` | Single seed; no between-seed variance. Do not pool with the legacy pre-fix interval. |
| 12 | FEA is the dominant cost and a shared-resource hazard | Six full-resolution solves: 12.1–29.3 s each; assembly + condensation ≈0.20 s; six CG solves dominate at 289–636 iterations. Historical full-dataset mean 85.5 s/cell (p95 126, max 170). Filter-before-FEA: 8 solves in 35.6 s vs 12 solves in 89.4 s (60.2% reduction for that one mix) | `outputs/fea_profile.json`; `outputs/filter_timing/`; `docs/PROJECT_REFERENCE.md` §8.7 (profiling) | Historical hardware/settings. Do not generalize the 60.2% number. Each evaluation spawns 8 PETSc workers; overlapping runs abort. |
| 13 | The baseline acceptance is not a clean pass | V1f physics-on: 90.0% validity but held-out ν R² 0.564. Physics-off: 94.0% validity, R² 0.996/0.999/0.934. Off-manifold E R² is below 0.85 in every corrected arm, while E error passes (≤16.2%) | `PROJECT.md` Section 8.4; `ROADMAP.md` Section 7.2 | Lock-in items 1–5 are machine-verified; human gates remain open. Do not describe the physics-on arm as a clean acceptance. |
| 14 | Dataset and solver integrity checks are strong | 2,400/2,400 row-level match; labels re-derived from `C6` to median relative difference 2.68e-8; solid fraction vs ρ to 8.6e-9; all tensors symmetric and SPD; 6-cell FEA re-run reproduces stored tensors to ~1e-8; three analytical benchmarks within 6.3e-7 | `PROJECT.md` Section 8.3; `data/validation_table.parquet` | Applies to V1. The golden release must repeat equivalent audits. |

### 3.2 What the evidence does not establish

The following are **not** supported by the current evidence and must not be written as findings:

- that seed-to-seed variance is small, or that the physics-off direction will hold on `data/golden/`;
- that the physics loss is useless in general, rather than at Option B, λ₁=0.05, one seed, and the legacy dataset;
- that V1f's ν regression is caused by the dataset correction rather than by the physics-on interaction;
- that 32³ is the correct production resolution;
- that the current three families are the right library;
- that best-of-N selection improves outcomes at counted cost;
- that geometric-feasibility or tolerance-robust selection improves robust success;
- that uncertainty estimates are calibrated off-manifold;
- that any design is printable or physically validated;
- that the off-manifold E R² gap is model error rather than target-spread dominated.

### 3.3 Implications for the research design

1. **Do not build the research control from V1/V1f.** The clean baseline must supply it.
2. **Stratify by density and family, and report per-target results.** Pooled validity hides the low-density corner.
3. **Treat feasibility as more than connectivity.** The corrected dataset shows fragmentation as a distinct failure mode, while the legacy data shows thin walls. A single check is not a feasibility theory.
4. **Count FEA explicitly.** Every candidate, perturbation, and re-check is budget. Selection gains are meaningless without the cost ledger.
5. **Pre-register non-inferiority margins.** A robust-success gain that destroys nominal accuracy or diversity is not a win.
6. **Replicate before claiming.** Seed and target are both variance components.

---

## 4. Novelty boundary and literature position

### 4.1 Closest work (reading leads, not a completed audit)

| Work (reading lead) | Overlap with this project | What it does not establish here |
|---|---|---|
| **GLU3D** — Jadhav et al., *Advanced Functional Materials*, 2024. 3D conditional DDPM for lattice structures, stiffness-matrix conditioning, implicit TPMS structures, filtering, fabricated examples. | 3D conditional diffusion; filtering; stiffness-conditioned design. | Does not provide the tolerance-aware selection study, the periodic 3D linear-elastic matched-FEA-budget protocol, or the specific geometric-feasibility formulation. |
| **DiffuMeta / Zheng et al.** — *Nature Machine Intelligence*, 2026. Diffusion transformers for shell structures; multiple linear/nonlinear objectives; fabricated validation. | Multi-objective conditional design; experimental validation. | Not a periodic voxel tolerance-robustness study; not a matched-FEA-budget selection comparison. |
| **Physics-guided diffusion** — Xie et al., *npj Computational Materials*, 2026. Differentiable physics guidance in reverse diffusion for 2D disordered foams. | Physics-guided sampling. | 2D disordered foam, not 3D periodic elasticity. Transfer to this system is an open question and is an **optional** extension, not the primary contribution. |
| **Curved metamaterial geometric AI** — *npj Metamaterials*, 2025. Compact geometric latent-space design. | Generative inverse design of metamaterial geometry. | Not a tolerance-robust selection protocol for periodic 3D voxel cells. |
| **Robust topology optimization under geometric/material uncertainty** — reading lead, 2021–2022. Robust microstructure optimization under uncertainty. **Citation metadata unverified; re-identify in WP1.** | Robustness under uncertainty; explicit perturbation thinking. | Predates the generative approach; does not answer whether conditional diffusion plus tolerance-aware candidate selection beats nominal best-of-N at equal FEA budget. |
| **Voigt–Reuss Net**, 2026; **MetaFO**, *npj Computational Materials*, 2025. Uncertainty-aware inverse design. | Uncertainty quantification in inverse design. | Do not establish calibrated tolerance-robust selection for this periodic 3D elasticity setting, nor the FEA-budget advantage. |
| **DiffMat** — Wang et al., *CMAME*, 2024. Data-driven inverse design of energy-absorbing metamaterials with a diffusion model. | Diffusion-based inverse design. | Different objective (energy absorption), representation, and evaluation protocol. |

### 4.1.1 3D dataset precedents (consolidated from the retired 2026-10-29 dataset proposal)

Three-dimensional data alone is not a novelty claim. Public 3D precedents include METASET (3,000 isosurface unit cells from 30 level-set families with effective elastic tensors), UniMate (500 topologies × 3 densities, expanded to 15,000 by rotations), DiffuMeta (23,534 shell topologies with nonlinear compression and 6×6 stiffness tensors plus experimental checks), Voigt–Reuss Net (~1.18M stochastic microstructure/material combinations with full tensors and fixed splits), MetaGen/MetaDB/MetaBench (>150k parameterized designs with geometry, simulated properties and benchmarks), and 3D conditional diffusion datasets (200 voxel designs expanded to 5,000 by topological augmentation). Those precedents credit extensive provenance and checks in several cases; they rule out novelty claims based on dimensionality, sample count, full tensors, or augmentation alone. Any dataset claim must instead identify a measured gap and a feature of the released artifact that closes it:

| Published precedent | Documented fact or limitation | Requirement for our dataset |
|---|---|---|
| UniMate | 500 base topologies × 3 densities expanded to 15,000 by rotations. | Report base topology count separately from density variants and symmetry transforms; group all variants of one base topology in held-out tests. |
| 3D-CDM | 200 original voxel designs expanded to 5,000 by topological perturbation; property predictor used to assess generated designs. | Label generated/augmented versus directly simulated data; never count augmentation as independent FEA evidence; re-run the authoritative solver on benchmark candidates and report all-draw results. |
| DiffuMeta | 23,534 shell topologies, 11-point nonlinear compression, 6×6 tensors, selected experimental checks. | Do not claim novelty from full tensors or physical validation alone; state the different design space and tasks. |
| MetaGen / MetaDB | Geometry/property database plus benchmarks; paper notes a constrained geometry backend and recommends uncertainty estimates and stronger checks. | Demonstrate a concrete, measured improvement in solver credibility, geometry support, leakage-resistant generalization, per-sample uncertainty/quality evidence, or another gap. |
| Voigt–Reuss Net | Large 3D stochastic-microstructure dataset with full tensors and fixed splits. | Distinguish periodic architected-cell design space from generic stochastic microstructures; compare on tasks and geometry support, not row count. |

### 4.2 Defensible gap to test

The opportunity is **not** the diffusion backbone, a 3D U-Net, FEA in a design loop, connectivity penalties, filtering, best-of-N, full-tensor conditioning, uncertainty estimates, or tolerance-aware topology optimization in general. Those are established or insufficient alone.

The specific opportunity is a **carefully controlled, periodic 3D linear-elastic study** that quantifies the value and cost of tolerance-aware feasibility selection/guidance using:

1. a specified and validated geometric perturbation model;
2. hard geometric checks beyond connectivity;
3. full periodic-FEA verification of nominal and perturbed cells;
4. matched candidate and FEA budgets; and
5. target-level uncertainty with replication.

The contribution may ultimately be a method, an evaluation protocol/data release, or a negative result. That is decided by the experiment, not by this document.

### 4.3 Do not claim as novel by itself

- conditional diffusion for inverse design;
- a 3D U-Net or diffusion transformer;
- FEA in a design loop;
- a connectivity penalty or physics-informed loss;
- manufacturability/feasibility filtering;
- best-of-N sampling;
- full-tensor or multi-property conditioning;
- uncertainty estimates or active learning;
- tolerance-aware topology optimization in general;
- a dataset of periodic unit cells.

### 4.4 Required prior-work audit

Before any submission claim, complete a dated prior-work matrix. For each closest work, record:

- problem setting and dimensionality;
- representation (voxel, SDF, mesh, latent);
- conditioning/targets;
- uncertainty or perturbation model;
- selection or guidance mechanism;
- FEA/simulation budget and verification;
- fabrication/experimental validation;
- reported metrics and denominators;
- code/data availability;
- overlap with this project;
- precise remaining gap.

Read methods and supplements, not abstracts. Citation metadata in Appendix B must be re-verified against publisher records. The audit and its claim boundaries require supervisor/project-team sign-off (Gate R0).

---

## 5. Proposed system

The research system adds a **reliability-aware proposal and verification layer** around the frozen baseline generator. The generator is not retrained in the primary study.

### 5.1 Pipeline

```
Target intake
  └─ support label: in-support / boundary / extrapolative; satisfiable / unsatisfiable
       └─ conditional proposal: N candidates, recorded seeds and noise
            └─ geometric feasibility: separate checks + reason codes
                 └─ tolerance model: frozen periodic perturbations, magnitudes in L
                      └─ robust assessment: nominal FEA + perturbed FEA on a fixed subset
                           └─ selection: target error, feasibility, robust success, diversity
                                └─ final verification: high-fidelity periodic FEA
                                     └─ export/report only complete candidates
```

### 5.2 Component specifications

| # | Component | Input | Output | Frozen before test | Failure modes to record |
|---:|---|---|---|---|---|
| 1 | **Target feasibility check** | Target triple, requested family/`any`, train-only support statistics, physical feasibility | Label: in-support / boundary / extrapolative; satisfiable / unsatisfiable | Support definition and bin edges | Physically unreachable targets must be labeled, not silently counted as model failures |
| 2 | **Conditional proposal** | Frozen checkpoint, target, family/`any`, seed, initial noise | Candidate pool of `N` cells with provenance | `N`, sampler settings, seeds | Duplicate draws; family imbalance; sampler instability |
| 3 | **Geometric feasibility** | Binary periodic cell, physical `L`, thresholds | Pass/fail per check + reason codes | Every threshold and reason code | Connectivity-only pass with zero contact area; resolution-limited thickness; mesh failure |
| 4 | **Tolerance model** | Binary cell (or documented SDF reconstruction), frozen perturbation family | Perturbed periodic cells with magnitudes in `L` | Distribution, range, count, periodicity rule | Sub-voxel magnitudes that the representation cannot resolve; perturbation that breaks periodicity or changes the base material |
| 5 | **Robust assessment** | Nominal and perturbed cells, FEA budget `K` | Nominal properties, perturbation success, property sensitivity | `K`, subset rule, convergence checks | Solver contention; non-convergence; tensor asymmetry/non-SPD |
| 6 | **Selection** | Candidate features: target error, feasibility, robust success, diversity | Selected set per target | Selector form, thresholds, tie-break, diversity weight | Threshold overfit; diversity collapse; near-copy selection |
| 7 | **Final verification** | Selected nominal and perturbed cells | High-fidelity `C6`, checks, report | Solver/error budget | Reporting a candidate whose checks or solve are incomplete |

### 5.3 Target-support and satisfiability discipline

- Use **train-only** support analysis plus physical feasibility to label targets. Never fit support labels on test outcomes.
- Distinguish **interpolative**, **boundary**, and **extrapolative** targets. Report per-region results.
- Some targets cannot be satisfied by any valid geometry. Report the **full-target-set** number as the acceptance input and the **satisfiable-subset** number alongside as disclosure. Never substitute one for the other.
- Declare any research-specific target subset before test use. It may not influence checkpoint, threshold, or method selection.

### 5.4 Tolerance model

The perturbation model is a research artifact in its own right.

- Construct perturbations that are **periodic by construction** and validate them on tiled cells.
- Use a frozen family such as bounded erosion/dilation, local correlated surface offsets, or feature-thickness changes. State the mathematical definition and the physical length scale.
- Express magnitudes in **physical unit-cell length `L`**, not voxel counts alone. Record the representable magnitude at the production resolution; if quantization cannot resolve a proposed tolerance, say so and do not claim it.
- For model-generated binary cells there may be no underlying continuous field. In that case, perturbations operate on the binary representation or a documented SDF reconstruction, and the achievable tolerance is quantized by the production grid. Do not claim sub-voxel robustness that the representation cannot express.
- Confirm the perturbation does not silently alter the base material, the solver assumptions, or the periodic boundary treatment.
- In the absence of a calibrated process, describe the result as **tolerance robustness under a stated perturbation model**, not manufacturing robustness. Gate R0 may downgrade the study to a sensitivity analysis if the model cannot be justified.

### 5.5 Optional gated extension: learned guidance

Only after Gate R2 shows a replicated selection advantage:

1. Train a forward ensemble on **train-only groups** to predict `C6`/derived properties and geometric-feasibility outcomes.
2. Calibrate uncertainty per family, density, and target region; test out-of-distribution calibration explicitly.
3. Compare post-hoc selection with guided diffusion or a small latent-space refinement at **equal high-fidelity FEA budget**.
4. Report surrogate-only results for diagnosis, never as final truth.
5. Stop if gradients are unstable, uncertainty is uncalibrated, or FEA-call savings per verified success are absent.

### 5.6 Data and label interface

Use the frozen `data/golden/` contract:

- full homogenized `C6` is authoritative;
- `[E, rho*, nu]` are documented Hill-derived scalar labels;
- construction ID is a separate categorical input;
- retain named geometry parameters, construction provenance, exact hash, near-duplicate group, validity, and convergence/refinement metadata.

Do not redesign or regenerate the baseline dataset. Direct `C6` conditioning or directional/anisotropic goals are a separate future scope requiring their own target-feasibility definition and reviewed data contract.

### 5.7 Operational constraints

- **One FEA evaluation at a time.** Each evaluation spawns heavy PETSc workers; overlapping runs abort.
- **Resumable evaluation.** Persist state per candidate/perturbation; never restart an entire campaign for one failure.
- **Hash everything.** Geometry, perturbation seed, config, checkpoint, environment, and output.
- **Filter before FEA where valid**, but report the actual time saved; the legacy 60.2% figure is one mix, not a general claim.
- **Log actual counts.** Candidate draws, nominal FEA calls, perturbed FEA calls, surrogate calls, GPU time, FEA wall time, peak memory, selection time.
- **Fail closed.** Do not export or report a candidate whose checks, FEA, or provenance are incomplete.

---

## 6. Experimental design

### 6.1 Target sets

| Set | Purpose | Access rule |
|---|---|---|
| Validation targets | Checkpoint/EMA selection, threshold tuning, selector tuning | Train-only support; never test |
| Held-out test targets | Primary comparison | Sealed until all choices are frozen; run once |
| Support-boundary targets | Generalization near the feasible/support boundary | Declared before test use |
| Feasible off-manifold targets | Rule out memorization/copying | Built between dataset cells; declared before test use |
| Per-family and `any` subsets | Family-conditioned behavior | Report separately; do not pool away a family failure |
| Satisfiable subset | Disclosure of unreachable targets | Reported alongside the full set, never as a substitute |

The 50 held-out targets in the legacy pipeline are rounded copies of dataset cells (all in the test split, matching to ≤1e-7 relative), so an on-manifold result alone can be consistent with copying. The research protocol must retain an off-manifold control.

### 6.2 Arms

All arms use the same frozen checkpoint and, where possible, the same candidate pool.

| Arm | Procedure | Isolates |
|---|---|---|
| **A** | Single standard conditional draw | Existing operating point |
| **B** | Candidate pool, nominal target-error selection | Best-of-N benefit |
| **C** | Candidate pool, geometric-feasibility then nominal selection | Feasibility benefit |
| **D** | Candidate pool, tolerance-robust selection | Robustness benefit |
| **E** | Candidate pool, joint diverse Pareto selection | Proposed combined selection |
| **F** | Random feasible / diversity-only selection | Selection control |

### 6.3 Baselines and controls

Minimum set:

1. A: one standard conditional draw.
2. B: same checkpoint, candidate pool, nominal error ranking.
3. C: same checkpoint, geometric feasibility plus nominal ranking.
4. D: proposed tolerance-aware selection.
5. E: proposed joint selector.
6. F: random feasible and diversity-only controls.
7. **Simple baseline control** required by `BASELINE.md` Section 7.3: conditional nearest-neighbor retrieval or a small parameter-to-property model, whichever the baseline uses. The diffusion model must beat this control on the intended task, not merely produce plausible cells.
8. **Classical parameterized-family search/optimization** on the same targets and FEA budget, where applicable. It searches a narrower space but is a practical baseline.
9. External published settings (GLU3D and others) only as transparent setting/metric comparisons. Do not claim head-to-head superiority unless representation, labels, and compute are comparable.

### 6.4 Ablations

- nominal-only vs geometry-only vs tolerance-only vs joint ranking;
- feasibility components: connectivity only vs full geometric checks;
- perturbation family: erosion/dilation vs correlated offsets vs feature-thickness changes;
- perturbation magnitude and count;
- robustness curve across magnitudes, not one arbitrary level;
- Pareto/diversity term on/off;
- number of candidate draws and FEA budget;
- requested family vs `any`, with per-family results;
- selector form: lexicographic vs scalarized vs Pareto;
- seed replication sufficient to resolve the comparison;
- physics-on/off, retained as an empirical question;
- optional surrogate guidance vs post-hoc FEA ranking.

### 6.5 Budget matching

Report **both**:

| View | What is held fixed | What it answers |
|---|---|---|
| **Fixed pool** | Same candidate pool and same FEA evaluations per arm | Which selector uses the same evidence best? |
| **Fixed FEA** | Same number of high-fidelity FEA solves; arms may differ in draws | Which method buys the most robust success per expensive simulation? |

Define before the test:

- `N`: candidate draws per target per arm;
- `K_nom`: nominal FEA solves per target;
- `K_pert`: perturbed FEA solves per finalist;
- `P`: perturbation realizations per finalist;
- `S`: finalists per target;
- `q`: required perturbation-success fraction;
- the perturbation magnitude grid.

A transparent accounting formula:

```
FEA_calls ≈ T × A × (K_nom + S × P × K_pert)
```

where `T` is the number of targets and `A` the number of arms. Surrogate calls, GPU time, and wall time are reported separately. The actual counts replace the estimate in every report.

### 6.6 Freeze-before-test checklist

- [ ] Target property tolerances and scaling, per property and region.
- [ ] Geometric-feasibility thresholds in physical unit-cell units.
- [ ] Perturbation family, magnitude grid, count, and periodicity validation.
- [ ] Robust-success definition `q`.
- [ ] Candidate pool `N`, FEA budget `K`, and finalist rule `S`.
- [ ] Selector form, tie-break, and diversity term.
- [ ] Primary and secondary metrics.
- [ ] Non-inferiority margins for nominal accuracy and diversity.
- [ ] Statistical test, CI method, and multiplicity policy.
- [ ] Seed set and target set identities.
- [ ] Target support labels and satisfiable-subset rule.
- [ ] Prior-work matrix and claim boundaries signed off.
- [ ] Test set sealed; no test-derived choice remains open.

### 6.7 Statistical protocol

- **Unit of analysis:** target, paired across arms.
- **Primary estimate:** difference in robust success rate with a target-level bootstrap confidence interval. When multiple seeds exist, treat seed and target as clustered sources of variation.
- **Secondary:** nominal error distributions (median, mean, 90th/95th percentile), feasibility pass rates by reason, robustness curves, diversity, FEA reliability, and cost.
- **Effect size:** report absolute risk difference and its interval; do not report only a p-value.
- **Multiplicity:** pre-register the primary comparisons (E vs B, E vs C). Treat the rest as exploratory and label them.
- **Power:** if seed variance exceeds the expected method gain, increase repetitions or narrow the claim. Do not lower the bar post hoc.
- **Inconclusive is not a win.** Report it as inconclusive.

---

## 7. Metrics

### 7.1 Primary endpoint

**Robust target success rate.** The fraction of targets for which the selected design:

1. meets all frozen geometric criteria; and
2. remains within pre-declared property tolerances for at least the required fraction `q` of perturbation realizations.

Define property scaling and tolerances per target before evaluating the test set. Report the full-target-set rate and the satisfiable-subset rate separately.

### 7.2 Required secondary metrics

| Metric | What to report |
|---|---|
| **Nominal property error** | Absolute and normalized error for `E`, `rho*`, `nu`; median, mean, p90/p95, per-target distribution |
| **Geometric feasibility** | Overall pass rate and each failure type separately; minimum thickness/contact statistics in physical units |
| **Robustness curve** | Success rate and property deviation across perturbation magnitudes |
| **Diversity/novelty** | Exact-unique fraction; pairwise voxel/SDF distance; duplicate-to-training rate; property-space spread |
| **Numerical reliability** | FEA convergence, full-tensor symmetry/SPD, mesh/refinement error, solver-failure rate |
| **Efficiency** | FEA calls per robust success; candidate draws per success; GPU time; FEA wall time; peak memory; selection time |
| **Surrogate (if used)** | Property error; interval coverage/width; feasibility calibration; performance under family/density shift |
| **Support behavior** | Results by in-support / boundary / extrapolative and by family/`any` |

### 7.3 Reporting rules

- Report **all draws** and all rejection reasons; never condition the denominator on success.
- Report target-level uncertainty, not only pooled sample metrics.
- Report the full and satisfiable subsets side by side.
- Keep `R²` as a diagnostic, not the sole criterion; it is sensitive to target spread.
- Report the cost that produced every gain.
- Do not present only the best sample or the best seed.
- State simulation assumptions and limits; do not imply experimental validation.

---

## 8. Engineering work packages

### 8.1 Baseline-owned work (not research)

These are required for the research to start, but they belong to `BASELINE.md`. Do not duplicate them as research tasks.

| Baseline task | Owner document | Why it blocks research |
|---|---|---|
| Construction pilot and library freeze | `BASELINE.md` Section 3 | Defines families, feasible ranges, and conditioning |
| Resolution and solver-error-budget freeze | `BASELINE.md` Section 3, Section 7.2 | Defines the candidate grid, perturbation resolution, and label reliability |
| Single `data/golden/` generation, audit, checksum | `BASELINE.md` Section 4 | Defines the training/support data and the sealed splits |
| Fresh physics-on/off training matrix with seed replication | `BASELINE.md` Section 5 | Defines the frozen research control checkpoint and arm |
| Strict held-out/off-manifold evaluation | `BASELINE.md` Section 6 | Defines the baseline acceptance and failure taxonomy |
| Export qualification | `BASELINE.md` Section 7.4 | Defines the final artifact contract |
| Human lock-in gates | `ROADMAP.md` Section 7.2 | Clean-checkout reproduction and supervisor sign-off |

### 8.2 Research-enabling work

| ID | Work | Priority | Planning effort | Depends on | Gate |
|---|---|---:|---:|---|---|
| **WP1** | Prior-work matrix and literature audit | P0 | 1–2 weeks | None (can start now) | R0 |
| **WP2** | Protocol freeze: tolerances, feasibility thresholds, perturbation model, success rule, budget, statistics | P0 | Included in WP1 | WP1 | R0 |
| **WP3** | Periodic perturbation generator + feasibility measurements + audits | P0 | 2–4 weeks | Baseline handoff | R1 |
| **WP4** | Candidate-pool and selection harness with cost ledger | P0 | 1–2 weeks | WP3; frozen checkpoint | R2 |
| **WP5** | Resumable, resource-aware FEA evaluation | P0 | 1–2 weeks | Baseline FEA wrapper | R2 |
| **WP6** | Seed/uncertainty replication for the research comparison | P1 | Compute-dependent | WP2; baseline control | R2 |
| **WP7** | FEA solver/inference benchmark (DDIM steps, `torch.compile`) | P2 | 0.5–1 week | WP4 | Not gating |
| **WP8** | Calibrated forward ensemble and optional guidance | P3 | 3–6 weeks | Gate R2 pass | R3 |
| **WP9** | Final locked test, artifact release, manuscript | P0 | 3–5 weeks | All above | R4 |

### 8.3 Low-effort opportunities (only after the baseline handoff)

These are useful, but they are not the research contribution and must not delay the primary study:

- build the cost ledger and fixed target set first;
- audit unique-grid coverage and label consistency on `data/golden/` (the baseline already deduplicates, so this is verification, not a new dataset);
- analyze thin-wall and low-density feasible coverage on the golden data;
- benchmark DDIM step counts and `torch.compile` with fixed targets and noise, reporting warm-up separately from steady-state;
- profile FEA solver/preconditioner options on analytical and representative cases, tracking convergence, iterations, wall time, and property error.

Do **not** spend time on a parallel deduplication/reweighting study: exact deduplication is guaranteed by the golden contract. If near-duplicate grouping reveals residual redundancy, raise it as a baseline dataset issue.

### 8.4 Deferred and parked directions

| Direction | Status | Trigger to revisit |
|---|---|---|
| Physics-guided reverse sampling | Optional, after selection works | Gate R2 pass; compare against post-hoc selection at equal FEA |
| Uncertainty-guided active FEA | Optional extension | Calibration evidence and Gate R2 pass |
| Multi-property / directional `C6` or anisotropic control | Parked | New reviewed data contract and target-feasibility definition |
| SDF / neural-operator / latent diffusion | Parked (baseline out of scope) | Separate research scope after baseline lock-in |
| Physical fabrication and testing | Optional, funded | Material/process calibration, as-built metrology, replicate mechanical tests |
| Manufacturing-tolerance claim | Not supported | Process-specific tolerance distribution and experimental validation |

---

## 9. Phases, gates, and schedule

### 9.1 Phase plan

Planning estimates assume a functioning baseline and available GPU/FEA compute. The FEA campaign is the main schedule uncertainty. These are ranges, not promises. Each phase `Rn` exits at the same-numbered gate `Rn`; work packages are named `WP1–WP9` and are not phases.

| Phase | Work | Planning estimate | Exit condition |
|---|---|---:|---|
| **B0. Baseline handoff** | Complete `BASELINE.md` through golden release, training matrix, strict evaluation, export qualification, and lock-in | Owned by `BASELINE.md` | Baseline lock-in checklist passes, including human gates |
| **R0. Literature and protocol freeze** | Prior-work matrix; target tolerances; feasibility thresholds; perturbation model; success rule; matched-budget protocol; statistical plan | 1–2 weeks after B0 | Protocol reviewed and signed off; perturbation model justified or downgraded to sensitivity |
| **R1. Tooling and audits** | Periodic perturbation generator; feasibility measurements; resumable FEA reports; candidate/selection harness; cost ledger | 2–4 weeks | Perturbation validity and FEA reproducibility verified |
| **R2. Selection study** | Arms A–F on the same target set and matched budgets; ablations; target-level uncertainty | 2–4 weeks | Gate R2 passes, or a documented pivot |
| **R3. Optional learned guidance** | Calibrated ensemble; guided sampling/latent refinement; equal-FEA comparison | 3–6 weeks | Gate R3 passes; otherwise omit without invalidating the study |
| **R4. Final benchmark and release** | Locked test once; high-fidelity re-verification; figures; artifact package; manuscript | 3–5 weeks | Results reproduced from released configs |

### 9.2 Gate definitions

| Gate | Pass condition | Fail / stop action |
|---|---|---|
| **B0. Baseline lock-in** | `BASELINE.md` release and evaluation are complete; clean-checkout reproduction by all four members; supervisor sign-off; selected arm/checkpoint and frozen protocol recorded | **Research execution does not start.** Continue baseline work. |
| **R0. Protocol freeze** | Prior-work audit complete; perturbation model periodic and validated; tolerances, thresholds, `q`, `N`, `K`, selector, metrics, and statistics frozen before test access; sign-off recorded | If the tolerance model cannot be justified, run a **sensitivity study** and do not claim robustness. |
| **R1. Control and tooling** | Frozen control is reproducible; target/FEA protocol gives stable metrics; perturbation and feasibility audits pass; cost ledger works | Fix tooling. If seed variance exceeds the expected gain, increase repetitions or narrow the claim. |
| **R2. Selection benchmark** | E beats both B and C on robust success at matched budget, with no pre-registered unacceptable loss in nominal accuracy or diversity | Publish the negative result internally; pivot to the strongest supported data/benchmark contribution. |
| **R3. Optional guidance** | Guidance adds robust successes or reduces FEA calls per verified success at equal high-fidelity FEA budget, with acceptable calibration and no final-validity loss | Drop the extension; retain the selection method. |
| **R4. Final evaluation** | Locked test runs once; selected candidates re-verified with high-fidelity FEA; artifacts, configs, seeds, and environment reproduce from a clean checkout | Do not submit; diagnose and rerun only if the failure is a verified implementation bug, not a result change. |

### 9.3 Decision rules and pivots

| Outcome | Interpretation | Action |
|---|---|---|
| E > B and E > C, margins met | Robust-feasibility selection adds value at counted cost | Proceed to final benchmark; consider optional guidance |
| C > B but E ≈ C | Feasibility filtering drives the gain; tolerance component unproven | Report a feasibility/benchmark contribution; do not claim tolerance robustness |
| B > A but E ≈ B | Best-of-N alone explains the gain | Engineering study on candidate-budget trade-offs; no new method claim |
| No arm beats the simple baseline control | The design task is not established for this generator/data | Pivot to data/benchmark/methodology contribution |
| Gain disappears under matched budget (H2) | The gain was a compute artifact | Report as a null result; do not claim the method |
| Seed variance swamps the effect | Underpowered comparison | Increase replication or narrow the claim; do not lower thresholds |
| Physical validation funded and completed | Applied/manufacturing claim becomes possible | Add calibrated material, process tolerances, as-built geometry, and replicate tests |

### 9.4 Compute and cost model

The golden generation and baseline matrix are baseline costs; the research campaign adds:

- candidate sampling: `T × A × N` draws (GPU);
- nominal FEA: up to `T × A × K_nom` solves;
- perturbed FEA: up to `T × A × S × P × K_pert` solves;
- selection and surrogate overhead: reported separately.

Use measured FEA wall time from the baseline resource audit, not the historical 85.5 s/cell figure. Run one evaluation at a time. Reserve contingency for failed solves and re-checks. The optional guidance phase is the first thing to drop if compute or deadline is tight.

---

## 10. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Baseline slips or lock-in fails | Medium | Blocks research | Treat B0 as the only critical path; do not pre-build research artifacts that depend on frozen choices |
| PETSc resource contention invalidates runs | Medium | High | Serialize evaluations; resumable state; log worker counts; fail closed |
| Seed variance exceeds method gain | Medium | High | Replicate; pre-register power; narrow claims if underpowered |
| Unreachable/unsatisfiable targets counted as failures | High if unmanaged | Distorts results | Support labels; full vs satisfiable disclosure |
| Perturbation model is arbitrary or sub-voxel | Medium | High | Freeze and justify; validate on tiled cells; downgrade to sensitivity study if needed |
| Voxel quantization limits tolerance resolution | Medium | Medium | Report representable magnitudes; do not claim finer tolerance than the grid supports |
| Feasibility checks overfit to the training families | Medium | Medium | Per-family audits; leave-one-family-out as a separate test; define checks geometrically |
| Surrogate uncertainty misleads off-manifold | Medium | High | FEA remains final authority; calibration by family/density; stop rules |
| Test leakage or threshold tuning on test | Low if disciplined | Fatal to claims | Sealed test; validation-only selection; post-split hash audit |
| Diversity collapses under accuracy pressure | Medium | Medium | Diversity metric and control arm; pre-registered non-inferiority margin |
| External baselines are incomparable | High | Medium | Transparent setting/metric comparison; no head-to-head claim without comparable data/compute |
| Claim inflation under deadline pressure | Medium | High | Claim ladder; prior-work audit; supervisor sign-off |
| Numerical error swamps the effect | Low–Medium | High | Baseline error budget; convergence records; paired comparisons |
| Optional guidance consumes the schedule | Medium | Medium | Gate R3; drop without invalidating the core study |

---

## 11. Publication and claim strategy

### 11.1 Claim ladder

| Level | Claim | Required evidence | Status |
|---:|---|---|---|
| 0 | The pipeline generates, verifies, and exports periodic cells under stated assumptions | Baseline acceptance and audits | Baseline-owned; current acceptance is not a clean pass |
| 1 | Best-of-N improves target attainment at counted candidate/FEA cost | Arm B vs A | Not yet tested |
| 2 | Geometric-feasibility screening adds beyond best-of-N | Arm C vs B | Not yet tested |
| 3 | Tolerance-aware selection adds beyond feasibility-only | Arm D vs C | Primary hypothesis; not yet tested |
| 4 | The combined selector improves robust success at matched budget without unacceptable accuracy/diversity loss | Arm E vs B and C | Primary claim; not yet tested |
| 5 | Learned guidance reduces FEA per verified success or improves robust success at equal FEA | Gate R3 | Optional; not yet tested |
| 6 | Designs are manufacturable or physically accurate | Calibrated process, as-built geometry, replicate mechanical tests | Out of scope unless funded and completed |

Only the highest level supported by replicated evidence may be claimed. A lower-level result is still a legitimate contribution.

### 11.2 Publication scenarios

| Result | Framing | Avoid |
|---|---|---|
| Robust success improves clearly | Methods paper: tolerance-aware feasibility selection/guidance, matched-FEA-budget evidence, strict periodic-FEA validation, baseline and failure analysis | Claiming a new generative architecture |
| Gains are modest but the audit is strong | Reproducible benchmark/data/methodology paper: unique geometry coverage, periodic homogenization integrity, geometric feasibility, tolerance sensitivity | Portraying benchmark construction as a model breakthrough |
| Only pointwise accuracy improves with more candidates | Engineering study on candidate-budget trade-offs | Framing best-of-N as a method contribution |
| Negative or inconclusive | Internal negative result; pivot to the strongest supported benchmark/data contribution | Hiding the null result or rescuing it with post-hoc thresholds |
| Physical specimens fabricated and measured | Applied/manufacturing paper, only with calibrated material/process, as-built geometry, and replicate tests | Generalizing beyond the tested process |

Candidate venues, to be chosen after Gate R2 and the physical-validation decision: *Computer Methods in Applied Mechanics and Engineering*, *International Journal of Mechanical Sciences*, *npj Computational Materials*, *Materials & Design*, and mechanics/additive-manufacturing venues. These are candidates, not predictions of acceptance.

---

## 12. Deliverables and artifact contract

| # | Deliverable | Proposed location | Contents | Gate |
|---:|---|---|---|---|
| 1 | Frozen research protocol and prior-work matrix | `research/protocol.md`, `research/prior_work_matrix.md` | Claims, tolerances, perturbation model, budget, statistics, dated claim boundaries | R0 |
| 2 | Golden baseline release citation | `data/golden/` (owned by `BASELINE.md`) | Data card, provenance, full tensors, split/group hashes, checksums, convergence records | B0 |
| 3 | Periodic perturbation tool and feasibility measurements | `research/perturbations/` | Generator, audits, tiled-cell validation, reason codes | R1 |
| 4 | Reproducible baseline and selection implementations | `research/configs/`, `runs/research/` | Configs, seeds, checkpoints, environment capture, cost ledger | R2 |
| 5 | Held-out benchmark report | `outputs/research/` | Target-level uncertainty, robust success, diversity, FEA reliability, matched cost | R2 |
| 6 | Verified candidate library | `outputs/research/candidates/` | Voxel/SDF or mesh, metadata, nominal and perturbed `C6`, validity/export report | R4 |
| 7 | Paper-ready figures, tables, limitations, manuscript | `outputs/research/figures/`, manuscript | Claim-to-artifact map, reproduction instructions | R4 |
| 8 | Optional physical coupon package | `outputs/research/physical/` | Material/process calibration, as-built geometry, mechanical tests, replicates | Only if funded |

**Artifact rules.**

- `data/golden/` is read-only and cited by checksum; never substitute another dataset.
- Every reported candidate links its source voxel, perturbation seed, selected weights, sampler settings, FEA report, and file hash.
- No artifact may be published from a run whose config, code revision, or environment cannot be reproduced.
- The export object type (periodic unit cell vs finite coupon/assembly) and physical units must be declared (`BASELINE.md` Section 7.4).

---

## 13. Immediate next actions

### 13.1 Now (planning only; no execution)

1. **Keep the baseline on the critical path.** Complete `BASELINE.md` through the construction/resolution pilot, `data/golden/` release, fresh training matrix, strict evaluation, and baseline lock-in. Do not start research execution before Gate B0.
2. **Build the prior-work matrix** around GLU3D, DiffMat/DiffuMeta, geometric latent diffusion, physics-guided diffusion, MetaFO/uncertainty methods, and robust topology optimization. Read methods and supplements; record differences rather than relying on abstracts.
3. **Draft the protocol** for tolerances, geometric thresholds (physical units), perturbation family/range, robust-success definition, candidate/FEA budget, selectors, metrics, and statistics.
4. **Resolve the open decisions** in Section 14 with the supervisor before freezing anything.
5. **Design the audits on paper**: tiled-cell periodicity, perturbation representability at the production resolution, satisfiable-target labeling, and the full vs satisfiable reporting rule.

### 13.2 After Gate B0 only

6. Implement and audit the periodic perturbation generator and feasibility measurements on the frozen representation.
7. Implement the candidate-pool/selection harness and the cost ledger.
8. Freeze all research thresholds using validation only; seal the test set.
9. Run the matched-budget selection benchmark (Arms A–F), with replication sufficient to resolve the comparison.
10. Decide Gate R2. Only then consider the optional learned-guidance extension.

### 13.3 Do not do now

- Do not generate `data/golden/` or launch server jobs outside `BASELINE.md`.
- Do not create a parallel research dataset, `data/v2_clean/`, or a second release.
- Do not reuse V1/V1f checkpoints as the research control.
- Do not tune on the sealed test set.
- Do not claim novelty, robustness, manufacturability, or physical accuracy.
- Do not present best-of-N, filtering, a connectivity penalty, or uncertainty estimation as a contribution by itself.

---

## 14. Open decisions

| # | Decision | Why it matters | Blocking? | Proposed owner |
|---:|---|---|---|---|
| 1 | Confirm the submission/defense deadline and rescale the schedule | All planning ranges depend on it | Yes, for scheduling | Project team + supervisor |
| 2 | Approve the construction library, resolution, and `data/golden/` size at the baseline freeze | Defines the representation and support | Yes | `BASELINE.md` owner |
| 3 | Choose the perturbation model and magnitude range | Defines what "robustness" means | Yes, for R0 | Research lead + supervisor |
| 4 | Set property tolerances and robust-success fraction `q` | Defines the primary endpoint | Yes, for R0 | Research lead + supervisor |
| 5 | Choose geometric-feasibility checks and thresholds in physical units | Defines "feasible" beyond connectivity | Yes, for R0 | Research lead + FEA lead |
| 6 | Allocate GPU and FEA compute; confirm serialized evaluation | Determines feasible `N`, `K`, and replication | Yes, for R2 | Project team |
| 7 | Decide whether physical fabrication/measurement is funded | Determines whether any manufacturing claim is possible | No, but changes the paper framing | Supervisor |
| 8 | Decide whether the optional learned-guidance phase is in scope | Adds 3–6 weeks and calibration risk | No; droppable | Research lead |
| 9 | Confirm that `C6`/directional conditioning is future scope | Prevents scope creep | No | Supervisor |

---

## Appendix A. Glossary

| Term | Meaning |
|---|---|
| **Baseline** | The clean, frozen system defined by `BASELINE.md`: data, model, training matrix, evaluation, export. |
| **`data/golden/`** | The single immutable baseline dataset release, unique by construction, audited, checksummed, read-only. |
| **V1 / V1f** | Historical 2,400-row datasets. V1: 1,023 unique grids, 87.7% valid. V1f: 935 unique grids, 100% valid, derived without new FEA. Both are controls, not golden data. |
| **Physics-on / physics-off** | Option B connectivity proxy at λ₁=0.05 vs λ₁=0. The corrected-proxy λ₁=0 control led on validity in both pipelines; single seed. |
| **Corrected proxy** | The Option B graph with periodic (circular) neighbours, matching the hard validity filter. Current evidence uses this. |
| **Legacy zero-padded proxy** | The legacy Option B implementation. Its gradient mechanism (peak 4,229) does not transfer to the corrected proxy (peak 37.2/23.2). |
| **`C6`** | The 6×6 effective stiffness tensor. Authoritative label. |
| **Hill-derived `E`, `nu`** | Scalar summaries computed from `C6` under the documented cubic projection; model aliases `E`, `nu`. |
| **Geometric feasibility** | Passing the frozen geometric checks; not a printability or manufacturing claim. |
| **Tolerance model** | The frozen family of periodic geometric perturbations used to test robustness. |
| **Robust success** | Feasible and within property tolerances for at least `q` of perturbation realizations. |
| **Matched budget** | Equal candidate draws and equal high-fidelity FEA calls across arms. |
| **Best-of-N** | Drawing `N` candidates and selecting one by nominal target error. A baseline, not a contribution. |
| **Sealed test** | Held-out targets/geometries used once, after all choices are frozen. |

---

## Appendix B. References

Citation metadata was partially re-verified against publisher records on 2026-10-28; entries marked unverified still require checking before submission. This is a reading list, not a completed prior-work audit. Entries without an exact quoted title are **descriptive reading leads**, not asserted bibliographic titles.

### B.1 Inverse design, diffusion, and metamaterials

- Jadhav et al. (GLU3D). 3D conditional DDPM for lattice structures; stiffness-matrix conditioning, implicit TPMS structures, filtering, and fabricated examples. *Advanced Functional Materials* (2024). <https://doi.org/10.1002/adfm.202404165>
- Zheng, L., Kumar, S. & Kochmann, D. M. “Algebraic language models for inverse design of metamaterials via diffusion transformers” (**DiffuMeta**). *Nature Machine Intelligence* (2026). <https://doi.org/10.1038/s42256-026-01218-8>
- Xie, Z. et al. “Physics-guided diffusion models for inverse design of disordered metamaterials.” *npj Computational Materials* (published 17 September 2026). <https://www.nature.com/articles/s41524-026-02328-y>
- Curved metamaterial geometric AI (compact geometric latent-space design). *npj Metamaterials* (2025). <https://www.nature.com/articles/s44455-025-00005-6>
- Wang, H. et al. “DiffMat: Data-driven inverse design of energy-absorbing metamaterials using diffusion model.” *Computer Methods in Applied Mechanics and Engineering* (2024). <https://doi.org/10.1016/j.cma.2024.117440>
- 3D conditional diffusion and data augmentation (homogenized lattice/TPMS data; protocol reference). *Advanced Materials Technologies* (2025). <https://doi.org/10.1002/admt.202500293>
- Wallpaper Group-Based Mechanical Metamaterials dataset (2D; protocol ideas only). *Scientific Data* (2025). <https://doi.org/10.1038/s41597-025-06150-x>

### B.2 Robustness, uncertainty, and optimization

- Robust topology optimization under geometric/material uncertainty (reading lead, 2021–2022). **Citation unverified**: the previously listed DOI `10.1038/s41524-021-00567-9` resolves to an unrelated Li-ion electrode paper; identify the intended reference during WP1.
- Voigt–Reuss Net (uncertainty-aware inverse design; 2026). *International Journal for Numerical Methods in Engineering*. <https://doi.org/10.1002/nme.70296>
- MetaFO (uncertainty-aware inverse design). *npj Computational Materials* (2025). <https://www.nature.com/articles/s41524-025-01925-7>
- Lakshminarayanan, B., Pritzel, A. & Blundell, C. “Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.” (2017). <https://arxiv.org/abs/1612.01474>
- Angelopoulos, A. N. & Bates, S. “Conformal Prediction: A Gentle Introduction.” *Foundations and Trends in Machine Learning* (2023). <https://doi.org/10.1561/2200000101>. Tutorial: <https://arxiv.org/abs/2107.07511>
- Herbol, H. C., Poloczek, M. & Clancy, P. “Cost-effective materials discovery: Bayesian optimization across multiple information sources.” *Materials Horizons* (2020). <https://pubs.rsc.org/en/content/articlehtml/2020/mh/d0mh00062k>
- Lookman, T. et al. “Benchmarking the performance of Bayesian optimization across multiple experimental materials science domains.” *npj Computational Materials* (2021). <https://www.nature.com/articles/s41524-021-00656-9>
- Li, Z. et al. “Fourier Neural Operator for Parametric Partial Differential Equations.” (2021). <https://arxiv.org/abs/2010.08895>

### B.3 Solvers, performance, and numerical methods

- Andreassen, E. & Andreasen, C. S. “How to determine composite material properties using numerical homogenization.” *Computational Materials Science* (2014). Practical reference for periodic voxel homogenization.
- Periodic cellular-solid convergence study (numerical reference). <https://pmc.ncbi.nlm.nih.gov/articles/PMC10744720/>
- DOLFINx 0.11, `dolfinx.fem.petsc`. <https://docs.fenicsproject.org/dolfinx/v0.11.0.post0/python/generated/dolfinx.fem.petsc.html>
- PyTorch, “Introduction to `torch.compile`.” <https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>
- PyTorch, “`torch.compile`.” <https://docs.pytorch.org/docs/stable/generated/torch.compile>
- Meng, C. et al. “On Distillation of Guided Diffusion Models.” (2022). <https://arxiv.org/abs/2210.03142>

### B.4 Verification, validation, and manufacturing context

- ASME V&V 10, *Standard for Verification and Validation in Computational Solid Mechanics*. <https://www.asme.org/codes-standards/find-codes-standards/standard-for-verification-and-validation-in-computational-solid-mechanics>
- ASME VVUQ 10.2, *The Role of Uncertainty Quantification in Verification and Validation of Computational Solid Mechanics Models*. <https://www.asme.org/codes-standards/find-codes-standards/the-role-of-uncertainty-quantification-in-verification-and-validation-of-computational-solid-mechanics-models>
- NIST, Additive Manufacturing Part Qualification (program page). <https://www.nist.gov/programs-projects/additive-manufacturing-part-qualification>
- 3MF Consortium, *3MF Core Specification*. <https://3mf.io/spec/>

### B.5 Project documents

- [`BASELINE.md`](BASELINE.md) — active baseline execution plan.
- [`ROADMAP.md`](ROADMAP.md) — baseline scope, acceptance criteria, lock-in checklist.
- [`PROJECT.md`](PROJECT.md) — current system description and results.
- [legacy evidence appendix](docs/PROJECT_REFERENCE.md#87-legacy-evidence-appendix) — evidence appendix and historical audits.
- `CONSTRUCTION_STUDY.md` — historical supplemental construction-pilot worksheet, absent from the current tree.
- [`RUN-BASE.md`](RUN-BASE.md) — end-to-end runbook.
- [`outputs/README.md`](outputs/README.md) — result and artifact index.

---

## Appendix C. Claim-to-artifact map

| Claim | Evidence artifact | Status |
|---|---|---|
| Baseline pipeline runs end to end | `outputs/README.md`; `RUN-BASE.md` | Baseline-owned; historical runs |
| FEA solver verified against analytical cases | `data/validation_table.parquet`; `tests/test_homogenization.py` | Verified for V1 |
| Dataset labels self-consistent | `PROJECT.md` Section 8.3; `data/manifest.parquet` | Verified for V1 |
| Corrected-proxy physics-off leads validity | `outputs/final_acceptance*/summary.json` | Single seed; historical |
| Low-density validity corner | `docs/PROJECT_REFERENCE.md` §8.7 (low-density corner); `outputs/*/per_sample.csv` | Legacy pooled; pattern repeats |
| Duplicate/unique-grid counts | `data/manifest.parquet`; `data/v1f/data_card.md` | Audited; historical |
| FEA cost profile | `outputs/fea_profile.json` | Historical hardware/settings |
| Filter-before-FEA timing | `outputs/filter_timing/` | One mix; not generalizable |
| EMA selection is run-dependent | `outputs/ema_validation*/`; `PROJECT.md` Section 8.2 | Verified; historical |
| Best-of-N benefit | Pending research | Not tested |
| Feasibility benefit | Pending research | Not tested |
| Tolerance-robustness benefit | Pending research | Not tested |
| Guidance benefit | Pending optional research | Not tested |
| Manufacturability / physical accuracy | None | Not supported |

---

**Bottom line.** Approve this as the research direction for investigation. Keep the proposed architecture, thresholds, perturbation model, and claims provisional until the baseline handoff, the prior-work audit, and the matched-budget pilot establish a measurable opportunity. The baseline remains the only execution path until Gate B0 closes.
