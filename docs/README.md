# Documentation map

**Golden v1.2 status.** Local Phase 0–2 diagnostics are complete. Phase 3 production requires qualified server evidence and a verified configuration freeze. See the [Phase 3 entry checklist](../PROGRESS.md#before-starting-phase-3).

This page says which Markdown documents are current, which are historical, and which one wins when
two of them disagree. Read this before trusting any other `.md` file. Active documents live at the
repository root or under `docs/`; retired scripts with reference value live under `baseline/`.
Internal-only `hand-off.md` is excluded from Git.

## Precedence

Highest first. On a conflict, the higher entry wins.

| # | Document | Authority |
|---|---|---|
| 1 | [`DATASET_SCOPE.md`](../DATASET_SCOPE.md) | Active v1.2 dataset contract. Overrides every other file on dataset scope, resolution, families, splits, gates and release contents. |
| 2 | [`ROADMAP.md`](../ROADMAP.md) | Binding baseline spec: tech stack, phases, acceptance. |
| 3 | [`BASELINE.md`](../BASELINE.md) | Active clean-rebuild plan. |
| 4 | [selected study charter](PROJECT_REFERENCE.md#172-the-selected-recipe-constrained-study) | Approved study and claim boundary (recipe-constrained; no novel-topology claim). |
| 5 | [`PROJECT.md`](../PROJECT.md) | Overview; §7 records locked decisions, §8 records measured results. |
| 6 | [`outputs/README.md`](../outputs/README.md) | The only sanctioned source for citing current numbers. |
| 7 | [`PROGRESS.md`](../PROGRESS.md), [`PHASE0_2_DIAGNOSTICS.md`](PHASE0_2_DIAGNOSTICS.md) | Current implementation status, execution commands and Phase 0–2 diagnostics/readiness. |

`configs/` is the sole source of hyperparameters; no document overrides a config value.

## Repository organization

| Location | Role |
|---|---|
| `src/` | Maintained implementation. Legacy 32³ baseline and v1.2 64³ paths are separated by `golden_*` modules and their entry points. |
| `configs/` | Legacy baseline configs plus v1.2 draft/diagnostic configs. `configs/` is the sole source of hyperparameters. |
| `tests/` | Regression and numerical fixtures, including the checked-in legacy homogenization tensor fixture. |
| `scripts/` | Maintained helpers: `derive_corrected_dataset.py`, `select_ema_weights.py`, `dup_summary.py`. |
| `baseline/` | Retired one-off scripts and audit helpers kept for reference; unsupported on a clean checkout. |
| `data/`, `runs/` | Historical/generated datasets, checkpoints and training controls. Qualified v1.2 release is pending. |
| `outputs/` | Run-specific evidence. Tracked headline reports/figures live in named result folders; local scratch/profiling/temp runs are ignored. |
| `figures/` | Project figures (PNGs tracked; regenerable PDF/SVG ignored) and source data used for paper/review artifacts. |
| `.mamba/` | Repo-local environment and package cache, excluded from Git. |

## Current documents

| Document | Purpose |
|---|---|
| [`README.md`](../README.md) | Entry point and quick setup/command reference. |
| [`AGENTS.md`](../AGENTS.md) | Repository rules for agents and contributors. |
| [`DATASET_SCOPE.md`](../DATASET_SCOPE.md) | Active dataset contract (v1.2, DL-1..DL-9) and Appendix B review-finding resolution table. |
| [`ROADMAP.md`](../ROADMAP.md) | Binding spec and phase definitions. |
| [`BASELINE.md`](../BASELINE.md) | Clean-rebuild plan. |
| [selected study charter](PROJECT_REFERENCE.md#172-the-selected-recipe-constrained-study) | Approved study charter, tolerances, baselines and claim boundary. |
| [`PROJECT.md`](../PROJECT.md) | Project overview, locked decisions, measured results. |
| [`PROJECT_REFERENCE.md`](PROJECT_REFERENCE.md) | Comprehensive integrated project reference, including §8.7 legacy evidence appendix. |
| [`RESEARCH.md`](../RESEARCH.md) | Post-baseline research plan and hypotheses only (not current status). |
| [`PROGRESS.md`](../PROGRESS.md) | Live status, outstanding coding/computational work. |
| [`PHASE0_2_DIAGNOSTICS.md`](PHASE0_2_DIAGNOSTICS.md) | Single consolidated record of Phase 0 diagnostics, Phase 1 numerical/code audits, and Phase 2 local verification/readiness. |
| [`SERVER_QUALIFICATION.md`](SERVER_QUALIFICATION.md) | Qualified CPU-server execution commands and prerequisites. |
| [`HPC_CONF.md`](HPC_CONF.md) | Observed host/resource/scheduler details, precision policy, and unknowns. |

## Historical — superseded, banner-marked in file

| Document | Replaced by |
|---|---|
| `DATASET_SPEC.md` (retired, not present) | `DATASET_SCOPE.md`. Archived v1.0 draft 0.9.0; floors/resolution/family set are stale. |
| [`RUN-BASE.md`](../RUN-BASE.md) | `hand-off.md`/`PROGRESS.md` for current work; `DATASET_SCOPE.md` for dataset. Still valid for reproducing the retired baseline. |

Consolidated into existing documents (no separate superseded copy retained):

- The 2026-10-29 dataset proposal `ReData.md` → 3D dataset precedents in
  [`RESEARCH.md`](../RESEARCH.md#411-3d-dataset-precedents-consolidated-from-the-retired-2026-10-29-dataset-proposal);
  scope and charter are in `DATASET_SCOPE.md` and [`PROJECT_REFERENCE.md`](PROJECT_REFERENCE.md#172-the-selected-recipe-constrained-study) §17.2.
- The 2026-10-29 `LOOKUP_BASELINE_AUDIT.md` → results table in
  [`PROJECT_REFERENCE.md`](PROJECT_REFERENCE.md#84-the-lookup-baseline-and-the-research-lesson);
  its script is in [`baseline/tools/`](../baseline/tools/).
- `FINDINGS.md` → §8.7 legacy evidence appendix in [`PROJECT_REFERENCE.md`](PROJECT_REFERENCE.md#87-legacy-evidence-appendix); its §5 nonbinding proposals were retired and its dated audit superseded by the CI gate and this map.
- `TASK_CHARTER_DRAFT.md` → §17.2 selected study charter in [`PROJECT_REFERENCE.md`](PROJECT_REFERENCE.md#172-the-selected-recipe-constrained-study).
- `WORRIES.md` → [`DATASET_SCOPE.md`](../DATASET_SCOPE.md#appendix-b-historical-technical-review-findings-and-where-they-are-handled-v11--v12) Appendix B.
- `SERVER.md` → hardware/precision facts in [`HPC_CONF.md`](HPC_CONF.md) and qualified campaign commands in [`SERVER_QUALIFICATION.md`](SERVER_QUALIFICATION.md); v1.0 operations draft retired.
- The four Phase 0–2 notes (`PHASE0_DIAGNOSTIC_2026-12-06.md`, `PHASE0_EXIT_CHECKLIST.md`, `PHASE0_2_CODE_AUDIT.md`, `PHASE2_READINESS.md`) → [`PHASE0_2_DIAGNOSTICS.md`](PHASE0_2_DIAGNOSTICS.md).

## Known documentation debt

- `RUN-BASE.md` still has inbound references, so it cannot be moved or deleted without rewriting links.
- `RESEARCH.md` and `RUN-BASE.md` are retained deliberately as provenance/legacy reproduction records, not by accident.
