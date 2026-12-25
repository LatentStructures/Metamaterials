# baseline/ — retired scripts and one-off audit helpers

This directory preserves historical scripts with reference value that are **not**
part of the maintained pipeline. They are retained so prior measurements can be
understood or re-run, but they are unsupported on a clean checkout: several
depend on local run directories, historical data layouts, or helpers that were
never checked in.

| Location | Origin | Purpose |
|---|---|---|
| `scripts/` | Former root `scripts/` | One-off analysis, artifact-manifest, review-evidence and matched-arm orchestration helpers from the retired V1/V1f baseline campaigns. |
| `tools/audit_lookup_baseline.py` | Former `tools/` | 2026-10-29 validity-aware nearest-cell baseline audit; its results are consolidated in [`docs/PROJECT_REFERENCE.md`](../docs/PROJECT_REFERENCE.md#84-the-lookup-baseline-and-the-research-lesson). |

Maintained utilities stay in root [`scripts/`](../scripts/):
`derive_corrected_dataset.py`, `select_ema_weights.py`, and `dup_summary.py`.
Current entrypoints are under [`src/`](../src/); see [`AGENTS.md`](../AGENTS.md)
and [`docs/README.md`](../docs/README.md) for the active architecture.
