# Golden dataset v1.2 — progress

**2026-12-25 — Local checks complete. Phase 3 production is blocked.** The 64³
diagnostic workflow passed export, readback and replay. DL-6 closes the local Phase 0
diagnostic. The [readiness checklist](docs/PHASE0_2_DIAGNOSTICS.md#readiness-checklist-and-remaining-qualified-exit)
lists no further workstation experiments before production.

## Before starting Phase 3

- **Repository handoff.** [CI failed during test collection](https://github.com/LatentStructures/Metamaterials/actions/runs/51824350385)
  because the checkout lacked `derive_corrected_dataset`. Include the updated `.gitignore`
  and all three scripts (`scripts/derive_corrected_dataset.py`, `scripts/dup_summary.py`,
  `scripts/select_ema_weights.py`) in the same commit. Verify CI on that revision.
  Local Ruff and all nine corrected-dataset tests passed.
- **Phase 0.** Establish converged capacity with the corrected implementation, calibrate
  `eps_open` and record the family shortlist. The earlier probe is provisional.
- **Phases 1–2.** Complete the qualified pilot, independent solver and both FFT contrast
  comparisons, scaling disclosure, mesh refinement and period checks. Resolve family
  inclusion, supported bins, `hs_slack`, the Poisson-ratio decision and target size.
- **Phase 2 exit.** Verify the 200-attempt dry run and replay, project runtime and freeze
  the production configuration against the qualifying reports. Follow the
  [server runbook](docs/SERVER_QUALIFICATION.md) for these qualification steps.

Model adaptation and benchmark development belong to the later inverse-design study.
They can proceed independently of the Phase 3 production decision.

The binding phase definitions and scientific acceptance criteria are in [DATASET_SCOPE.md](DATASET_SCOPE.md), Sections 9–11 and 14. See [hand-off.md](hand-off.md) for execution commands and [Phase 0–2 diagnostics](docs/PHASE0_2_DIAGNOSTICS.md) for Phase 0 acceptance criteria.

**2026-12-21 code audit:** Phase 0–2 corrections and optimized paths are documented in [the scientific code audit](docs/PHASE0_2_DIAGNOSTICS.md). The historical Phase 0 report remains unchanged and provisional under DL-6. The corrected implementation requires fresh capacity evidence for qualified release. No additional capacity or FEA campaign was launched.

**2026-12-22 repository audit follow-up:** deterministic dry-run ledger comparison and full dry-config reconciliation were strengthened, obsolete package placeholders removed, and historical links corrected. The expanded code verification passed 203 tests across two CPU suites. The [audit follow-up](docs/PHASE0_2_DIAGNOSTICS.md#repository-audit-follow-up-2026-12-22) records the scope, findings, limitations and remaining qualified exit evidence. Source-bound server qualification must use the current implementation.

**2026-12-22 final local audit:** the owner authorized remaining workstation verification and deferred server execution. The corrected scheduler and runtime projection passed the full **236-test CPU suite**, including real FEniCSx regressions. The independent environment smoke, six 64³ cube/symmetry fixtures, exact laminate tensors, 50-recipe pilot, 25-attempt diagnostic dry run and independent replay all passed. The ten accepted cells exported successfully with complete local geometry, labels, split, normalization and file reconciliation. The [audit record](docs/PHASE0_2_DIAGNOSTICS.md#local-audit-completion-and-runtime-workflow-2026-12-22) and [measured results](outputs/README.md#2026-12-22-final-local-phase-02-audit-campaign) document the final local evidence. The qualified Phase 0–2 exit awaits the server campaigns below.

## 1. Where we are

| Phase | Coding status | Execution and qualification | Exit condition |
|---|---|---|---|
| 0 — Capacity and calibration | Probe and diagnostic implemented | 16,000 diagnostic attempts and final replay completed; convergence evidence pending | Converged capacity, production `eps_open`, family shortlist |
| 1 — Build and test | Core generators, filters, solvers, label checks and evaluation harness implemented | Local cube, symmetry and laminate pass; DL-8 representative independent comparison and refinement remain open; scaling is a required diagnostic under DL-9 | Qualified fixtures and draft configuration |
| **2 — Pilot** | **Pilot, evidence binding, dry-run and dataset plumbing implemented** | Local diagnostic integration passed; qualified capacity, full pilot, benchmark and integrated dry-run evidence pending | Verified solver, pilot decisions and frozen config |
| 3 — Production and release | Production journal, parallel FEA batching, split/export and partial audit/sealing code drafted | Deferred | All G1–G12 gates, review and immutable release |
| Model work after dataset release | Legacy model exists; v1.2 adaptation pending | Deferred | Adaptation to qualified 64³ data and pilot-selected conditioning |

There is currently no `data/golden/` release and no finalized `config_frozen.yaml`. The qualified-pilot draft is [configs/golden_phase1.yaml](configs/golden_phase1.yaml). The current experimental configuration is [configs/golden_pre_release_pilot.yaml](configs/golden_pre_release_pilot.yaml). Their unresolved values are intentional. No production FEA campaign has been launched.

## 2. Completed implementation to date

Here, implemented means the source code exists. Numerical correctness and integrated behavior still require qualification where indicated.

### Phase 0 — Geometry-only capacity

- [x] Five active 64³ generators, deterministic recipes and stable retry seeds.
- [x] Seeded family order and ascending slot retry passes.
- [x] Periodic connectivity, void connectivity, minimum-feature and pinch gates (V1–V6).
- [x] 48-operation canonical identity and translation-aware separation.
- [x] Capacity probe with V4 threshold sweep, duplicate sensitivity, family/bin reporting and checkpoint/resume.
- [x] Small diagnostic entry point and two-hour total local diagnostic runbook.
- [ ] Obtain converged capacity and freeze production `eps_open`; a time-capped diagnostic may remain inconclusive.
- [ ] Qualify runtime/memory behavior at larger anchor counts and review early-stop behavior at the final threshold.
- [x] Integrate conditional `sym_random_field` capacity screening (`--screen-from`); qualifying five-family shortfall evidence and an actual screen remain pending.

Relevant code: [probe_golden_capacity.py](src/data/probe_golden_capacity.py), [golden_families.py](src/geometry/golden_families.py), [golden_similarity.py](src/geometry/golden_similarity.py), [golden_geometry.py](src/validation/golden_geometry.py), [golden_random_field.py](src/geometry/golden_random_field.py).

### Phase 1 — Build and test

- [x] Solid-only periodic hex8 FEA implementation with six macroscopic strain cases and residual reporting.
- [x] Independent solid-only hex8 reference and fully integrated FFT-preconditioned contrast comparisons.
- [x] Kelvin tensor conventions, cubic projection, Hill properties, Zener ratio and directional constants.
- [x] Geometry/separation and L1–L8 label validation modules, including L7 warning and property-duplicate checks.
- [x] Benchmark functions for solid cube, exact laminated tensors and rotation, symmetry, scaling, cross-check and refinement.
- [x] Generated-cell evaluation primitives, train-only lookup, hard-target selection and bootstrap metrics.
- [x] Draft configuration and focused regression fixtures.
- [x] Execute bounded local numerical fixtures and representative diagnostics.
- [ ] Execute the full qualified solver benchmark campaign as part of server Phase 2.

Relevant code: [golden_hex8.py](src/fea/golden_hex8.py), [golden_fft.py](src/fea/golden_fft.py), [golden_properties.py](src/fea/golden_properties.py), [golden_labels.py](src/validation/golden_labels.py), [golden_acceptance.py](src/validation/golden_acceptance.py), [golden_benchmarks.py](src/fea/golden_benchmarks.py), [evaluation_golden.py](src/evaluation_golden.py).

## 3. Phase 2 — Current development focus

### Dataflow

Green nodes have implementation and local code verification. Gray nodes represent decisions and evidence produced during server qualification. Dashed links identify the downstream production phase. Scientific gate status depends on the qualification reports.

```mermaid
flowchart TD
    C0["Phase 0: converged capacity, eps_open, per-bin counts"]:::pending
    D["Draft config and deterministic generators"]:::implemented
    C0 --> P
    D --> P["Pilot: 100 recipes per density bin per family"]:::implemented
    P --> V["V1–V6 and cross-family separation"]:::implemented
    V --> R["Regeneration check and 30 stratified FEA cells per family"]:::implemented
    R --> F["Parallel hex8 solves and cubic residuals"]:::implemented
    F --> I["Family inclusion and supported-bin decisions"]:::implemented
    F --> N["Poisson-ratio span and conditioning decision"]:::implemented
    F --> B["Cube · laminates · translated symmetry · scaling · independent comparisons · refinement"]:::implemented
    B --> H["Calibrated hs_slack, bounds and verified translation actions"]:::pending
    C0 --> I
    I --> U["Provisional resolved pilot configuration"]:::pending
    N --> U
    H --> U
    U --> DR["200-attempt integrated dry run and journal resume"]:::implemented
    DR --> T["10,000-replicate runtime projection and capacity-limited target"]:::implemented
    T --> Z["Freeze config and bind all pilot evidence"]:::implemented
    Z --> G["Phase 2 exit: verified config_frozen.yaml"]:::pending
    G -.-> PR["Phase 3: production journal, batching and data export"]:::implemented
    PR -.-> QA["G1–G12 audits, reviews, packaging and sealing"]:::pending
    QA -.-> REL["Qualified data/golden/ release"]:::pending
    classDef implemented fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef pending fill:#e5e7eb,stroke:#6b7280,color:#1f2937
```

### Phase 2 implementation and qualification checklist

| Component | Current implementation | Remaining qualified evidence |
|---|---|---|
| Pilot recipe sampling | `run_golden_pilot.py` generates 1,000 recipes per family in the qualified plan, checks regeneration and geometry/separation, binds Phase 0 evidence and resumes transactionally | Contract-sized server sample |
| Stratified FEA | Selects 30 cells per eligible family, runs independent workers, records convergence, stiffness and label checks | Complete qualified pilot solve reports |
| Family inclusion and bins | `golden_pilot.py` implements inclusion criteria and bin thresholds; finalizer reconciles supported-bin capacities | Validated capacity and pilot inclusion decisions |
| Poisson-ratio decision | Per-family Hill and directional reports, overall span bootstrap and 0.05 demotion rule | Qualified sample and conditioning decision |
| Benchmark driver | `qualify_golden.py` runs cube, symmetry, exact laminates, scaling, DL-8 comparisons and refinement; subset manifests bind the pilot cells | Complete qualified numerical reports, including disclosed scaling results |
| Refinement | Per-invariant error, `hs_slack` calibration, L4 and L7 integration | Twenty-cell server refinement and bound decisions |
| Translated symmetries | Symmetry fixture, affine actions and evaluation integration | Verified action sets for included families |
| Integrated dry run | `run_golden_dry_run.py` exercises checkpoint/reopen, deterministic ledger replay and HDF5 readback | Real 200-attempt qualified server dry run |
| Time projection | 10,000-replicate family-pooled time and yield bootstrap with supported-bin capacity ceilings and joint attempt/time limits | Observed qualified throughput, yield and final target |
| Configuration and evidence freeze | Finalizer checks report memberships, hashes, current source identity and dry-run configuration | Current source-bound qualified configuration and evidence bundle |

The Phase 2 code connects inputs, intermediate reports and decisions through the frozen configuration and evidence interface. The server runbook defines the sequence and the initial target calculation; actual qualified report values are pending.

### Qualified-release Phase 2 execution checklist — deferred

- [ ] Generate the complete 100-per-bin pilot sample and 30 selected FEA solves per family.
- [ ] Qualify the solid cube, translated symmetries, exact laminates and DL-8 independent comparisons; publish the DL-9 scaling diagnostic.
- [ ] Complete 20-cell refinement study and calibrate `hs_slack`.
- [ ] Confirm family inclusion, supported bins, achieved ν span and conditioning order.
- [ ] Complete the 200-attempt integrated dry run with observed throughput and resume verification.
- [ ] Compute the final capacity- and time-limited release target.
- [ ] Emit and verify `config_frozen.yaml` with all pilot evidence, then review the Phase 2 exit.

DL-9 reinstates the two laminate benchmarks; the `k=2` diagnostic remains deferred. The separate two-hour cap applies to the local Phase 0 geometry diagnostic across all five families. The Phase 2 production time projection uses the contract's 120-wall-hour limit.

## 4. Phase 3 — Production work prepared in advance

- [x] Capacity-based family quotas, deterministic retry slots and attempt caps drafted.
- [x] SQLite attempt journal with atomic completed-attempt commits and resume identity.
- [x] Bounded parallel FEA submission and ordered acceptance decisions.
- [x] HDF5/Parquet staging export, stratified 80/10/10 splits, training normalization, lookup and leakage report.
- [x] Initial reconciliation, geometry/label audit, checksums and evidence-gated sealing command.
- [ ] Complete shortfall redistribution, blocker accounting and full separation/runtime review.
- [x] Draft independent geometry validator and sampled solver reproducibility runners.
- [x] Draft HDF5-to-evaluation-manifest adapter. G12 execution and label reproduction evidence remain pending.
- [ ] Complete coverage reports, data card, licenses, citation, environment and evaluation packaging.
- [ ] Implement remaining automated G1–G12 audit checks and report generation.
- [ ] Run production and qualification; complete independent reviews and verified backups.

Relevant code: [generate_golden.py](src/data/generate_golden.py), [golden_production.py](src/data/golden_production.py), [golden_release.py](src/data/golden_release.py), [qualify_golden_release.py](src/data/qualify_golden_release.py).

## 5. Next qualified work

Follow [the server qualification runbook](docs/SERVER_QUALIFICATION.md) for a fresh code-bound capacity campaign and qualified pilot. Review the measured family and bin support, exact solver gates, contrast and refinement reports, then execute the integrated dry run and configuration freeze. The qualified release and scientific claims remain dependent on the measured results and acceptance gates. Phase 3 audit and production work remains downstream of the Phase 2 exit.

## 6. Computational run register

**Current execution path:** the local diagnostic is closed. Use [the server qualification runbook](docs/SERVER_QUALIFICATION.md) for the next qualified campaign under DL-8 and DL-9. This section and Section 7 preserve the original Phase 0 and provisional experiments for audit.

### Start here — Phase 0 and Phase 1 qualification

The first two code-readiness checks below use existing repository files and require no manually authored pilot configuration. The focused tests and local geometry diagnostic have passed the local development checks. For future repetitions, use the commands below. Numerical solver benchmarks for the approved provisional path are in Section 7. The contract schedules those benchmarks under Phase 2, even though they qualify the Phase 1 solver implementation.

| Order | Run | Where to find the command | Acceptance or output |
|---|---|---|---|
| 1 | Phase 0 geometry regression | [Section C](#c-phase-0-and-phase-1-focused-code-qualification) | All geometry tests pass |
| 2 | Phase 1 implementation regression and lint | [Section C](#c-phase-0-and-phase-1-focused-code-qualification) | All focused tests and lint pass |
| 3 | Phase 0 local geometry diagnostic | [Section B](#b-phase-0--geometry-only), P0-1 | Report or checkpoint/ledger within two hours total |
| 4 | Phase 0 qualification review | Section B, P0-2–P0-4 | Converged capacity, calibrated opening and family shortlist |
| 5 | Phase 1 numerical solver fixtures | [Section D](#d-phase-2--qualified-release-pilot-and-solver-qualification), P2-1–P2-3 | Cube, symmetry and scaling evidence |
| 6 | Pilot-dependent independent solver and refinement | Section D, P2-4–P2-6 | Cross-check and refinement reports |

A successful focused test run establishes code-level regression evidence. The arbitrary diagnostic schedule does not establish capacity convergence. The Phase 0 and Phase 1 scientific exit decisions require the applicable qualified evidence.

Use the following commands from the repository root. They match the current CLI arguments, but draft commands after Phase 0 still depend on the coding work above and qualified inputs. Every unchecked item is an outstanding run or report. Preserve each run's configuration, code identity, outputs and logs. Execute heavy jobs sequentially. The following is a runbook to use when execution is authorized, with no run started by this documentation update.

### A. Session setup

Use a fresh directory each time you start a new campaign. To resume a campaign in another shell, set `run_dir` to its existing absolute path instead of creating another directory.

```sh
cd /home/nidszxh/Projects/Metamaterials
export MAMBA_ROOT_PREFIX="$PWD/.mamba"
export TMPDIR="$(mktemp -d)"
run_dir="$(mktemp -d "$PWD/outputs/golden_audit.XXXXXX")"
py="$PWD/.mamba/envs/metamaterials/bin/python"
```

### B. Phase 0 — Geometry only

- [x] **P0-1 — Local geometry diagnostic (attempt stream and final report completed following separately authorized extensions).** Fresh checkpoint required after the canonical hash implementation change. The arbitrary 100→3,200 candidate schedule is diagnostic. The command allows 110 minutes for the probe, with the remaining time reserved for checkpoint/report review. Count all startup, execution and review against the shared two-hour deadline for all five families.

```sh
/usr/bin/time -p timeout --signal=INT --kill-after=30s 110m \
  "$py" -m src.data.probe_golden_capacity \
  --counts 100,200,400,800,1600,3200 \
  --output "$run_dir/phase0.json" \
  --checkpoint "$run_dir/phase0.ckpt.json.gz" \
  --checkpoint-every 25 --progress-every 50
```

Expected artifacts are the JSON report if completed, compressed checkpoint and adjacent attempt ledger. If the time limit interrupts the process, the report may be absent. Keep the latest written checkpoint and ledger. Inspect the checkpoint without restarting the probe.

```sh
"$py" - "$run_dir/phase0.ckpt.json.gz" <<'PY'
import gzip, json, sys
with gzip.open(sys.argv[1], 'rt') as f:
    s = json.load(f)
for key in ('schema', 'counts', 'completed_rounds', 'next_start',
            'stopped_early', 'attempt_ledger_size'):
    print(key, s[key])
print('Saved counters:', json.dumps(s['counters'], indent=2))
PY
```

An interrupted run uses the same checkpoint, code and counts with `--resume` and a fresh report path. Determine the remaining total budget before doing so. If that budget is exhausted, leave both artifacts for review. Do not grant another two hours automatically. Review `capacity_total_is_converged`, `family_converged`, `v4_selected_eps_open` and the twin/order/fixture reports in any completed report.

- [ ] **P0-2 — Capacity qualification if separately authorized.** The contract schedule remains 5,000→10,000→20,000→40,000 candidates per family. This is not required for the local two-hour diagnostic and may exceed that budget by a large margin. It is recorded here for audit purposes. Only run under a separately approved allocation.

```sh
"$py" -m src.data.probe_golden_capacity \
  --counts 5000,10000,20000,40000 \
  --output "$run_dir/capacity.json" \
  --checkpoint "$run_dir/capacity.ckpt.json.gz" \
  --checkpoint-every 50 --progress-every 100
```

- [ ] **P0-3 — Conditional random-field screening.** Required only on a converged five-family capacity below 2,000. Generator exists, integrated screening command pending.
- [ ] **P0-4 — Qualified-release Phase 0 review (local diagnostic review completed under DL-6).** Record the qualified capacity by family and bin, selected `eps_open`, fixture results, and shortlist. A time-limited or unsaturated lower-bound report leaves this gate open.

### C. Phase 0 and Phase 1 focused code qualification

After running the session setup in Section A, run these checks separately so that each phase has its own log and exit status. These focused tests exercise geometry, tensor conventions, labels, mesh construction and small FFT reference cases. They do not run the production or numerical hex8 benchmark campaign.

- [x] **P0-5 — Phase 0 geometry regression (passed).**

```sh
/usr/bin/time -p "$py" -m pytest tests/test_golden_geometry.py -q \
  > "$run_dir/phase0_tests.log" 2>&1
cat "$run_dir/phase0_tests.log"
```

- [x] **P1-1 — Phase 1 implementation regression (passed).**

```sh
/usr/bin/time -p "$py" -m pytest tests/test_golden_phase1.py -q \
  > "$run_dir/phase1_tests.log" 2>&1
cat "$run_dir/phase1_tests.log"
```

- [x] **P1-2 — Repository lint (passed).**

```sh
"$PWD/.mamba/envs/metamaterials/bin/ruff" check src tests \
  scripts/derive_corrected_dataset.py scripts/select_ema_weights.py
```

Both pytest commands must exit successfully with zero failures. If running the geometry tests as part of the same two-hour diagnostic session, include their elapsed time in the shared budget. Preserve each regression log and the diagnostic report/checkpoint. The local diagnostic command is in Section B (P0-1).

### D. Phase 2 — Qualified-release pilot and solver qualification

Prerequisite: qualified Phase 0 exit. This qualified-release path is deferred under DL-6; it is different from the approved experimental run in Section 7. The first three benchmark commands use the existing `configs/golden_phase1.yaml` draft, which contains their required fixture settings. The commands in this section are the current draft entry points. For the subsequent pilot-dependent runs, the anticipated files `$run_dir/pilot.yaml` and `$run_dir/provisional.yaml` must contain actual pilot-resolved values assembled through the pending integration code, rather than guessed numbers. `configs/golden_phase1.yaml` is their starting schema. Set fixed worker/thread settings before the FEA runs.

- [ ] **P2-1 — Analytical cube benchmark.** All 36 stiffness entries must meet the 1e-6 criterion.

```sh
"$py" -m src.fea.qualify_golden --config configs/golden_phase1.yaml \
  --suite cube --output "$run_dir/cube.json"
```

- [ ] **P2-2 — Cubic symmetry benchmark.** Verify origin-centered and translated gyroid/diamond actions, `r_cub <= 1e-6`.

```sh
"$py" -m src.fea.qualify_golden --config configs/golden_phase1.yaml \
  --suite symmetry --output "$run_dir/symmetry.json"
```

- [ ] **P2-3 — Mandatory exact laminate verification and truss scaling diagnostic (DL-9).** Run both x/y laminate checks and record all scaling outcomes including invalid octet geometry.

```sh
"$py" -m src.fea.qualify_golden --config configs/golden_phase1.yaml \
  --suite scaling --output "$run_dir/scaling.json"
"$py" -m src.fea.qualify_golden --config configs/golden_phase1.yaml \
  --suite laminate --output "$run_dir/laminate.json"
```

- [ ] **P2-4 — Geometry and FEA pilot.** 1,000 recipes per family, with 30 stratified geometry-passing FEA cells per family. Requires Phase 0 capacity and per-bin counts, `eps_open`, candidate families and worker/thread counts in `pilot.yaml`.

```sh
"$py" -m src.data.run_golden_pilot --config "$run_dir/pilot.yaml" \
  --output "$run_dir/pilot_results"
```

Expected outputs include the SQLite checkpoint, `pilot_results/attempts.json`, `pilot_results/pilot.json`, `pilot_results/cells.json` and selected grid NPY files. Resume with `--resume` and the exact original config and directory. Review family inclusion, supported bins, solver outcomes and ν decision.

- [ ] **P2-5 — Independent solid-only reference and FFT contrast study (DL-8).** Select at least 10 distinct pilot cells covering every included family and save their records as `cross_check_cells.json`. Each JSON list entry requires `sample_id`, `family`, `grid` (NPY path relative to the manifest). Automatic subset selection is implemented. The solid-only reference must meet the 1e-4 limit for both Frobenius and maximum invariant error; both FFT contrast cases must converge and be reported.

```sh
"$py" -m src.fea.qualify_golden --config "$run_dir/pilot.yaml" \
  --suite cross-check --cells "$run_dir/cross_check_cells.json" \
  --output "$run_dir/cross_check.json"
```

- [ ] **P2-6 — Refinement.** Select 20 pilot cells in `refinement_cells.json` using the same manifest format. Record per-invariant refinement errors, sensitivity and calibrated `hs_slack`.

```sh
"$py" -m src.fea.qualify_golden --config "$run_dir/pilot.yaml" \
  --suite refinement --cells "$run_dir/refinement_cells.json" \
  --output "$run_dir/refinement.json"
```

- [ ] **P2-7 — Integrated 200-attempt dry run.** Requires a provisional config satisfying the production validator, including a provisional capacity-derived target, family/bin decisions and calibrated label limits. The current draft runner reopens its journal at 100 attempts and requests up to 200 total. The integrated write/read and resume-equivalence checks are implemented and verified locally on a bounded smoke.

```sh
"$py" -m src.data.run_golden_dry_run \
  --config "$run_dir/provisional.yaml" \
  --journal "$run_dir/dry.sqlite" \
  --report "$run_dir/dry.json" --verify-replay
```

If interrupted before the report is written, add `--resume` with the same journal and configuration and a new report path. Cumulative recorded stage wall time is stored in the journal; log hard process interruptions independently. Expected report includes attempt/accepted counts and the 10,000-replicate throughput interval.

- [ ] **P2-8 — Freeze and review.** Use qualified capacity, bounds/refinement, family/ν decisions, observed runtime and the 120-hour time rule. Produce `$run_dir/config_frozen.yaml`, `$run_dir/pilot_evidence.json` and `$run_dir/environment.lock` with actual results and hashes. The draft automated finalization entry point is `src.data.finalize_golden_pilot`; actual qualified evidence is pending. Do not start Phase 3 until this exit is complete.

### E. Phase 3 — Production and release

Prerequisite: successful Phase 2 exit and completed production implementation. The following commands are recorded for planning.

- [ ] **P3-1 — Generate golden dataset and export staging files.** Record the actual code revision plus working-tree state, frozen config and environment before starting. All input paths below must exist. The production entry point checks the evidence is bound to the frozen config.

```sh
"$py" -m src.data.generate_golden \
  --config "$run_dir/config_frozen.yaml" \
  --environment "$run_dir/environment.lock" \
  --evidence "$run_dir/pilot_evidence.json" \
  --code-revision "$(git rev-parse HEAD)" \
  --journal "$run_dir/production.sqlite" \
  --export "$run_dir/golden_staging"
```

For interruption before export, rerun with `--resume`, the same journal, identical inputs and same code revision. Use a fresh staging directory if the prior export partially wrote files. Expected artifacts include the attempt journal, HDF5 splits, manifests, normalization, data card draft and lookup report.

- [ ] **P3-2 — Existing staging audit.** Recomputes geometry, identity and labels and checks file reconciliation/loadability. This audit itself can be expensive because it recomputes separation.

```sh
"$py" -m src.data.qualify_golden_release "$run_dir/golden_staging" \
  > "$run_dir/staging_audit.json"
```

- [ ] **P3-3 — Additional required release checks.** Draft sampled commands exist for independent geometry (5% reproducible sample), 100 same-solver single-thread re-solves, at least 10 independent cross-checks and reproduction samples. Full three-batch reproduction, complete G11 gate evidence and clean-checkout loader checks remain pending. Record G10 teammate reproduction and supervisor signoff.

- [ ] **P3-4 — Evaluation harness.** Current CLI accepts an evaluation manifest with train/test stored labels, NPY grid paths and generated samples. The exported-HDF5 adapter exists. G12 lookup/20-held-out-cell qualification remains pending. Once the manifest has been prepared, the current evaluation command is:

```sh
"$py" -m src.evaluate_golden \
  --config "$run_dir/config_frozen.yaml" \
  --manifest "$run_dir/evaluation_manifest.json" \
  --output "$run_dir/evaluation.json"
```

- [ ] **P3-5 — Release identity and sealing.** After packaging, all twelve gate reports, reviewer signoff and verification of release contents, compute the staging digest and bind it to `release_evidence.json` alongside report paths and hashes. Sealing changes file permissions and should only be executed after final approval.

```sh
"$py" -m src.data.qualify_golden_release "$run_dir/golden_staging" --identity
"$py" -m src.data.qualify_golden_release "$run_dir/golden_staging" \
  --seal-with "$run_dir/release_evidence.json"
```

Complete the two verified storage copies and final publication to `data/golden/` after qualification. Publication/backup automation and the actual evidence package remain pending.

### F. Run evidence log

For each run update this table with the actual values. Add rows for reruns and retain earlier reports.

| Run ID | Status | Code/config identity | Start/end and elapsed | Artifact path | Pass/fail or stop reason |
|---|---|---|---|---|---|
| P0-1 | Diagnostic and report completed | Schema 15; fingerprint `d1390723…` | Dec 19–20; report recovery 26 min 17 s | `outputs/phase0_local.CSbrgs/phase0_report.json` | Capacity not qualified |
| P0-2 through P0-4 | Deferred for qualified release | — | — | — | — |
| P0-5, P1-1 through P1-2 | Passed | — | — | — | 36 combined focused tests and Ruff passed |
| P2-1 through P2-8 | Pending | — | — | — | Qualified-release path deferred; see Section 7 for provisional commands |
| P3-1 through P3-5 | Pending | — | — | — | Awaiting Phase 2 exit |


### 2026-12-20 — Phase 0 diagnostic result review

Artifacts: [run directory](outputs/phase0_local.CSbrgs/), `phase0.ckpt.json.gz`, matching `.attempts.jsonl`, logs and `checkpoint_family_fix.json`. The checkpoint contains all six completed doublings and exactly 16,000 ledger rows (3,200 candidates per family). Its recorded ledger byte length matches the file. The following counts are from the saved snapshots at diagnostic `eps_open = 0.04`, `tau_nd = 0.02`.

| Candidates per family | Cubic strut | BCC strut | Gyroid | Schwarz P | Diamond nodal | Total retained |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 27 | 22 | 58 | 52 | 32 | 191 |
| 200 | 36 | 35 | 112 | 87 | 55 | 325 |
| 400 | 51 | 52 | 171 | 149 | 88 | 511 |
| 800 | 70 | 66 | 276 | 246 | 114 | 772 |
| 1,600 | 85 | 77 | 423 | 386 | 136 | 1,107 |
| 3,200 | 97 | 92 | 619 | 595 | 157 | 1,560 |
| Final doubling growth | 14.1% | 19.5% | 46.3% | 54.1% | 15.4% | 40.9% |

- The original process reached its 6,600-second timeout. The run metadata records an approved extension, a failed first resume and a second resume following repair of four checkpoint anchor family fields. The summed snapshot processing time is approximately 7,454 seconds (2 h 4 min), excluding some startup and reporting overhead. The full campaign exceeded the original two-hour allocation.
- All six candidate rounds were saved. The final ascending-order sensitivity replay was interrupted at about 5,600 of 11,499 geometry/V4 passers. No final JSON report exists in the run directory.
- Every family still exceeds the contract's 5% saturation-growth threshold. The 1,560 retained cells are diagnostic observations, with the final opening calibration and converged capacity unqualified. Conditional random-field screening and final family selection remain unresolved.
- Phase 0 exit remains open. Preserve the repaired checkpoint and ledger. Do not launch a new probe or lengthy final replay automatically. Review the captured results and obtain a decision on further capacity qualification or an approved change to the acceptance contract before a production pilot.


### Phase 0 report recovery — resumable reporting implementation

The report-only path reuses the completed candidate checkpoint and ledger without extending the candidate stream. The original repaired checkpoint fingerprint is explicitly supported for reporting, with unchanged geometry source hashes checked. Replay decisions and packed grids are stored in a separate SQLite journal, committed every 50 replay records in the command below. Repeated invocations continue the saved replay prefix; at most the uncommitted batch must be repeated. The interrupted pre-upgrade replay did not record a replay journal, so its first upgraded invocation starts the sensitivity replay at record zero.

Run from the repository root after separately allocating reporting time. The original candidate checkpoint and ledger remain read-only in this mode.

```sh
run_dir="$PWD/outputs/phase0_local.CSbrgs"
py="$PWD/.mamba/envs/metamaterials/bin/python"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /usr/bin/time -p "$py" -m src.data.probe_golden_capacity \
  --counts 100,200,400,800,1600,3200 \
  --checkpoint "$run_dir/phase0.ckpt.json.gz" \
  --output "$run_dir/phase0_report.json" \
  --resume --report-only --checkpoint-every 50 --progress-every 100
```

Replay state is `phase0.ckpt.json.gz.replay-3200.sqlite`. If interrupted, repeat the same command with the same implementation and inputs. An existing completed JSON report is protected from overwrite. The report records both the candidate and reporting implementation fingerprints.

The machine has an Intel i7-13650HX (14 physical cores, 20 logical CPUs) and approximately 23 GiB of accessible RAM. Optimizations include cached spectral norms, direct indexed extraction of the invariant Fourier subset, hardware popcount when supported, skipping unused twin-orientation preparation and avoiding redundant pass comparisons after a global rejection. Reporting reconstructs counts from stored memberships instead of regenerating all prior anchors. One BLAS thread is selected to avoid oversubscription during many small matrix-vector products.

Verification: 21 focused geometry tests passed, including interruption/resume equivalence. A small local microbenchmark showed the Fourier orientation extraction changing from approximately 13.1 to 4.3 ms per call, with bit-identical values. A mocked final replay verified that the real completed checkpoint can reconstruct all 1,560 retained counts and 11,499 replay records. The full reporting runtime has yet to be measured on the optimized path. No actual full replay was launched.


### Final report recovered — 2026-12-20

- Report: [phase0_report.json](outputs/phase0_local.CSbrgs/phase0_report.json). The report-only run exited successfully, with wall time 1,577.39 s (26 min 17 s), cumulative replay processing time 1,567.83 s and peak RSS approximately 1.17 GiB.
- All 11,499 replay decisions are committed in the independent SQLite journal. The ascending-family replay retained 1,559 cells versus 1,560 for the seeded family order, a difference of one cell (0.064%).
- Diagnostic opening selection is 0.04, with eligible initial thresholds 0.02 and 0.04. Both mandatory thin-feature fixtures failed acceptance as expected (0/2 false negatives).
- None of the five families satisfies saturation. `capacity_total_is_converged` and `release_floor_supported_by_geometry_probe` are false. The final report is complete, and the capacity qualification decision remains open.


### Phase 0 decision — closed for the provisional pre-release pilot

Owner approved keeping the local budget and proceeding with a smaller pre-release pilot on 2026-12-20. The [Phase 0 exit checklist](docs/PHASE0_2_DIAGNOSTICS.md#completed-local-diagnostic-and-dl-6-closure-2026-12-20) records the audit of seeds, density strata, V4 fixtures and rates, twin/order sensitivity, runtime and memory. [DATASET_SCOPE.md](DATASET_SCOPE.md) records the approved exception in DL-6. No additional capacity run is planned for this development stage. The qualified release gates still require convergence and a production threshold freeze. Pre-release pilot configuration and evidence support are implemented. Execution remains deferred at the owner’s request.


## 7. Approved smaller pre-release implementation (2026-12-20)

The owner confirmed that code and focused tests should be completed first and FEA runs will be performed later. The code work in this session added the following entry points and integration:

| Component | Implementation |
|---|---|
| Phase 0 evidence to pilot | `src.data.prepare_golden_pilot`, validates evidence and produces a clearly provisional config |
| Bounded pilot | `src.data.run_golden_pilot`, configurable geometry/FEA counts, durable per-attempt and per-solve checkpoint, family and ν reports |
| Benchmark selection | `src.data.select_golden_benchmarks`, distinct family-stratified manifests |
| Pilot decisions | `src.data.finalize_golden_pilot`, checks solver report provenance, calibration, bounds and inclusion decisions |
| Integrated dry run | `src.data.run_golden_dry_run`, explicit experimental mode, cumulative stage timing, HDF5 round-trip, optional independent replay comparison |
| Experimental export | `src.data.generate_golden_pre_release`, bounded attempts, ordinary ledger/export with explicit provisional status |
| Release audit helpers | `src.validation.golden_independent`, `src.data.audit_golden_samples`, and `src.data.golden_evaluation_manifest` |

The configured pre-release plan is 10 recipes per density bin and up to 3 FEA cells per family, one worker and one thread. This is an experimental budget, chosen as a starting point for the smaller pilot. `configs/golden_pre_release_pilot.yaml` contains actual Phase 0 observations, their report SHA-256 and provisional `eps_open`. It does not set converged capacity. The independent comparison/refinement sample minima are reduced to five experimental observations each. Formal release gates retain their original sample counts.

### Deferred run commands for the provisional path

Run sequentially from the repo root after choosing the FEA budget. Use a new output directory. These commands are draft integration paths, and numerical qualification results may require fixes before proceeding.

```sh
py="$PWD/.mamba/envs/metamaterials/bin/python"
run_dir="$(mktemp -d "$PWD/outputs/golden_pre_release.XXXXXX")"
export TMPDIR="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pilot_config="$PWD/configs/golden_pre_release_pilot.yaml"
mkdir "$run_dir/reports"
"$py" -m src.fea.qualify_golden --config "$pilot_config" --suite cube --output "$run_dir/reports/cube.json"
"$py" -m src.fea.qualify_golden --config "$pilot_config" --suite symmetry --output "$run_dir/reports/symmetry.json"
"$py" -m src.fea.qualify_golden --config "$pilot_config" --suite scaling --output "$run_dir/reports/scaling.json"
"$py" -m src.data.run_golden_pilot --config "$pilot_config" --output "$run_dir/pilot"
```

Review every report before continuing. The pilot supports `--resume` with the same output directory and configuration, before the completion report exists.

```sh
"$py" -m src.data.select_golden_benchmarks --config "$pilot_config" --pilot-dir "$run_dir/pilot" --output "$run_dir/subsets"
"$py" -m src.fea.qualify_golden --config "$pilot_config" --suite cross-check --cells "$run_dir/subsets/cross-check.json" --output "$run_dir/reports/cross-check.json"
"$py" -m src.fea.qualify_golden --config "$pilot_config" --suite refinement --cells "$run_dir/subsets/refinement.json" --output "$run_dir/reports/refinement.json"
"$py" -m src.data.finalize_golden_pilot --config "$pilot_config" --pilot "$run_dir/pilot/pilot.json" --reports "$run_dir/reports" --target 20 --output "$run_dir/experimental.yaml"
"$py" -m src.data.run_golden_dry_run --config "$run_dir/experimental.yaml" --journal "$run_dir/dry.sqlite" --report "$run_dir/dry.json" --pre-release --attempts 20 --verify-replay
```

The example target of 20 and 20-attempt dry run are experimental plumbing checks. The full golden production command refuses pre-release configs, and the sealing command refuses pre-release datasets. The experimental generation command additionally requires a captured `environment.lock` (see the [handoff](hand-off.md#next-execution-path--provisional-pre-release)) and explicit attempt limit; use a separate staging directory.

```sh
"$py" -m src.data.generate_golden_pre_release --config "$run_dir/experimental.yaml" --journal "$run_dir/experimental.sqlite" --environment "$run_dir/environment.lock" --code-revision "$(git rev-parse HEAD)" --attempt-limit 200 --export "$run_dir/experimental_staging"
```

If the candidate or label yield is too low to export at least 10 accepted cells, retain the journal as experimental evidence. No automatic threshold relaxation is performed. The focused code checks now include `tests/test_golden_pilot_workflow.py` for evidence safeguards, stratified selection and independent geometry agreement. 36 focused tests passed and repository-wide Ruff passed. No FEA qualification or production runs were launched in this coding session.

### Remaining implementation and qualification

- Validate the actual FEniCSx and FFT solver behavior when authorized. The current source-path and signatures were reviewed, but numerical benchmark campaigns remain deferred.
- Qualified-release evidence aggregation and packaging commands are drafted. Rigorous full-scale time projection, quota shortfall redistribution and remaining G1–G12 qualification checks still need review and implementation. Sampled audit runners exist, with actual execution pending. The qualified-release prerequisites remain deferred under DL-6.
- Review the pilot's actual outcomes before selecting larger experimental target sizes and budgets. Complete full end-to-end dataset production, review and backup only after the relevant gates.


### Qualified release audit and packaging commands (deferred)

After a qualified dataset staging directory exists, the following new commands can generate sampled geometry, repeated solver, independent solver and regeneration reports. Run each separately with a fixed single-thread environment. Reports and licenses supplied for qualified packaging must be real and reviewed.

```sh
"$py" -m src.data.audit_golden_samples --root "$run_dir/golden_staging" --suite geometry --output "$run_dir/G2_sample.json"
"$py" -m src.data.audit_golden_samples --root "$run_dir/golden_staging" --suite repeatability --output "$run_dir/G5_repeatability.json"
"$py" -m src.data.audit_golden_samples --root "$run_dir/golden_staging" --suite cross-check --output "$run_dir/G5_cross_check.json"
"$py" -m src.data.audit_golden_samples --root "$run_dir/golden_staging" --suite reproduction --output "$run_dir/G9_sample.json"
"$py" -m src.data.golden_evaluation_manifest --root "$run_dir/golden_staging" --output "$run_dir/eval_inputs"
```

Packaging can assemble approved gate reports, owner-provided data-license and citation files, and evaluation artifacts by using `src.data.package_golden_release`. The command refuses pre-release configurations. The coverage report is exported at `qa/coverage.json`, including family/bin outcomes, property ranges and L7 warnings. Qualified-release gate reports and reviewer signoff remain outstanding.

### 2026-12-22 — owner-authorized Phase 1/2 numerical qualification

Run directory `outputs/golden_pre_release.ZEFM1X/`; the bounded DL-6 configuration and gates were preserved. Cube and five-family symmetry pass. All 15 scaling solves converge, but all three scaling criteria fail. The bounded geometry/FEA pilot completed in 605.77 s (213/500 separated, 15/15 convergence, 14/15 label acceptance, five experimental families). See [measured results](outputs/README.md#golden-v12-provisional-numerical-qualification--2026-12-22). The scaling gate blocks freezing and the integrated production-style dry run. Independent solver comparison and refinement are separate numerical diagnostics.

The independent cross-check completed in 988.80 s: all FFT load cases converged at both contrasts; only 1/5 representative cells passed the 5% tensor/per-invariant agreement gate. The 128³ refinement was interrupted at the owner's request after 286.70 s during a fine-grid CG solve. No refinement report or calibrated `hs_slack` exists. The owner directs local execution toward bounded 64³ computational readiness and reserves expensive qualification for servers. Scaling and cross-check failure block Phase 2 freeze and a production-style dry run.

**Parallel local smoke:** `configs/golden_local_smoke.yaml` and `src.fea.run_golden_local_smoke` are implemented and executed. Four independent single-thread workers completed the cube and five symmetry fixtures (6/6 pass, 79.88 s) and the 50-attempt pilot (37 separated, 5/5 converged and label-accepted, 50.21 s). Source and configuration IDs are recorded separately in `outputs/golden_local_smoke.I09RTb/`. The smoke configuration is barred from freezing by the finalizer. See [measured output](outputs/README.md#parallel-local-readiness-smoke--2026-12-22) and the [local/server runbook](hand-off.md#local-64-cubed-smoke-and-server-qualification).

### 2026-12-22 — local dataset readiness and numerical diagnosis

[Phase 2 readiness review](docs/PHASE0_2_DIAGNOSTICS.md) consolidates the current work and open scientific decisions. The real 64³ diagnostic run passed independent replay and HDF5 readback (9/20 accepted); a separate copied journal reached 10/25 and exported a complete 8/1/1 diagnostic split. Evaluation-manifest loading and strengthened stiffness/hash reconciliation passed. Two independent same-discretization hex8 comparisons agree with the primary solver to numerical precision. Scaling reference quantities have been derived explicitly, and the driver now reports directional and Hill diagnostics separately. The binding numerical gates remain open; no qualified production run or frozen configuration has been authorized by these diagnostics.

DL-7 corrects the directional modulus used in the BCC and octet scaling observables without altering the tolerances. Re-scoring the actual measurements still fails all three scaling criteria. The implemented fully integrated FFT comparison reduced the diamond-nodal Frobenius discrepancy from 17.2% to 7.24e-5 at 1e-6 void and 7.25e-7 at 1e-8. The corresponding maximum invariant errors are 1.30e-4 and 1.30e-6. Full representative comparison, finite-density reference applicability and server refinement remain unresolved. 51 focused tests and lint passed. See the [current scientific readiness checklist](docs/PHASE0_2_DIAGNOSTICS.md).

**Current server execution sequence:** [docs/SERVER_QUALIFICATION.md](docs/SERVER_QUALIFICATION.md) is the consolidated post-DL-8/DL-9 runbook. It supersedes the historical command examples above where they differ.

### Production readiness follow-up — approved numerical gates

- DL-8 approved: independent solid-only hex8 is the primary comparison at 1e-4 on all invariants and Kelvin Frobenius, with both fully integrated positive-void FFT diagnostics mandatory. Ten-cell reference comparison passed locally; full one-cell protocol passed including both contrasts. The required representative qualified-pilot comparison remains server work.
- DL-9 approved: exact x/y full-tensor laminate and rotation checks are mandatory (local 64³ passes); truss scaling is a mandatory reported diagnostic. Invalid pinch fixtures are excluded from FEA and reported. The simple-cubic slender study passed and BCC remained outside the prior asymptotic exponent criterion.
- Production scheduler now indexes durable attempts once and terminates when quotas are met. A new 25-attempt/10-accepted run passed exact replay, HDF5 readback and diagnostic export. Production now requires the frozen status, current source identity and the actual report hashes; release replay follows the original acceptance order for directional L8 checks.
- [Server qualification runbook](docs/SERVER_QUALIFICATION.md) gives the complete Phase 0 → Phase 2 freeze → Phase 3 command sequence. Converged capacity, full pilot/contrast/refinement, qualified 200-attempt dry run, release G1–G12 evidence and actual production remain server work. The local diagnostic cannot authorize these steps.

Final local follow-up: 56 targeted tests pass. The final laminate driver records its passing Kelvin rotation error (1.90e-13). Production refuses missing/changed source-bound reports and checks the Phase 0 file hash, exact dry-run report provenance and supported-bin capacity reconciliation. The actual full qualification and production remain pending server execution; no release gates have been claimed from the smoke evidence.

Release-audit code follow-up: G9 reports three deterministic ten-cell reproduction batches; G12 reconstructs train-only lookup and normalisation and selects twenty held-out cells for re-solves; G11 export includes planned/unfilled quotas, attempts and V3 failures by bin, unsupported bins, and a hash-checked Phase 0 capacity report for qualified output. The ten-cell final diagnostic export passed full geometry/label/split/readback audit, and its one held-out lookup reproduced exactly. Full-size sampled audits, capacity-limited shortfall behavior, independent clean-checkout reproduction, reviewer signoff and backups remain server qualification work.
