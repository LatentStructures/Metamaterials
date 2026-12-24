# Golden v1.2 server qualification runbook

The local workstation is for bounded 64³ computational checks. The full Phase 0 capacity run, qualified Phase 2 pilot, mesh sensitivity (128³ elements for the same 64³ geometry), and production belong on the allocated server. The approved contract includes DL-8 (same-physics independent solver) and DL-9 (exact laminate gates; truss scaling disclosed as a diagnostic). `DATASET_SCOPE.md` controls all scientific acceptance values. The hardware description in `HPC_CONF.md` must be rechecked against the allocated node; its GPU configuration for v1.0 is not a current execution plan.

## Allocation and environment

Use one CPU compute-node allocation per campaign, with one MPI rank per independent worker. Set the worker count from the actual allocation and memory, then freeze it in the pilot configuration and reuse it for the integrated dry run and production. FEA workers must each use one BLAS/OMP thread. Refinement is currently serial because its largest cells require much more RAM. No command below starts another heavy campaign concurrently. Slurm reservations and server access must be obtained separately.

From the synced repository root, with all source files and the repo-local environment present:

```sh
export MAMBA_ROOT_PREFIX="$PWD/.mamba"
py="$MAMBA_ROOT_PREFIX/envs/metamaterials/bin/python"
run_dir="$(mktemp -d "$PWD/outputs/golden_server.XXXXXX")"
mkdir -p "$run_dir/tmp" "$run_dir/reports"
export TMPDIR="$run_dir/tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
micromamba list -n metamaterials --explicit > "$run_dir/environment.lock"
"$py" -m pip freeze >> "$run_dir/environment.lock"
"$py" -m pytest tests/test_golden_geometry.py tests/test_golden_phase1.py tests/test_golden_pilot_workflow.py -q
```

Record `run_dir` and preserve the complete source tree during the campaign. A code change requires new code-bound qualification evidence. Set `workers` to the measured safe count within the Slurm allocation (e.g. start with 8 on a sufficiently provisioned node), and record it. Keep the identical worker count and one thread throughout the production-pilot path. Benchmark timing on the local workstation does not determine server throughput.

## A. Qualified Phase 0 capacity

```sh
"$py" -m src.data.probe_golden_capacity --counts 5000,10000,20000,40000 \
    --checkpoint "$run_dir/capacity.ckpt.json.gz" --output "$run_dir/capacity.json"
```

For a wall-time interruption resume with the same code, counts, checkpoint and `--resume`. If candidates completed and only final reporting remains, use `--resume --report-only`. Inspect convergence and the V4 fixture/threshold results. If the converged five-family capped capacity is below 2,000, run the conditional screening in a **new** checkpoint and output with `--screen-from "$run_dir/capacity.json"`. Set `capacity_report` to the accepted final capacity report (the five-family report or qualifying conditional-screen report) before the next command. An unsaturated report cannot authorize the qualified pilot.

## B. Qualified Phase 2 pilot

```sh
"$py" -m src.data.prepare_golden_pilot --draft configs/golden_phase1.yaml \
    --phase0 "$capacity_report" --workers "$workers" --threads 1 \
    --recipes-per-bin 100 --solves-per-family 30 --output "$run_dir/pilot.yaml"
"$py" -m src.fea.qualify_golden --config "$run_dir/pilot.yaml" --suite cube --output "$run_dir/reports/cube.json"
"$py" -m src.fea.qualify_golden --config "$run_dir/pilot.yaml" --suite symmetry --output "$run_dir/reports/symmetry.json"
"$py" -m src.fea.qualify_golden --config "$run_dir/pilot.yaml" --suite laminate --output "$run_dir/reports/laminate.json"
"$py" -m src.fea.qualify_golden --config "$run_dir/pilot.yaml" --suite scaling --output "$run_dir/reports/scaling.json"
"$py" -m src.data.run_golden_pilot --config "$run_dir/pilot.yaml" --output "$run_dir/pilot"
"$py" -m src.data.select_golden_benchmarks --config "$run_dir/pilot.yaml" --pilot-dir "$run_dir/pilot" --output "$run_dir/subsets"
"$py" -m src.fea.qualify_golden --config "$run_dir/pilot.yaml" --suite cross-check --cells "$run_dir/subsets/cross-check.json" --output "$run_dir/reports/cross-check.json"
"$py" -m src.fea.qualify_golden --config "$run_dir/pilot.yaml" --suite refinement --cells "$run_dir/subsets/refinement.json" --output "$run_dir/reports/refinement.json"
```

Read each report. Cube, symmetry, laminate/rotation, independent zero-void reference, both contrast solves, bounds and refinement completeness must pass. Publish the scaling diagnostic including failures. Select qualified family/bin decisions and a provisional target (within the contract cap based on supported-bin convergence); the first finalizer refuses infeasible targets. Continue only after gates pass.

```sh
initial_target=$("$py" - "$run_dir/pilot.yaml" "$run_dir/pilot/pilot.json" <<'PYCODE'
import json, math, sys, yaml
with open(sys.argv[1]) as stream:
    config = yaml.safe_load(stream)
with open(sys.argv[2]) as stream:
    pilot = json.load(stream)
capacity = [min(2000, config['capacity'][f], sum(config['capacity_by_bin'][f][str(b)]
            for b in pilot['details'][f]['supported_bins'])) for f in pilot['families']]
print(min(10000, math.floor(0.9 * sum(capacity))))
PYCODE
)
"$py" -m src.data.finalize_golden_pilot --config "$run_dir/pilot.yaml" --pilot "$run_dir/pilot/pilot.json" \
    --reports "$run_dir/reports" --target "$initial_target" --output "$run_dir/dry_config.yaml"
"$py" -m src.data.run_golden_dry_run --config "$run_dir/dry_config.yaml" --journal "$run_dir/dry.sqlite" \
    --report "$run_dir/dry.json" --attempts 200 --verify-replay
"$py" -m src.data.finalize_golden_pilot --config "$run_dir/pilot.yaml" --pilot "$run_dir/pilot/pilot.json" \
    --reports "$run_dir/reports" --dry-run "$run_dir/dry.json" --dry-config "$run_dir/dry_config.yaml" \
    --output "$run_dir/config_frozen.yaml" --evidence "$run_dir/pilot_evidence.json"
```

A final configuration must have `qualification_status: frozen`. A target lower than 2,000 or incomplete replay/time projection blocks the freeze. These commands have been exercised through bounded diagnostic variants locally; actual full-size sample evidence remains to be obtained on the server.

## C. Production and release

Only run after the qualified freeze and allocation. Preserve the evidence bundle next to the frozen config; production checks the source identity and report hashes before solving. Use the same environment and code revision. For Slurm wall-time continuation reuse the same journal with `--resume`.

```sh
"$py" -m src.data.generate_golden --config "$run_dir/config_frozen.yaml" \
    --journal "$run_dir/production.sqlite" --environment "$run_dir/environment.lock" \
    --evidence "$run_dir/pilot_evidence.json" --code-revision "$(git rev-parse HEAD)" \
    --export "$run_dir/golden_staging"
"$py" -m src.data.qualify_golden_release "$run_dir/golden_staging"
```

Run the sample audits in separate sequential invocations, preferably in a fresh shell with the same environment and single-thread settings:

```sh
"$py" -m src.data.audit_golden_samples --root "$run_dir/golden_staging" --suite geometry --output "$run_dir/G2_sample.json"
"$py" -m src.data.audit_golden_samples --root "$run_dir/golden_staging" --suite repeatability --output "$run_dir/G5_repeatability.json"
"$py" -m src.data.audit_golden_samples --root "$run_dir/golden_staging" --suite cross-check --output "$run_dir/G5_cross_check.json"
"$py" -m src.data.audit_golden_samples --root "$run_dir/golden_staging" --suite reproduction --output "$run_dir/G9_batches.json"
"$py" -m src.data.audit_golden_samples --root "$run_dir/golden_staging" --suite evaluation --output "$run_dir/G12_evaluation.json"
```

The G12 audit reproduces the train-only lookup and normalization over the held-out split and re-solves 20 selected stored test cells. The G11 coverage export includes quotas, bin attempts, V3 failures, unsupported bins and the bound capacity report. Full production-scale coverage and reviewed gate reports are still required. Run all G1–G12 audits as listed in `DATASET_SCOPE.md` and `PROGRESS.md`, record human review/sign-off, verify backup and package before sealing. Local smoke datasets and provisional configs cannot be sealed. Production launch and sealing require separate owner authorization.
