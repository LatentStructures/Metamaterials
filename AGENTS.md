# Repository guidance

## Ground rules

- Inspect `git status` first; preserve pre-existing changes and untracked files. Never reset, clean, commit, push, deploy, delete data, change system config, or launch GPU/FEA/production jobs without explicit approval.
- `docs/README.md` is the doc map and conflict resolution order; `DATASET_SCOPE.md` overrides `ROADMAP.md`/`BASELINE.md` on every dataset value. `configs/` is the sole source of hyperparameters. Current status and deferred run commands live in `PROGRESS.md` and `hand-off.md`.

## Environment and commands

- Repo-local micromamba env: `export MAMBA_ROOT_PREFIX="$PWD/.mamba"`, env `metamaterials` (Python 3.11), run from repo root. `fenics-dolfinx=0.11.*` is conda-forge only; `torch==2.14.0` is deliberately absent from `environment.yml` (install cu130 locally, CPU wheels in CI) and `ruff` is pip-installed in CI.
- No packaging config: `tests/conftest.py` puts the repo root on `sys.path`; entrypoints run as `python -m src.*`. `ruff.toml` pins an explicit rule set — do not loosen it to pass the gate.

```sh
export MAMBA_ROOT_PREFIX="$PWD/.mamba"
micromamba run -n metamaterials ruff check src tests scripts            # CI lint gate
micromamba run -n metamaterials python -m pytest tests -q               # full suite (~3.5 min; real FEniCSx + torch)
micromamba run -n metamaterials python -m pytest tests/test_golden_geometry.py tests/test_golden_phase1.py tests/test_golden_pilot_workflow.py -q  # focused v1.2
micromamba run -n metamaterials python -m pytest tests/test_physics_loss.py -q
micromamba run -n metamaterials python tests/smoke_test.py              # env DoD; script, 0 pytest items
```

- Dataset generation, the Phase 0 capacity probe, and `src.evaluate` are heavy: no concurrent heavy jobs, only one `src.evaluate` at a time (concurrent runs `MPI_Abort`), set `TMPDIR` for long runs. Probe `--resume` rejects a changed implementation fingerprint (only the completed legacy checkpoint is supported in `--report-only` mode); replay uses a separate SQLite journal.

## Two geometry code paths

- Legacy 32³ baseline: `src/geometry/lattice_families.py`, cubic/octet/gyroid, 3D `[E, relative_density, nu]` conditioning; `configs/dataset.yaml` is provisional legacy config. Entrypoints: `src.data.generate_dataset`, `src.train`, `src.sample`, `src.evaluate`, `src.export.export_stl`, `src.evidence`, `src.data.run_geometry_diagnostic`, `src.project_figures` (read-only figure regen).
- v1.2 64³ pilot helpers are deliberately separate and must not substitute for the legacy path: `src/geometry/golden_families.py` (five active families), `src/geometry/golden_similarity.py` (48-group translation/reflection), `src/validation/golden_geometry.py` (V1–V6), `src/validation/golden_acceptance.py`, `src/data/probe_golden_capacity.py`. Experimental sequence starts at `src.data.prepare_golden_pilot`, `src.data.run_golden_pilot`, `src.fea.qualify_golden`, `src.data.finalize_golden_pilot`, `src.data.generate_golden_pre_release`.
- Approved v1.2 conditioning is 4D `[log10 E_Hill, rho, nu_Hill, log10 A]`, but `src/config.py`, configs, model, and checkpoints enforce the 3D order via `check_conditioning_order`. Model adaptation is pending — do not silently change the 3D lock.
- Locked conventions: FEniCSx (`dolfinx`), not legacy `dolfin`; augmentation = 24 proper rotations, never mirrors; DDPM `T=1000`, DDIM 50–100.

## Pipeline invariants (easy to violate silently)

- `optimizer.grad_clip: 1.0` is required with Option-B physics loss (`lambda_1 > 0`); never `--resume-from` a run whose config lacked it — it diverged.
- Sampling V1f checkpoints requires `--train-config configs/train_baseline_v1f.yaml`; the default silently normalizes with wrong statistics.
- `--weights` selection is part of the result: V1 → `ema-0.9999`, V1f physics-on → `ema-0.9995`, V1f physics-off → `live`. Never select weights on held-out or off-manifold targets.
- `--mock-fea` is pipeline testing only; its stiffness labels are unphysical and must never be cited as FEA results.
- Off-manifold targets must scatter `nu` around each family's fitted `nu = f(E, rho)`; canonical set is `--nu-jitter 0.25 --seed 0 --with-family`. A uniform draw over the band creates unreachable targets.

## Data, artifacts, evidence

- `tests/fixtures/homogenization_golden.npz` is a checked-in FEA regression fixture despite `*.npz` being ignored — do not delete or regenerate it. `hand-off.md` and regenerable `*.pdf`/`*.svg` exports (including under `figures/`) are ignored; PNG figures and their source CSV/MD stay tracked.
- Rebuild V1f with `python scripts/derive_corrected_dataset.py --out-dir data/v1f` (copies audited labels, launches no FEA); EMA selection is `scripts/select_ema_weights.py`. Retired one-off scripts/orchestrators live in `baseline/` as reference only, not a supported clean-checkout path.
- `data/`, `data/v1f/`, and recorded runs are historical controls; `BASELINE.md` forbids reusing them as golden-dataset inputs or final training data.
- Cite current numbers from `outputs/README.md`; never cite `outputs/evaluate/` (stale 0.0%) or pre-periodic-filter legacy results. Config + seed + code revision + data identity define an experiment; keep matched comparisons on the same budget and protocol.
