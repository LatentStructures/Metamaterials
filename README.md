# Metamaterials

Physics-informed conditional diffusion for inverse design of synthesizable mechanical metamaterials (voxel + 3D U-Net + FEniCSx homogenization).

**Complete project reference:** [PROJECT_REFERENCE.md](docs/PROJECT_REFERENCE.md) explains the scientific foundations, project history, legacy models and experiments, active dataset design, implemented qualification pipeline, current evidence and next steps in a single detailed document.

**Current results:** see [`outputs/README.md`](outputs/README.md) for the corrected-proxy V1 and V1f results and their supporting artifacts. The best-performing corrected arms are the physics-off controls (94.0% held-out validity for both datasets); physics-on results and trade-offs are reported alongside. The older 92.0%/97.2% results are historical and use the retired zero-padded proxy. Full interpretation is in [`PROJECT.md`](PROJECT.md); the runbook is [`RUN-BASE.md`](RUN-BASE.md).

**Replacement dataset:** [`DATASET_SCOPE.md`](DATASET_SCOPE.md) is the active v1.2 contract and takes precedence for dataset-specific decisions in [`BASELINE.md`](BASELINE.md). The Phase 0 local diagnostic is closed under DL-6 (2026-12-20). It retained 1,560 cells from 16,000 attempts at 64³. The bounded provisional pilot and local 64³ dataset export smoke have run. The corrected same-physics independent comparison and exact laminate verification have passed bounded local tests; qualified server-scale evidence remains open. See the [server qualification runbook](docs/SERVER_QUALIFICATION.md). See [PROGRESS.md](PROGRESS.md) for the checklist and exact deferred run commands, the [handoff](hand-off.md) for execution, and the [exit checklist](docs/PHASE0_2_DIAGNOSTICS.md) for evidence. Qualified release capacity and production filter calibration remain outstanding.

**Local verification:** the [Phase 0–2 audit](docs/PHASE0_2_DIAGNOSTICS.md#local-audit-completion-and-runtime-workflow-2026-12-22) records repository cleanup, regression results and the fresh 64³ numerical and integrated dataset checks. The [measured local campaign](outputs/README.md#2026-12-22-final-local-phase-02-audit-campaign) records the successful independent replay and ten-cell diagnostic staging audit.

**Research direction:** [`RESEARCH.md`](RESEARCH.md) defines the post-baseline research question, evidence-based novelty boundaries, proposed tolerance-robust design workflow, evaluation protocol, gates, and publication deliverables. The robustness method remains a hypothesis until the matched-budget experiment supports it.

## Setup

`ROADMAP.md` is the binding spec — read Section 1 (tech stack) and Section 2 (repo structure) before touching code.

1. Install `micromamba` (conda-forge toolchain; dolfinx has no reliable PyPI wheel, so `uv`/pip can't install FEniCSx):

   ```sh
   curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
   install -m 755 bin/micromamba ~/.local/bin/micromamba
   ```

2. Create the environment. For a repo-local env (gitignored via `.mamba/`):

   ```sh
   export MAMBA_ROOT_PREFIX="$PWD/.mamba"   # keep the whole env inside this repo
   micromamba env create -f environment.yml
   ```

   Otherwise use your default conda root prefix and plain `micromamba env create -f environment.yml`.
3. Install PyTorch with CUDA (CUDA wheels are machine-specific, so torch is installed separately rather than pinned in `environment.yml` — adjust `cu130` to your driver's CUDA major version):

   ```sh
   micromamba run -n metamaterials pip install "torch==2.14.0" \
       --index-url https://download.pytorch.org/whl/cu130
   ```

   Verify GPU: `micromamba run -n metamaterials python -c "import torch; print(torch.cuda.is_available())"` must print `True`.
4. Smoke test (env + FEniCSx working end-to-end):

   ```sh
   micromamba run -n metamaterials python tests/smoke_test.py
   ```

## Historical baseline usage

All commands below run from the repo root. Prefix them with
`MAMBA_ROOT_PREFIX=$PWD/.mamba` if you created the repo-local env (see above).
Every run is reproducible from a single config file plus a fixed seed.

```sh
# 1. Build the labeled dataset (FEA homogenization + HDF5 splits + manifest).
#    Writes data/dataset_{train,val,test}.h5, data/manifest.parquet, data/data_card.md.
#    The parameterized geometry run keeps its own checkpoint (dataset_v2), so
#    it never overwrites an earlier run's checkpoint.
micromamba run -n metamaterials python -m src.data.generate_dataset configs/dataset.yaml
#    --mock-fea is pipeline testing ONLY (unphysical placeholder stiffness).

# 2. Train the conditional DDPM (logs to W&B or TensorBoard).
#    Defaults to configs/train_baseline.yaml + configs/model_baseline.yaml,
#    which fits the 8 GB GPU at batch_size 32 (validated by the 30k run).
micromamba run -n metamaterials python -m src.train
#    Flags: --train-config, --model-config, --overfit N (10-sample architecture
#           test), --max-iterations N, --resume-from <ckpt.pt>, --run-dir <dir>.
#    Run the zero-physics ablation with --physics-ablation (tags the run
#    `abl_physics`); the default config trains with Option B at lambda_1=0.05.
#    `optimizer.grad_clip: 1.0` is required — without it the physics gradient
#    diverges.

# 3. Sample from held-out targets (CSV columns: E, relative_density, nu).
#    The 50 held-out acceptance targets live in data/targets_test_50.csv.
#    For the off-manifold control, regenerate the 108 in-between targets with
#    `python -m src.data.build_synthetic_targets` (writes data/targets_synthetic.csv).
#    Its `--nu-jitter` (default 1.0) scales the scatter around each family's fitted
#    nu = f(E, rho) relation; do NOT draw nu uniformly over the band — that produces
#    physically unreachable targets (fixed 2026-10-20; see PROJECT.md section 8).
#    The canonical repo target set uses `--nu-jitter 0.25 --seed 0 --with-family`.
#    Flags: --steps N (DDIM 50-100), --n-per-target N, --seed N,
#           --weights {ema,ema-0.999,ema-0.9995,ema-0.9999,live} — default is live.
#           For corrected-proxy headline reproductions, use the sampler weights
#           selected on validation and listed in RUN-BASE.md. Do not select weights
#           on held-out targets. `--export-stl`
#           (quick surface dump; it does NOT rank or check watertightness).
micromamba run -n metamaterials python -m src.sample \
    --checkpoint runs/<run>/ckpt.pt --targets targets.csv

# 4. Re-homogenize every sample with real FEA, apply the synthesizability
#    filter, and report reconstruction error (outputs/evaluate/).
#    Run ONE evaluation at a time: each spawns 8 heavy PETSc workers, so two
#    concurrent runs abort with MPI_Abort. `--samples-dir` / `--out-dir` override
#    the config; `--no-filter` skips the filter.
micromamba run -n metamaterials python -m src.evaluate

# 5. Export top-N validity-passing candidates to STL (outputs/export/).
#    The surface is padded with void so it closes, giving watertight STLs as
#    ROADMAP 4.7 requires. --tiles N replicates the cell N times per axis
#    before surfacing; N=2 writes a printable 2x2x2 block instead of one cell.
micromamba run -n metamaterials python -m src.export.export_stl \
    --samples-dir outputs/evaluate --out-dir outputs/export --top-n 5

# Tests (FEA benchmarks, dataset loader, geometry, models, losses, export)
# and lint (rule set in ruff.toml).
micromamba run -n metamaterials python -m pytest tests
micromamba run -n metamaterials ruff check src tests scripts/derive_corrected_dataset.py scripts/select_ema_weights.py
```
