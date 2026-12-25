# Golden Dataset and Baseline Plan

**Golden v1.2 status.** Local Phase 0–2 diagnostics are complete. Phase 3 production requires qualified server evidence and a verified configuration freeze. See the [Phase 3 entry checklist](PROGRESS.md#before-starting-phase-3).

> **Dataset-scope update (2026-11-08):** `DATASET_SCOPE.md` is the adopted specification for
> the replacement dataset and takes precedence over conflicting dataset-specific values in this
> plan. Existing datasets, derived datasets, checkpoints, and runs are historical controls only;
> none may contribute rows, labels, splits, or training weights to `data/golden/`. This plan still
> governs execution order, compute qualification, handoff, and the prohibition on production
> generation before review. For dataset-specific requirements, the standalone scope is the
> operative contract; this plan continues to govern the project work around that dataset.

This is the single execution plan for the new, clean baseline. We are rebuilding from scratch with no reuse of old configs, derived datasets, checkpoints, or runs. The old experiments remain controls only. The former three-construction restriction is removed. Complete the literature-informed construction pilot below, freeze the library, and only then generate the training dataset. Store supplemental pilot tables with the run artifacts and follow the required gates in `DATASET_SCOPE.md`.

## Execution Boundary: Plan, Challenge, Implement, Handoff

The current stage is **local implementation verification and server qualification preparation** under DL-6, DL-8 and DL-9 in `DATASET_SCOPE.md`. The time-budgeted local geometry diagnostic, bounded 64³ FEA pilot and diagnostic dataset workflow have run. Qualified capacity, full pilot evidence and final configuration freeze require the server campaign. Provisional pilot artifacts use dedicated output directories. Golden dataset generation follows qualified release capacity and the remaining gates. See `PROGRESS.md` for current status and `docs/SERVER_QUALIFICATION.md` for execution. Work proceeds in this order:

1. **Freeze the decision method first:** define what evidence chooses construction families, resolution, density support, solver tolerances, dataset size, training duration, and export acceptance. Freeze scientific invariants and leakage controls; set use-case performance thresholds only after the intended use and control performance are known.
2. **Challenge the specification before coding:** walk through edge cases and acceptance examples on paper or with tiny analytic calculations. Check periodic tiling, density reachability, symmetry assumptions, attainable targets, and data-split leakage rules. Record pass/fail questions and resolve them before implementation.
3. **Implement generators and checks:** code the selected constructions, audit metrics, FEA convergence controls, data schema, and training/sampling support only after the specification is reviewed.
4. **Qualify implementation locally:** run unit/property tests and risk-based qualification fixtures. If dataset-size or training-duration decisions cannot be made from those fixtures, prepare a bounded development-only sample to estimate coverage, solver cost, and learning curves. That sample is explicitly not the golden release and cannot enter the final model; no full-size generation is part of local qualification.
5. **Handoff for the server run:** prepare the resolved config, resource estimate, exact command, expected files, checksums, and stop conditions. The user launches the one production generation on the server only after reviewing that handoff.

“Foolproof” means the plan has explicit invariants, failure handling, and automated checks for known failure modes; it does not mean physical truth can be guaranteed without experiment.

## Goal

Create one immutable, reproducible dataset release that supports a trustworthy computational baseline with:
- A pilot-selected construction library with concrete periodic geometry definitions and measured feasibility/diversity
- A single dataset release (`data/golden/`) generated with construction-aware constraints and global deduplication
- Fresh comparative training for physics-on/off, with seed replication chosen to resolve uncertainty in the decision
- Evaluation that reports useful performance, known limitations, and verified candidate geometries
- A defensible choice between physics-on and physics-off based on clean data

**Release rule:** the one dataset path is `data/golden/`. Do not create sequential “final” releases or publish partially qualified artifacts. Pilot sweeps, qualification fixtures, and any explicitly bounded development-only learning-curve sample are temporary engineering evidence, not release data and not eligible for final model training. Freeze equations, parameters, data support, solver settings, and schema first; then perform the single production generation. Audit that artifact in place; repair code/configuration and rerun only if it fails before release. On release, make the dataset read-only and record cryptographic hashes. Any later change to scope or labels requires an explicit scientific reason and a new project objective, not routine iteration.

**Truth claim:** simulation labels are ground truth only for the specified periodic binary geometry, base-material law, and converged numerical discretization. No numerical dataset is “absolutely true” of a fabricated material without experimental calibration. If physical truth is required, select the printer/process/material, measure the solid-material properties, fabricate representative repeated-cell coupons, image as-built geometry, and compare measured elastic response with predictions. Until then report this as a numerically verified computational ground-truth dataset under stated assumptions.

If physics-on does not help on clean data, we accept physics-off as the baseline. That is a valid scientific result.

**Baseline scope:** this is a strong research baseline for the current project, not a production certification or a guarantee of physical performance. Do the smallest amount of work that establishes reliable data, a fair model comparison, honest evaluation, and a geometry export that matches its source. Broader construction searches, formal uncertainty studies, extensive physical testing, and manufacturing qualification are follow-up work unless the intended use specifically requires them.

---

## 1. Literature Review and Dataset Design Decision

There is no universally best construction family. Published comparisons show that relative mechanical performance depends on TPMS sheet-versus-solid interpretation and response direction; primitive, gyroid, Diamond, and IWP can differ substantially. A catalog of 17,087 periodic crystal networks demonstrates that the candidate space is far broader than familiar named lattices, and symmetry/topology can strongly affect directional moduli and Poisson response. These findings support a measured, complementary library rather than selecting a “winner” from names alone.

**Recommended dataset design for this project:** a balanced multi-family set of unique periodic 3D unit cells sampled over feasible density and shape ranges, with the full homogenized stiffness tensor as the authoritative label. Keep `[E, relative_density, nu]` for continuity with the current inverse-design model, while also storing the full 6×6 tensor, tensor-derived directional Young’s and shear moduli, directional Poisson ratios, and anisotropy descriptors. Preserve family and exact construction parameters as metadata.

**First library to evaluate (not pre-approved for full generation):**

| Group | Constructions | Purpose |
|---|---|---|
| Existing controls | cubic strut, octet-truss, gyroid sheet | Compare against prior work; retain only if they add useful unique coverage |
| TPMS additions | Schwarz-P sheet, Diamond sheet | Add mathematically explicit surfaces with distinct geometry and response |
| Network additions | BCC strut network, Kelvin/truncated-octahedron foam | Test a bending-dominated network and distinct foam-like cell against the octet |
| Optional candidate source | RCSR/EPINET periodic nets | Screen for a few symmetry-distinct networks; do not import thousands into the first dataset |

**Concrete construction definitions for the pilot:** use unit-period cell coordinates with `x,y,z` in radians. Schwarz-P is `F_P = cos(x)+cos(y)+cos(z)`; use the cubic-symmetry-preserving Diamond nodal approximation `F_D = cos(x)cos(y)cos(z)-sin(x)sin(y)sin(z)`. For both sheet candidates use the centered sheet `abs(F) <= t`; do **not** vary a level offset in this baseline because it can break symmetry and invalidate the scalar-property reduction. These are trigonometric implicit approximations, not exact minimal surfaces. BCC struts connect body-center nodes to the eight corner nodes through periodic images. Kelvin struts follow the edges of a space-filling truncated-octahedron network; define node coordinates, edge list, periodic edge images, and joint-radius rule explicitly. Keep parameter choices within the cubic elastic-symmetry class. Do not require every family to have a second continuous knob: vary only parameters that have a clear geometric meaning and pass the sensitivity test. The existing gyroid is the code reference for implicit sampling; the octet/cubic generators are references for periodic strut handling. See [level-set definitions used in a TPMS mechanical comparison](https://www.mdpi.com/2073-4360/14/21/4583).

**Periodic network definitions:** BCC struts use the torus nodes `corner=(0,0,0)` and `body=(1/2,1/2,1/2)`; connect the body node to the eight nearest periodic images of the corner node, with the same circular radius and a cubic-symmetric joint-radius rule. Kelvin foam is generated as the Voronoi edge skeleton of the BCC point lattice `Z³ ∪ (Z³+(1/2,1/2,1/2))`; compute a central Voronoi cell from a sufficiently padded finite set of sites, retain each unique edge modulo integer translation, and sweep equal-radius struts over the periodic edge graph. Verify graph equivalence after increasing the padding radius. This makes Kelvin a well-defined periodic network construction distinct from the BCC site-edge network.

**Property-label contract:** this baseline retains scalar conditioning `[E, relative_density, nu]`, so every accepted construction must be cubic-symmetric closely enough that replacing its measured tensor with the documented cubic projection cannot change any reported or targeted property beyond the use-case error budget. Keep the complete `6×6` tensor as the authoritative label, derive `E` and `nu` using the documented Voigt-Reuss-Hill cubic projection, and report the tensor’s cubic-symmetry residual and Zener anisotropy. Determine the allowable residual from the final property tolerances and propagated tensor error; do not adopt a universal percentage by habit. Reject or redesign any candidate that exceeds this budget; do not silently average genuinely anisotropic cells. A later anisotropic inverse-design dataset would need tensor conditioning and a separately reviewed scope.

In the manifest, name these reductions `E_Hill` and `nu_Hill`; model input fields `E` and `nu` are aliases for those explicitly defined scalar summaries. Document the engineering-shear Voigt convention and tensor-to-property calculation in the data card.

The production library size is not predetermined. Retain a construction only when its geometry is reproducible, its usable domain is adequate, and it adds meaningful geometric or property coverage that is not already supplied by the other families. If BCC and Kelvin are redundant, retain only the one with stronger measured utility; if P or Diamond adds no useful coverage, exclude it. Do not include generic topology-optimized random cells without a parameterization and manufacturing study.

**Dataset construction principles:**

- Match achieved-density distributions across families for fair comparisons, while preserving the target density domain and reporting where a family cannot reach it. Reject impossible targets instead of clipping them silently.
- Sample family and within-family parameters deliberately; deduplicate by exact voxel hash globally and audit near-duplicates separately.
- Require periodic percolation/connectivity in the infinite tiling, not merely connectivity of the cropped voxel cell. Check face periodicity, minimum feature thickness, and FEA success.
- Store full tensors and complete provenance. Do not reduce labels to scalar `E, ρ, ν` at data-generation time.
- Split by geometry hash and near-duplicate group, stratified by family and density. Add a held-out construction-family split only as a separate generalization evaluation.
- Use process-specific manufacturability thresholds. A voxel wall criterion is a geometric screen, not a printable minimum feature size until printer, material, and process are specified.

Public datasets and papers are references, not drop-in labels: large unit-cell catalogs and 2D datasets do not share our 3D voxelization, periodic filter, mesh, material, or FEA implementation. Build and own the final dataset from deterministic generators and the validated local solver.

Sources reviewed:

- TPMS comparisons across gyroid, primitive, Diamond, and IWP: [Mechanical attributes and wave propagation characteristics of TPMS lattice structures](https://doi.org/10.1016/j.mechmat.2022.104363).
- 17,087 periodic crystal-network constructions with homogenized mechanics, including octet and Kelvin examples: [Exploring the property space of periodic cellular structures based on crystal networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC7896306/).
- 22-family benchmark showing common-density matching, periodic percolation checks, and explicit cross-family evaluation (2D; protocol ideas only): [MetaXfam22 dataset and manuscript](https://zenodo.org/records/21597151).
- Public resource index for 3D isosurface and other metamaterial datasets: [MIT DeCoDE datasets](https://decode.mit.edu/datasets/).
- 3D conditional diffusion example using homogenized lattice/TPMS data and topology perturbations; augmentation is not equivalent to new FEA labels: [3D conditional diffusion and data augmentation](https://doi.org/10.1002/admt.202500293).
- Periodic symmetry-based dataset and validation practices (2D; not direct 3D training data): [Wallpaper Group-Based Mechanical Metamaterials dataset](https://doi.org/10.1038/s41597-025-06150-x).

These recommendations are a project-specific synthesis of the sources and repository audits, not a claim that any one topology is universally optimal.

## 2. What To Kill (Do Not Reuse)

| Item | Action | Reason |
|---|---|---|
| `runs/final_periodic_*`, `runs/baseline_clipfix_*`, `runs/baseline_physics_off` | Do **not** resume or train from. Only read for debugging if absolutely necessary. | Tied to old dataset composition and evaluation protocol. |
| `data/v1f/` (derived by filtering V1) | Do **not** use as the final base. | Band-aid solution - gives 100% valid rows at the cost of only 935 unique grids out of 2400. We want validity by construction. |
| Old EMA weights | Never load. Let multi-decay tracking + validation-based selection run from scratch. | Legacy single-decay failure is understood. |
| `--physics-ablation` assumptions | Test both with clean data. Don't assume the old direction holds. | Data quality was the bigger issue; direction may change. |

---

## 3. Phase 0: Audit Compute and Select Constructions (Blocking)

First collect cluster/environment facts below because the construction pilot includes real FEA. Then run the construction pilot. Both must finish before full dataset generation.

### 0A. Cluster and environment audit

Before writing Slurm scripts, collect hard numbers from the cluster. Run these on the master node:

```bash
# Slurm state
sinfo -o "%P %a %l %D %t %C %G"
scontrol show partition workq
squeue -u $USER

# GPUs and storage
nvidia-smi
pwd
df -h .
echo "SCRATCH=$SCRATCH WORK=$WORK TMPDIR=$TMPDIR"

# Environment
MAMBA_ROOT_PREFIX=$PWD/.mamba micromamba run -n metamaterials python -c "import torch, dolfinx, h5py, pyvista, skimage, numpy; print('OK'); print('cuda:', torch.cuda.is_available()); print('cuda_ver:', getattr(torch.version,'cuda',None))"
```

Also inspect `configs/dataset.yaml`, measure a representative FEA solve and mesh runtime, estimate pilot/full-dataset storage and wall time, and confirm whether the shared compute permits concurrent FEA workers. Use these facts to plan pilot and production jobs; do not guess Slurm resources.

### 0B. Construction pilot — required before full dataset generation

The generator currently supports only cubic strut, octet-truss, and gyroid. Keep them as controls. Screen Schwarz-P sheet, Diamond sheet, BCC struts, and Kelvin/truncated-octahedron foam as candidate additions, but do not commit to implementing all of them. First compare definitions and low-cost geometry/coverage evidence; implement only candidates that appear meaningfully different and useful. For each implemented family, document its equation or periodic graph, solid/void convention, joint treatment, parameter bounds, density inversion, and approximation. Confirm that each retained parameter actually changes geometry at fixed achieved density.

Run a deterministic, space-filling geometry study that covers parameter boundaries, interior regions, and known failure corners for each candidate family. Begin with feasible resolution candidates supported by the current code and compute budget (32³, 48³, 64³ are comparison points, not a mandated production choice); adaptively add resolutions or geometry samples where quantization, topology, or density inversion changes the decision. Compare matched continuous geometries and report density error, periodic face equivalence, infinite-tiling connectivity, finite contact, feature-size distribution in physical units, exact hashes, near-duplicate rate, unique yield, runtime, and mesh success. Profile solver cost, model memory, and training throughput. Select resolution from the accuracy/cost/coverage tradeoff: the lowest-cost setting that meets the downstream geometric and property error budget across the intended domain. Reject unreachable targets explicitly rather than clamping.

For each promising candidate, run a small, risk-based periodic FEA check covering its distinct geometric regimes. Add cases only when current evidence cannot support the include/exclude decision. Store all six load-case results, full tensor, symmetry/SPD checks, failure modes, and enough mesh/resolution sensitivity to show labels are stable for this baseline. Compare candidates at overlapping achieved densities. Record the evidence and rationale; this is a focused construction screen, not a search of the full topology space.

**Pilot gate:** no family enters the production config without deterministic generation, validated periodicity, stable parameterization, useful unique-grid yield, representative successful FEA, and evidence it expands geometry or property coverage. The project does not claim physical printability; manufacturing feasibility remains a simulation filter until a fabrication process is specified.

**Numerical-truth gate:** verify the homogenizer against analytical solutions that exercise the relevant deformation modes; cross-check representative cells using a second formulation where practical. Require tensor reciprocity/symmetry and positive-definiteness within solver-justified tolerances. Demonstrate mesh convergence and voxelization sensitivity on representative geometries. Set an error budget based on the intended property tolerances; production labels must be stable enough that numerical error does not change the baseline conclusions. Refine or reject geometries where it is not. Use the [periodic cellular-solid convergence study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10744720/) as a reminder that discretization and periodic boundary approximation affect effective tensors. All labels refer to the exact released voxel geometry and specified base material.

### 1.1 Adversarial Specification Checks

Resolve these checks before generator implementation. They test whether the proposed dataset definition is internally consistent, not whether a full dataset should be run.

| Risk | Required check | Pass condition |
|---|---|---|
| Hidden symmetry breaking | Apply the 12 proper tetrahedral rotations that define cubic elastic symmetry to candidate voxel masks; compare the FEA tensor with its cubic projection | Geometry meets the symmetry contract and projection error remains inside the downstream property error budget |
| Density inversion assumes monotonicity | Map the full parameter bracket at adequate resolution for every family and shape setting before selecting an inversion algorithm | Use a bracketed solver only on validated monotone intervals; unreachable plateaus are explicitly excluded |
| Voxel resolution changes the physical wall rule | Express minimum wall threshold in unit-cell length, not a fixed number of voxels; rerun the same continuous geometry at each candidate resolution | Same physical threshold and comparable decisions across resolutions |
| Periodic connectivity is confused with box connectivity | Use analytic face-, edge-, and corner-crossing fixtures plus tiled visual inspection; retain separate finite-contact/thickness checks | Periodic component count matches hand-derived fixtures; a one-voxel corner contact cannot pass thickness screening |
| Scalar labels are ambiguous | Compute the documented cubic Hill projection from the stored tensor and independently recalculate `E, nu` | Manifest/HDF5 scalar labels agree with recomputation inside propagated numerical precision and the frozen error budget |
| Numerical result depends on solver settings | Refine the same voxel geometry/FE mesh, tighten linear-solver tolerance, and compare a second implementation or independent reference on risk-stratified fixtures | Numerical uncertainty is too small to change a downstream pass/fail or ranking decision; no unresolved mode or solver warning |
| Duplicate leakage across splits | Group exact hashes and near-duplicate voxel masks before splitting; perform a post-split hash and similarity audit | Zero exact duplicates across splits; near-duplicate groups remain wholly within one split |
| Test targets leak construction/source cells | Build fixed targets only from the held-out split; keep a separate off-manifold set within physically reachable property ranges | No test geometry or label contributes to training normalization, weight/EMA selection, or filtering thresholds |
| “Manufacturable” is overstated | Keep geometric screening separate from process-specific manufacturing claims | No printable claim without named material/process and experimental calibration |

Near-duplicate screening must use a documented metric (e.g. normalized voxel Hamming distance), calibrated on pilot controls so it catches rasterization neighbors without merging distinct architectures. Select and freeze its threshold before dataset splitting; report sensitivity of group assignments to reasonable threshold changes.

### Current interface gap ledger

Read-only inspection of the current implementation found these concrete mismatches with the golden specification. They are implementation work for a later stage, not reasons to run the dataset now.

| Current interface | Gap to close after spec review |
|---|---|
| `src/geometry/lattice_families.py` dispatches only cubic strut, octet, and gyroid | Add the selected family generators behind a common parameterized interface and test periodicity/symmetry/density bounds |
| `src/fea/property_extraction.py` reduces any `C6` through cubic-averaged constants | Enforce cubic-symmetry residual before this reduction; preserve `C6` and explicitly label Hill-derived `E, nu` |
| FEA computes six macroscopic strain load cases on the voxel tetra mesh | Add refinement/tolerance reporting; current successful solve alone is not a convergence certificate |
| `src/data/dataset.py` loader returns voxels plus only the three-scalar condition | Add categorical family conditioning and retain stiffness/metadata in the training and sampling interfaces |
| Dataset writer stores family in fixed-width `S16` and a single generic `shape_parameter` | Use stable short family IDs or safe strings; persist every family-specific parameter and generator/config provenance |
| `src/validation` uses 26-neighbor periodic connectivity and a fixed voxel-count wall opening | Keep or revise the connectivity convention based on finite-contact tests; express feature thresholds in physical units and relate them to chosen manufacturing process before claiming printability |
| Current generation already groups exact voxel hashes before FEA and checks cross-split exact leakage | Preserve that behavior; add explicit global-coverage audit, near-duplicate grouping, persisted hash/group IDs, family-aware rejection accounting, and the frozen golden release contract |

These are actionable code gaps. Qualification must show each one closed before the server handoff.

**Formula-only spot check (planning stage, no meshing/FEA):** centered Schwarz-P and Diamond sheets sampled at 32³, 48³, and 64³ produced seven distinct masks for the seven requested density quantiles (0.10–0.60) at each resolution. Maximum quantile-to-achieved-density discrepancy was 0.47 percentage points for P and 1.14 points for D at 32³, and below 0.93 points at the higher resolutions. Both masks were invariant under the 12 proper tetrahedral rotations when threshold ties were handled with a numerical epsilon. The initially proposed four-term Diamond field failed this symmetry check and was replaced by the cited cosine-product minus sine-product nodal approximation. This supports keeping the corrected candidates in the pilot; it does not establish connectivity, wall validity, mesh success, or FEA accuracy.

For physical validation, calibrate the base material and name a fabrication process. Choose construction/density/orientation cases with a risk-based design of experiments and set replicate count from measurement uncertainty, expected variability, and the precision needed to distinguish model discrepancy from noise. Measure as-built geometry (micro-CT or another method with adequate resolution and traceability) and elastic response in enough independent directions to check the predicted tensor. Compare ideal-CAD and as-built-geometry FEA with measurements. If this experiment is out of scope, call the release a **numerically verified computational ground-truth dataset** and state its constitutive/material assumptions; do not call simulation output absolute physical truth.

**Expected short list:** retain a subset of cubic strut, octet, gyroid, Schwarz-P sheet, Diamond sheet, BCC strut, and Kelvin foam. Use the 17k crystal-net catalog only to identify a few promising graph candidates if these leave a clear gap; do not attempt to run the whole catalog through 3D FEA in the first baseline.

After selecting the library, update family IDs, generator tests, dataset and model configs, data-card schema, validation targets, and evaluation reports. Store family as explicit metadata and expose an optional family condition at sampling/training so users can request a construction; also support `any` for a mixed-family draw. Keep `[E, relative_density, nu]` property order unchanged.

---

## 4. Phase 1: Harden Dataset Generation (Fix At The Source)

We must prevent failures before meshing/FEA runs. All changes go into the single `data/golden/` generation.

### Required Changes

| Change | Rationale | Implementation Notes |
|---|---|---|
| **Family-aware feasible ranges** | Feasibility and useful density coverage vary by construction. | Derive floors/ranges from the new pilot for every selected family. Do not carry old-family floors over without measurement. |
| **Deduplication by voxel hash** | Current: ~1023 unique grids out of 2400. Wasting FEA on duplicates. | Hash the canonical voxel bytes, reject/resample on collision. Track globally across all splits before FEA. |
| **Periodic-consistent rasterization** | Zero-padding vs periodic boundary mismatch was fixed before. Cannot regress. | Verify `src/geometry/voxelize.py` uses periodic-consistent logic. |
| **Stratified over allowed ranges** | Don't stratify over a global range where a family cannot generate valid cells. | Stratify across selected family + feasible density buckets, with allocation based on unique valid yield and coverage. |
| **Track rejection reasons** | Need visibility into why cells are rejected to tune floors. | Log `attempts`, `accepted`, `rejected_floor`, `rejected_dup`, `rejected_filter` per family/split to generation log. |

### Output Requirements

`data/golden/` must contain:
- `dataset_{train,val,test}.h5` - same schema as loader expects
- `manifest.parquet` - with all metadata
- `data_card.md` - documenting generation process, floors, rejection stats
- Normalization stats stored (recomputed from this dataset)

**Schema requirements (locked):**
- Property conditioning order: `["E", "relative_density", "nu"]` (enforced); construction ID is a separate categorical condition
- HDF5 keys match the loader and store raw full `6×6` stiffness tensors as well as derived labels
- Tensors symmetric and SPD; derived directional properties agree with the tensor
- No NaNs
- Voxel files exist on disk
- No split leakage (bitwise identical grids must not cross splits)
- Stable family IDs are never truncated (current metadata uses fixed-width `S16`); either cap IDs at 16 UTF-8 bytes or replace the field with a safe variable-length string representation
- Store all named geometry parameters per cell (not only one generic `shape_parameter`), the construction equation/graph identifier, base-material constants, solver settings, and generator/config source hash
- Store the exact canonical voxel hash, near-duplicate group ID, geometric validity metrics, FEA convergence/refinement error, and any rejection history in the manifest

**Acceptance and sizing rules:**
- 100% of published rows pass every frozen hard gate; report attempted/accepted counts and every rejection reason. Do not set a minimum generation-yield requirement that incentivizes weakening criteria.
- 100% exact-unique grids in the published dataset because exact duplicates are rejected before FEA; report generation yield and near-duplicate rate separately
- Select dataset size and family/density allocation from measured feasible coverage, unique yield, FEA cost, and development-only learning curves. Add samples where uncertainty or coverage gaps remain; stop adding them when improvement in validation utility and uncertainty is smaller than its measured compute/storage cost across independent runs. Freeze the final count and allocation before production; never resize based on sealed-test performance.

The development-only learning-curve sample is created in adaptive batches solely to answer the unresolved sizing/allocation questions. After each batch, update coverage, uncertainty, and marginal utility per unit cost; stop when those decisions are stable enough to freeze, or record that the available evidence cannot justify a production size. Do not turn this planning sample into successive release versions.

---

## 5. Phase 2: Fresh Training Matrix (From Scratch)

After `data/golden/` passes the full pre-release audit and has checksums recorded, train from scratch with new run directories. No checkpoints reused.

Update the model and sampler to accept a categorical construction ID alongside `[E, relative_density, nu]`, so a sample can explicitly request a family. The `any` mode selects a family according to a documented sampling distribution and then conditions on it. Ensure checkpoints store the family map and fail loudly on a map mismatch. Keep an ablation without the family condition only if compute allows; it will quantify whether the mixed-family model benefits from explicit control.

### Training Matrix

| Run Directory | Config | Notes |
|---|---|---|
| Physics-off control | Frozen training config and seed schedule | Required comparator. |
| Physics-on candidate | Same data/schedule/compute budget; physics term varied as the planned intervention | Compare against physics-off; do not assume benefit. |
| Seed replication | Add independent seeds until the uncertainty in the model comparison is sufficient for the decision | Replication count is determined by variance and decision precision, not a fixed two-run convention. |

### Non-Negotiable Requirements

- `grad_clip: 1.0` enforced
- EMA policy selected on validation from a predeclared, resource-aware candidate set; compare live weights as a control
- bf16 if available
- Train to a predeclared validation-based stopping rule; log learning curves and compute so training duration is evidence-based rather than inherited from a legacy run
- Log to TensorBoard/W&B as configured
- Checkpoint at reasonable intervals
- **Zero non-finite values** - stop and debug if any NaN/Inf appears
- Use A100 nodes from `workq` partition (not master for full training)

---

## 6. Phase 3: Strict Evaluation (New Outputs Only)

All evaluation goes to new directories. Nothing is overwritten.

### Protocol

1. **Checkpoint/EMA selection** - Use only validation. Compare a predeclared set of live/EMA candidates using validity, target accuracy, diversity, and uncertainty with the same denominator. Pick using the predeclared utility and tie-breaking rule. Write the choice and full comparison to `outputs/ema_validation_golden/<run>_weights.json`. **Never** use held-out or synthetic test results for selection.

2. **Held-out Evaluation** - Create fixed unseen target sets stratified by selected family and feasible density range. Evaluate per-family-conditioned sampling, plus the documented `any` mode, with consistent seeds and multiple draws; keep a sealed test subset untouched until final reporting.

3. **Support-boundary evaluation** - Use a corrected target builder and label each target as in-support, near-boundary, or extrapolative using train-only support analysis plus physical feasibility. Choose enough draws per target to estimate validity/diversity uncertainty at the precision needed for the decision; do not select an arbitrary draw multiplier.

4. **Full FEA path** - Every candidate reported as successful must pass real FEA homogenization and hard geometry checks. Track all attempts and failure reasons. A dataset label may not be published without a successful qualified solve; isolated candidate failures remain visible failures, while clustered/systematic failures stop the evaluation for diagnosis.

5. **Full disclosure** - Report all-draw and physically feasible target subsets, with uncertainty intervals. Stratify by each construction and empirically meaningful regions of density/support, and by failure reason. Include unsupported/unsatisfiable targets explicitly; do not force fixed density cutoffs if the observed regimes differ.

**Output:** All results in `outputs/golden_acceptance/`

---

## 7. End-to-End Qualification Plan: Dataset to Manufacturing File

This is the required qualification chain for the baseline model. A pass at one stage does not waive later stages. Separate software verification (did we implement the intended equations?), numerical verification (did the solver converge?), model evaluation (does the model meet its design task?), physical validation (does reality match the modeled system?), and uncertainty quantification (UQ). The current project can qualify the first three computationally; it cannot claim physical validation until representative parts are fabricated and measured.

### 7.1 Intended use and claims

Before final design freeze, state the intended use: generate periodic, cubic-symmetry unit-cell geometries for target effective elastic summaries under a specified linear-elastic base material and periodic homogenization setup. Explicitly exclude fatigue, plasticity, buckling, impact, thermal response, process-induced defects, and real-world printability unless separately studied. Scalar conditioning is only valid for constructions that meet the frozen cubic-symmetry criterion; it does not support arbitrary anisotropic design.

Use V&V language consistently: verification checks equations, code, and numerics; validation compares predictions with experimental observations for the intended use; UQ reports uncertainty from inputs, discretization, solver, training, sampling, and measurement. This follows the framework in [ASME V&V 10](https://www.asme.org/codes-standards/find-codes-standards/standard-for-verification-and-validation-in-computational-solid-mechanics) and [ASME VVUQ 10.2](https://www.asme.org/codes-standards/find-codes-standards/the-role-of-uncertainty-quantification-in-verification-and-validation-of-computational-solid-mechanics-models). These are guidance frameworks, not a claim of formal certification.

### 7.2 Dataset generation and numerical labels

Before production generation, freeze and hash the complete generation specification: source revision, generator equations/graphs, parameter bounds and units, random-number algorithm/seeds, voxel sampling convention, base-material law/parameters, FEA code and solver tolerances, mesh/refinement policy, validation thresholds, schema, split protocol, and software environment. Every row must be reproducible from its immutable parameter record or retain its exact source voxel file and hash.

For each geometry retain the original binary voxel field as the authoritative digital design. Record requested and achieved density, family and parameters, geometry checks, periodic connectivity/contact metrics, minimum feature metrics in physical units, all six load-case outputs, raw full tensor, scalar reductions, solver status, convergence/error estimate, runtime, and stable reason codes for every rejected attempt. No rejected row may disappear from attempt accounting. Dataset acceptance is 100% pass of frozen hard gates; generation yield is a reported efficiency metric, not a reason to weaken gates.

Use predeclared split groups: exact duplicates and near-duplicate groups stay in one partition. Freeze train, validation, and sealed test identities before training; fit normalization and preprocessing on train only. Use a grouped, stratified split over construction family and achieved-density ranges. Add leave-one-family-out only as a separate transfer test. Keep test geometries and labels out of training, normalization, early stopping, EMA selection, threshold tuning, and model selection. Persist split IDs and a machine-readable leakage audit.

Independently recompute derived scalar properties from `C6`; check finite values, symmetry, positive definiteness with documented tolerance, material scaling, periodic-face equivalence, density agreement, and hashes. Analytical benchmarks verify the solver implementation; a second solver/formulation on a fixed representative subset checks implementation independence. Mesh and voxel convergence must be reported separately: refining the FE mesh on a fixed voxel geometry cannot recover geometry lost to voxelization. Use paired refinement and a predeclared tensor error norm; refine until tolerance is met or reject the row. Report a per-row error estimate; solver success alone is not a convergence certificate. Periodic homogenization studies note that discretization and periodic boundary approximation affect effective tensors ([example study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10744720/)).

### 7.3 Model training and evaluation

Establish one simple control on the same partitions (prefer conditional nearest-neighbor retrieval or a small parameter-to-property model, depending on available metadata). The diffusion model is useful only if it improves the target-design task without an unacceptable loss of validity or diversity.

Freeze the development protocol: config/code/data hashes, seed, optimizer/schedule, loss terms, checkpoint cadence, selection rule, and software/hardware. Choose checkpoints and EMA only on validation. Start with one run per model arm; repeat with another seed if training is unstable or the comparison is too close to call. Never use the sealed test set for model, EMA, sampling, threshold, or target-feasibility choices. Keep physics-off as a real control; a falling physics loss does not validate that term.

Evaluate candidates with a frozen pipeline. Retain every draw and report rejection reasons; use fixed targets/seeds and enough repeats to avoid a single lucky sample driving the result. Report per-family and `any` behavior, target error, validity, diversity, duplicates, and coverage over the intended feasible range. Report all-draw denominators and label infeasible/out-of-support targets clearly. Calibration, perturbation robustness, and detailed novelty analysis are useful extensions, but are not required for the first baseline.

Treat generated geometry as a proposal. Recompute density and geometry checks from each voxel grid, run the actual FEA solver on every reported candidate, and compare achieved properties with target and frozen tolerances. Keep the raw proposal, selected geometry, FEA output, and decision record linked by stable IDs and hashes. Any repair or postprocessing changes the geometry and invalidates its former property label; rerun checks and FEA after the change.

### 7.4 Geometry-to-STL/3MF qualification

Export is a separately checked transformation. Define physical unit-cell edge length `L` and units before export. Voxel pitch is `L / resolution`; record axis order, origin, surface extraction method, smoothing, and replication/cap operation. STL is the required baseline deliverable; because STL does not reliably carry units, store scale and units in its manifest/sidecar. Add unit-aware 3MF only if it fits the receiving toolchain and does not delay the baseline. See the [3MF specification](https://3mf.io/spec/) for the optional richer handoff format.

Every export must declare which object it represents:

- **Periodic unit cell:** one cell for simulation/repetition; it may be open at periodic cut faces and must not be described as a closed printable part. Record tiling vectors and cell dimensions.
- **Finite coupon or assembly:** a specified cell count in each direction plus an explicitly designed exterior boundary/cap/skin and attachment features. A bare tiled block padded with void can be watertight, but that alone does not establish load introduction, boundary integrity, or a functional coupon design.

Before acceptance, verify finite coordinates, nonzero triangle areas, consistent outward normals and positive signed volume, no self-intersections or unintended disconnected shells, manifold/watertight status when closure is required, expected bounding box/scale/cell count/volume, minimum wall or strut size after surfacing, and successful reopen/import in an independent mesh reader or target slicer. Re-voxelize the mesh at source resolution and compare against the original design using a frozen occupancy and density tolerance; report surface-to-voxel discrepancy. Smoothing is disabled by default for qualification; if enabled, quantify its geometry and property effects. Revalidate after any repair, scale, transform, or slicer operation. Watertightness alone is insufficient.

The export manifest binds each file to source sample and voxel hashes, checkpoint hash, target, selected weights, sampler seed/settings, FEA report, physical scale/units, construction ID, export tool/version, and final file SHA-256. Fail closed on an invalid or unverified candidate; do not fall back quietly to an unverified raw-sampling manifest. Inspect the actual export path before freezing: the Python API currently defaults to one tile while the CLI defaults to two, so callers can produce different objects by omitting an option. Require an explicit object mode and replication/capping specification.

### 7.5 Physical validation and manufacturability (follow-up unless needed for the claim)

Generic voxel thickness/overhang screens are not printability certification. For this computational baseline, state material assumptions and avoid physical-performance claims. If the goal later includes printing or physical accuracy, choose the process/material/build orientation, derive limits from capability data, and validate representative coupons using measured as-built geometry and mechanical tests. NIST identifies internal geometry, defects, dimensional metrology, and material variability as qualification challenges ([NIST overview](https://www.nist.gov/programs-projects/additive-manufacturing-part-qualification)).

### 7.6 End-to-end gates and stop conditions

Every gate needs auditable evidence and an owner/reviewer. A failure blocks progression; do not change criteria after seeing test results.

| Gate | Required evidence | Stop condition |
|---|---|---|
| Geometry and dataset | Deterministic selected generators; feasible support; valid periodicity; complete labels/provenance; no split leakage | Any selected construction or published row violates a correctness invariant |
| FEA labels | Analytical verification, representative refinement/cross-check, stable tensor and derived-property checks | Numerical error can change the intended property conclusion, or a published label failed its solve |
| Model comparison | One simple control, validation-only selection, held-out results and all-draw failure accounting | Test contamination, unexplained instability, or model does not help the intended task over the control |
| Candidate and STL | Recomputed candidate geometry/FEA; declared object and units; mesh sanity; source-to-export comparison | Wrong scale/object, invalid required closure, or geometry mismatch |
| Reproducibility | Config/code/data/environment hashes and a clean rerun of the chosen baseline path | Baseline artifacts cannot be traced or reproduced |
| Physical claims (optional) | Process-specific limits and representative build/test evidence | Do not claim printability or physical accuracy without this evidence |

The user-facing handoff stops before the production dataset/server run. It includes the frozen configuration, deterministic local qualification results, server resource estimate, one production command, output inventory, runtime/storage estimate, monitoring checkpoints, retries that cannot alter scientific criteria, and abort rules. Production starts only after review.

### 7.7 Risk register and required mitigations

| Failure mode | Simple mitigation |
|---|---|
| Invalid/unreachable constructions or labels | Screen families and feasible ranges before production; exclude failed rows without relaxing rules |
| Solver/discretization error | Check representative analytical cases and refinement; reject labels whose error can change conclusions |
| Duplicate leakage or missing provenance | Group duplicates before splitting; hash source data/configs and audit splits |
| Invalid or unsupported model samples | Report all draws and reasons; recheck geometry and FEA before calling a candidate successful |
| STL scale/topology/source mismatch | Declare units/object type; check mesh and compare it with its voxel source |

Required release documentation: a concise dataset/model card, evaluation summary, candidate/export manifest, configs and code revision, artifact hashes, and reproduction instructions. Include intended use, assumptions, splits, metrics/denominators, and known limitations. Expanded digital-thread and qualification records are follow-up work unless manufacturing use requires them.

## 8. Gates For A Clean Baseline

These are the bars to meet before calling this a clean, defensible baseline.

Do not use a universal pass percentage, R², dataset row count, iteration count, or fixed sample count as the definition of “best.” Before the final dataset or sealed test, define the intended design utility: what property error is acceptable, which geometries must be covered, what failure probability is tolerable, and what compute/manufacturing costs matter. Derive thresholds from that use case, the verified solver uncertainty, and control baselines, then freeze them. If the intended use has no quantitative tolerance yet, report measured performance and tradeoffs without declaring the model fit for purpose.

Optimize the end-to-end system, not each stage in isolation: the objective is useful, diverse, FEA-verified designs that meet the intended property and manufacturing constraints at an acceptable computational cost. Treat correctness, traceability, and no-leakage as hard invariants; compare performance/cost tradeoffs on a Pareto basis unless the intended use supplies defensible priorities for combining them. Do not choose a larger dataset, more complex model, higher resolution, or extra construction family unless measured benefit justifies its cost or closes a required coverage gap.

| Decision area | Evidence to report | How the project decides |
|---|---|---|
| Dataset sufficiency | Coverage maps, unique/near-duplicate yield, solver uncertainty, cost, learning curves over nested development subsets and independent seeds | Add data in under-covered/high-uncertainty regions. Stop when marginal improvement in predeclared validation utility and uncertainty is smaller than marginal cost, and coverage is adequate for intended use. Freeze size before production. |
| Geometry library and resolution | Geometry diversity, feasible support, density/feature quantization, periodic integrity, solver convergence, memory/runtime | Choose the smallest set and least expensive resolution that preserve required coverage and stay within geometric/property error budgets. Remove redundant families; add a family only to close a measured gap. |
| Property matching and validity | All-draw validity, property-error distributions, target tolerance success, uncertainty intervals, per-family/per-support-region results, control baselines | Compare against intended-use tolerances and the strongest simple control. Report failure probabilities with uncertainty; do not optimize a single R² or condition only on successful draws. |
| Generalization | In-support, support-boundary, and held-out-family results; explicit extrapolation labels | Claim only the domains where evidence supports performance. Unsupported regions remain unsupported, even if aggregate metrics look strong. |
| Training duration and checkpoints | Validation learning curves, convergence/stability, compute cost, seed-to-seed variation | Stop when predeclared validation utility has plateaued within uncertainty and further compute does not change the checkpoint decision materially. Test data never chooses duration. |
| Data/label integrity | No exact or grouped near-duplicate leakage; finite labels; tensor reciprocity/SPD; derivation checks; per-row convergence record | Hard pass/fail invariants: violations block release or affected-row inclusion. No performance tradeoff can waive them. |
| Candidate verification | Every reported design's recomputed geometry, FEA result, target error, support status, and unique/hash record | A candidate is successful only when it meets frozen intended-use tolerances and all geometry/solver checks; report every attempted draw and failure reason. |
| Training stability and reproducibility | Nonfinite event log, complete configs/code/data/environment hashes, deterministic rerun comparison | Any unexplained nonfinite behavior or irreproducible artifact blocks a baseline claim until resolved. |
| Diversity and novelty | Duplicates, near-duplicates, within-target diversity, novelty versus training, per-family coverage | Select based on useful, distinct candidates that meet property goals; do not present only the best sample. |
| Export fidelity | Source-to-mesh occupancy/volume/scale comparison, topology/manifold checks, independent import and slicer inspection | Accept only the declared object type (unit cell or finite part) with correct units, dimensions, geometry, and verified mesh properties. |
| Physical validity | Process-specific limits, calibrated material, replicate test evidence and measurement uncertainty | Make physical-performance or printability claims only within the experimentally validated domain. |

**Decision rule:** Keep the physics term only if a predeclared, uncertainty-aware comparison shows that it improves intended-use utility over physics-off without unacceptable losses in validity, diversity, or cost. Otherwise select physics-off. Correctness and measured utility decide; the presence of a physics loss is not itself evidence of quality.

---

## 9. Execution Order

1. Complete intended-use, claims, material, units, and target-domain specification.
2. Finish a focused construction screen and cluster/FEA resource audit.
3. Prototype only promising candidate geometries; implement and qualify a family only if evidence shows it adds useful coverage.
4. FEA-audit finalists, freeze the family library, and close numerical-method and schema gaps.
5. Implement and locally qualify the deterministic pipeline, including fixed solver/export fixtures; do not generate training data.
6. Review and approve the server handoff package. Only then generate the single `data/golden/` release, audit it in place, checksum, and freeze.
7. Train the physics-on/off comparison from scratch; extend independent seeds and training duration only as needed to resolve validation uncertainty under the frozen stopping rule.
8. Select weights on validation only, run strict held-out and off-manifold FEA evaluation, verify candidates, then qualify STL/3MF exports.
9. Reproduce from clean checkout, document results/caveats, perform physical validation if claims require it, and obtain team/supervisor review.

---

## Notes

- Quality > nominal count. The production set is unique by construction; size follows the FEA resource audit and measured model behavior.
- All paths, configs, and run directories must be new - no carryover from old broken state.
- Maintain full traceability: log rejection reasons, document generation constraints, record EMA selection rationale.
- Keep the conditioning order invariant `["E", "relative_density", "nu"]` across everything.
- The corrected periodic proxy is in place; we test it fairly on clean data.
