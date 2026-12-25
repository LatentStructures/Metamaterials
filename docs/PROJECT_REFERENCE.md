# Metamaterials project — complete reference

**Version and status.** December 23, 2026. This is an integrated explanation of the project's motivation, scientific methods, original baseline, measured experiments, subsequent redesign, implementation, local verification and planned server work. The original 32³ baseline and the active 64³ dataset project are both covered. The latter is locally verified within the completed audit scope and awaits qualified server execution.

The explanation follows the repository record. Historical measurements are tied to the configurations and experimental protocols that produced them. Proposed experiments and unmeasured decisions are identified as such. The binding dataset requirements remain in [DATASET_SCOPE.md](../DATASET_SCOPE.md), and the latest measured results are indexed in [outputs/README.md](../outputs/README.md). This reference explains those requirements and results in context.

## Contents

1. [The project in one page](#1-the-project-in-one-page)
2. [Scientific foundations](#2-scientific-foundations)
3. [How the project evolved](#3-how-the-project-evolved)
4. [The original baseline dataset](#4-the-original-baseline-dataset)
5. [Finite-element labels and validation](#5-finite-element-labels-and-validation)
6. [The diffusion model and training pipeline](#6-the-diffusion-model-and-training-pipeline)
7. [The physics-informed loss](#7-the-physics-informed-loss)
8. [Historical experiments and findings](#8-historical-experiments-and-findings)
9. [Why the dataset was redesigned](#9-why-the-dataset-was-redesigned)
10. [The active v1.2 geometry and acceptance contract](#10-the-active-v12-geometry-and-acceptance-contract)
11. [Phase 0 capacity and calibration](#11-phase-0-capacity-and-calibration)
12. [Phase 1 solver and validation implementation](#12-phase-1-solver-and-validation-implementation)
13. [Phase 2 pilot and numerical qualification](#13-phase-2-pilot-and-numerical-qualification)
14. [Production, release and data integrity](#14-production-release-and-data-integrity)
15. [Final local engineering audit and evidence](#15-final-local-engineering-audit-and-evidence)
16. [HPC transition and remaining work](#16-hpc-transition-and-remaining-work)
17. [The downstream study and research opportunities](#17-the-downstream-study-and-research-opportunities)
18. [Repository guide and glossary](#18-repository-guide-and-glossary)

## 1. The project in one page

The project studies **recipe-constrained inverse design of periodic mechanical metamaterials using conditional diffusion and finite-element verification**. A metamaterial's effective stiffness, density and deformation response can be tuned through the arrangement of solid and void within a repeating microstructure. We want to give a computational system desired effective mechanical properties and obtain candidate microstructures that satisfy them.

The forward direction starts with a geometry and calculates its effective properties using finite-element analysis (FEA). The inverse direction starts with property targets and proposes a geometry. Since many geometries can have similar properties, a conditional generative model is a plausible way of producing multiple candidates for one target. Every candidate is then assessed by numerical and geometric checks. A lookup method and a direct recipe search are essential comparisons because the geometry library is sampled from a relatively low-dimensional set of explicit recipes.

The original system successfully generated a labeled dataset, trained a 3D conditional diffusion model, sampled candidates, re-computed their mechanical response and exported selected candidate meshes. Experiments showed that the connectivity regularizer used in the baseline produced mixed results. Its physics-off control was consistently strong, and a historical nearest-cell retrieval experiment was competitive. Data audits also found substantial voxel duplication and invalid low-density features, motivating a fresh dataset with stronger geometry and numerical criteria.

The active replacement dataset is called the **golden dataset v1.2**. It uses binary 64³ unit cells, five active candidate families, translation- and reflection-aware geometry separation, full solid-only periodic hexahedral homogenization and more stringent tensor checks. Its size will be chosen from converged geometry capacity, supported parameter ranges and measured server throughput. The allowed release size is 2,000–10,000 accepted cells.

```mermaid
flowchart TD
    A["Phase 0: geometry capacity and filter calibration"] --> B["Phase 1: qualified geometry, FEA and validation implementation"]
    B --> C["Phase 2: representative pilot, solver verification, refinement"]
    C --> D["200-attempt dry run, runtime projection and frozen config"]
    D --> E["Phase 3: production generation, audits and immutable release"]
    E --> F["Adapt model and train fresh matched controls"]
    F --> G["Sealed targets: diffusion, lookup and direct search"]
    G --> H["Geometry checks, independent FEA and result reporting"]
    H --> I["Verified candidate geometry and mesh export"]
```

| Workstream | Current state |
|---|---|
| Original 32³ pipeline | Historical dataset, models, evaluation and STL results exist. |
| v1.2 local geometry and numerical development | Implemented and tested within the authorized local audit. |
| Phase 0 | Local diagnostic closed under DL-6, converged capacity and production opening threshold pending. |
| Phase 1 | Local fixtures and representative comparisons pass under the revised protocol. Full source-bound server qualification remains pending. |
| Phase 2 | Local pilot, integrated dry-run plumbing and export verified. Contract-sized pilot, refinement, runtime qualification and configuration freeze pending. |
| Phase 3 | Production, export and audit machinery prepared in advance. Some release audit work, full execution, packaging, review and backup remain. |
| v1.2 model | The existing legacy three-input model requires adaptation and fresh training after dataset release. |
| HPC | Hardware and Slurm information recorded. Account limits, workspace arrangements and execution scripts remain to be finalized. |

**The latest verified local state is 236 passing CPU regression tests, a successful 64³ numerical smoke campaign, and a reproducible ten-cell diagnostic export.** The qualified `config_frozen.yaml` and `data/golden/` release are still absent. The project's next milestone is the qualified Phase 2 exit on the server, followed by dataset production. See [PROGRESS.md](../PROGRESS.md), [the final audit](PHASE0_2_DIAGNOSTICS.md) and [measured results](../outputs/README.md).

## 2. Scientific foundations

### 2.1 What a mechanical metamaterial represents

A conventional homogeneous elastic solid is characterized by its material constants. A lattice or cellular material has an additional geometric design space. For instance, straight axial struts, diagonally connected struts and thin curved sheets can transmit forces through different combinations of stretching and bending. Their mass fractions and directions of stiffness can therefore vary even when the material used to form the solid skeleton is identical.

A periodic unit cell is a representative cube which repeats in the x, y and z directions. The coordinates are dimensionless over `[0,1)³`. A voxel stores whether a small cubical volume of the cell contains solid (`1`) or void (`0`). At resolution `R` there are `R³` voxels. The original 32³ representation has 32,768 voxels and the active 64³ representation has 262,144, eight times as many. This increase improves geometric representation and exact symmetry operations while increasing memory and computational cost.

The achieved relative density is simply the proportion of occupied voxels.

```text
rho = number of solid voxels / R³ = mean(occupancy)
```

Requested density is a recipe input. Achieved density is the measured property of the discretized geometry, because only discrete voxel counts can be attained. Two different requested densities and parameter choices can produce exactly the same voxel array. This quantization is central to understanding the dataset problems discovered later.

### 2.2 Elastic properties and the stiffness tensor

The model assumes linear elasticity and a dimensionless isotropic base solid with `E_s = 1` and `nu_s = 0.3`. `E_s` is the solid's Young's modulus and `nu_s` its Poisson ratio. Young's modulus describes axial stiffness, bulk modulus resistance to volume change, and shear modulus resistance to shape change. Poisson ratio describes transverse strain relative to applied axial strain under uniaxial loading. Effective elastic values are properties of the porous repeating geometry for these specific material constants.

In three dimensions, the elastic law relates stress and strain through a fourth-order tensor, stored compactly as a 6×6 stiffness matrix `C`. The project's engineering-shear Voigt order is `[11,22,33,23,13,12]`. Normal strains appear once and engineering shear strains are twice the corresponding tensor strains. Consistent ordering and shear factors matter because a factor-of-two error can corrupt the shear stiffness while leaving the normal terms plausible.

```text
stress_V = C_V × strain_V
strain_V = [epsilon11, epsilon22, epsilon33, 2 epsilon23, 2 epsilon13, 2 epsilon12]
```

The Kelvin form `C_K = D C_V D`, with `D = diag(1,1,1,sqrt(2),sqrt(2),sqrt(2))`, makes the normal and shear coordinates orthonormal for tensor-norm and energetic comparisons. The full tensor is authoritative. Storing only a Young's modulus and Poisson ratio would hide anisotropy, instability and implementation errors in individual tensor components.

### 2.3 Cubic symmetry, anisotropy and scalar labels

An elastically cubic cell has three independent stiffness constants `c11`, `c12`, and `c44`. The ideal engineering-Voigt form is

```text
[ c11 c12 c12   0   0   0 ]
[ c12 c11 c12   0   0   0 ]
[ c12 c12 c11   0   0   0 ]
[   0   0   0 c44   0   0 ]
[   0   0   0   0 c44   0 ]
[   0   0   0   0   0 c44 ]
```

The measured tensor may exhibit a small numerical departure from this form. Cubic projection averages the corresponding normal, normal-coupling and shear terms into the three constants, with all forbidden couplings removed. The full tensor and projection error are retained, with the acceptance budget controlling whether the scalar reduction is scientifically acceptable.

The project uses the Voigt and Reuss shear estimates, Hill average and derived quantities below. Voigt and Reuss represent uniform-strain and uniform-stress idealizations for averaging elastic response. Hill takes their arithmetic mean.

```text
K      = (c11 + 2 c12) / 3
G_V    = (c11 - c12 + 3 c44) / 5
G_R    = 5 (c11 - c12) c44 / (4 c44 + 3 (c11 - c12))
G_H    = (G_V + G_R) / 2
E_Hill = 9 K G_H / (3 K + G_H)
nu_Hill = (3 K - 2 G_H) / (2 (3 K + G_H))
A      = 2 c44 / (c11 - c12)
```

The Zener ratio `A` describes cubic elastic anisotropy. `A = 1` corresponds to elastic isotropy within the cubic class. Cubic symmetry alone permits directional variation. Hill-averaged `E_Hill` and `nu_Hill` are scalar summaries, while the directional values stored by v1.2 give more direct information about loading along specific axes.

```text
E100  = (c11 - c12)(c11 + 2 c12) / (c11 + c12)
nu100 = c12 / (c11 + c12)
s11   = (c11 + c12) / ((c11 - c12)(c11 + 2 c12))
s12   = -c12 / ((c11 - c12)(c11 + 2 c12))
s44   = 1 / c44
E111  = 1 / (s11 - (2/3)(s11 - s12 - s44/2))
```

These quantities are computed from the cubic projection after numerical and physical acceptance checks. Positive definiteness requires physically positive elastic response in all nonzero strain directions. For an ideal cubic tensor the relevant energetic modes are hydrostatic compression, the normal-deviatoric modes and the shear modes. Their stiffness scales are associated with `K`, `c11−c12` and `c44` respectively. A large normal stiffness can otherwise mask a serious error in a weak shear mode. The active contract therefore measures both full-tensor error and separate invariant errors. See [the tensor conventions and derived-property definitions](../DATASET_SCOPE.md#32-tensor-convention).

**Worked analytical example.** For the fully solid test cube, `rho = 1`, `E_s = 1` and `nu_s = 0.3`. The isotropic formulas yield `K = 0.833333`, `G = 0.384615`, `c11 = 1.346154`, `c12 = 0.576923` and `c44 = 0.384615`. Using the preceding cubic equations returns `E_Hill = E100 = E111 = 1`, `nu_Hill = nu100 = 0.3` and `A = 1`. This illustrates why the solid-cube benchmark is a strong sanity check of convention and stiffness recovery. An accepted porous cell has a different measured tensor determined by its geometry.

### 2.4 Computational homogenization

When a periodic material is used over many cells, we are interested in how it responds on a scale larger than the detailed geometry. Under a prescribed macroscopic strain `Ebar`, the displacement is decomposed into an affine part and a periodic fluctuation.

```text
u(x) = Ebar x + u'(x)
epsilon(x) = Ebar + sym(grad u'(x))
sigma(x) = 2 mu epsilon(x) + lambda tr(epsilon(x)) I
```

Here `lambda` and `mu` are the Lamé constants of the isotropic base solid. The unknown periodic fluctuation is solved so that the stresses locally balance. The opposing faces have the matching periodic fluctuation because they are neighboring portions of the infinite repeated structure. Stress is averaged over the full unit-cell volume, including the void fraction, to obtain the effective response. Integrating stress only over solid elements and dividing by the entire cell volume captures the reduction in effective stiffness caused by porosity.

Six macroscopic load cases, each corresponding to one unit component of the engineering-Voigt strain vector, produce the six columns of the effective stiffness matrix. For shear load cases, the two symmetric tensor entries are each 0.5 so the engineering shear is one. This process recovers the mechanical behavior of the stored discretized geometry within the numerical model. It supports a computational linear-elastic response for the stated base material and boundary conditions. Manufacturing-process tolerances, finite-size effects, plasticity, buckling, fatigue and experimental validation require separate evidence.

## 3. How the project evolved

The original project was organized around a dataset-generation stage and a conditional diffusion baseline stage. The active dataset scope introduced its own Phases 0–3. The naming is important when reading older documents. The current sequence is Phase 0 geometry capacity, Phase 1 numerical and validation implementation, Phase 2 qualified pilot and freeze, then Phase 3 dataset production and release. Model adaptation and training follow this release.

| Period | Work and consequence |
|---|---|
| Original baseline development through October 19, 2026 | Established a practical 32³ voxel generator, three families, periodic tetrahedral FEA, HDF5 dataset, 3D U-Net, DDPM/DDIM, connectivity regularizer and mesh export. The original 2,400-row dataset card records generation on October 19. |
| October 20–21, 2026 | Ran the original baseline and physics-off ablation. Fixed periodic hard-filter behavior, repaired target construction, audited labels/checkpoints, generated STL and evidence figures. Identified unstable physics gradients, duplicated voxel rows and low-density failures. |
| October 22 | Corrected the soft connectivity proxy to periodic boundaries. Derived the gate-only V1f dataset and ran four matched 30k-iteration control experiments. Published accuracy and validity trade-offs. |
| October 25–29 | Investigated additional dataset construction options, historical baseline integrity, nearest-cell retrieval and a possible tolerance-robust follow-on study. The strong lookup result motivated matched non-neural baselines. |
| November 8–24 | Reworked the replacement dataset scope from initial draft through v1.1 and v1.2 based on technical criticism. Geometry capacity, stricter identity, point contacts, tensor errors, independent verification and attainable property ranges became explicit requirements. |
| December 6 | Owner approved active v1.2 scope and recipe-constrained study. Octet excluded from the release on geometry evidence. Initial small Phase 0 diagnostic runs tested the capacity probe. |
| December 8–20 | Two-hour local diagnostic budget approved, candidate campaign extended under separate authorization, checkpoint/reporting problems repaired, and the complete 16,000-attempt diagnostic report recovered. The smaller provisional path was approved under DL-6. |
| December 21 | Scientific code audit corrected geometry sampling, density inversion, feature fixtures, blocking semantics, cubic residuals and pilot evidence integration. |
| December 22 | Provisional real 64³ FEA exposed scaling and independent-comparison discrepancies. Scientific review led to DL-7, DL-8 and DL-9, followed by same-discretization comparisons, exact laminate fixtures and local integrated verification. Final repository audit corrected deterministic ordering and runtime sizing, removed disposable resources and passed 236 tests. |
| December 23 | HPC information collected in `docs/HPC_CONF.md`. Qualified server job configuration and remaining resource-policy details are pending. |

The history is supported by the dated entries in [legacy evidence appendix](PROJECT_REFERENCE.md#87-legacy-evidence-appendix), [the original project overview](../PROJECT.md), [PROGRESS.md](../PROGRESS.md), [the active deviation log](../DATASET_SCOPE.md#deviation-log), and [HPC_CONF.md](HPC_CONF.md). Precise initial development dates before the documented October experiments are unspecified in this reference.

## 4. The original baseline dataset

### 4.1 The original construction library

The initial baseline deliberately used three families with tunable density at a fixed 32³ grid to keep FEA and neural-network training manageable.

| Family | Construction | Parameter used for changing density |
|---|---|---|
| Cubic strut | Periodic rods aligned with Cartesian axes and joined at lattice nodes. | Strut radius. |
| Octet truss | Nearest-neighbor struts of a face-centered-cubic (FCC) point arrangement. | Strut radius. |
| Gyroid | Periodic implicit surface formed from trigonometric fields. | Level-set thickness/threshold. |

The legacy code uses `src/geometry/lattice_families.py` to sample these recipes, `src/geometry/voxelize.py` to construct binary voxels and `src/geometry/mesh_utils.py` to build a structured tetrahedral mesh. It finds the radius or threshold that approximates a target density between 0.1 and 0.6. A periodic minimum-distance rule ensures the geometry continues across cell faces. The resulting voxel geometry is used for labeling and the learning representation, so the property label corresponds to the actual array the model observes.

### 4.2 Original dataset generation and storage

The original generator `src.data.generate_dataset` creates geometries, computes their FEA tensors, derives scalar properties and records recipe identity, voxel paths and labels. It saves checkpoints so a partially completed labeling job can resume, and caches solved labels for identical grids to avoid redundant solves. The initial dataset contains 2,400 rows, 800 per family. The stored split counts were 1,920 train, 243 validation and 237 test after assigning identical-grid groups as a unit. It stores HDF5 arrays and a Parquet manifest. The model conditions on three values in a locked order `[E, relative_density, nu]`, where normalized effective E and ν are scalar elastic summaries and density is computed from occupancy.

The original dataset was generated on October 19, 2026 with seed 0. Its recorded generation wall time was 11,251.4 s (about 3.13 hours). Reported FEA timing was a mean of 85.515 seconds per solved cell, median 83.071 s and 95th percentile 125.862 s. These are historical numerical workloads, so they do not predict the new hex8 solver throughput. The initial data card records the following achieved-value distributions.

| Stored property | Minimum | Median | 95th percentile | Maximum |
|---|---:|---:|---:|---:|
| E_eff | 0.0124015 | 0.130519 | 0.313049 | 0.38108 |
| Relative density | 0.0878906 | 0.354492 | 0.577393 | 0.614258 |
| ν_eff | 0.211983 | 0.266336 | 0.318684 | 0.347223 |

The density extrema illustrate why requested and achieved bounds must be distinguished. These historical measurements come directly from [the V1 data card](../data/data_card.md). The v1.2 acceptance ranges differ and must be measured anew.

Splitting, augmentation and normalization were important even in this small baseline. Train-only statistics standardize the conditioning vector so quantities with differing numerical scales contribute comparably. Identical voxel arrays are grouped together before split assignment to avoid a literal copy appearing in train and test. During training, proper cube rotations can be applied on the fly. The stiffness tensor must transform consistently when geometry rotates. Proper rotation augmentation has 24 elements and preserves handedness. Reflection remains excluded from augmentation.

### 4.3 Dataset problems detected by audit

The initial 2,400 rows contained 1,023 distinct binary geometries. The nominal number of examples therefore overstated the number of genuinely different shapes. Continuous radius and thickness changes often left the 32³ occupancy unchanged. Repeated grids can upweight specific parts of the property space during training even when their tensor labels are perfectly consistent. The original group-wise split protected against exact cross-split duplicates, but did not solve the limited diversity problem.

The hard validity filter was re-evaluated against the stored data after the periodic behavior was corrected. It found 2,104/2,400 valid rows (87.7%). The 296 rejected rows failed the minimum-wall gate. By family, cubic had 800/800 valid, gyroid 603/800 and octet 701/800. These results showed that density targets and chosen shapes can become geometrically unrepresentable or excessively thin at a particular resolution. They also showed how a model trained on a nominally valid dataset can inherit structural restrictions from its inputs.

The integrity audit still established consistent labels for that historical dataset. Recomputing properties from stored stiffness reproduced the labels to numerical precision, achieved density matched the voxels, all stored tensors were finite and positive definite, and six real FEA re-solves agreed with the stored tensors to approximately `1e-8`. The problem was therefore chiefly diversity and validity of the sampled geometries.

### 4.4 V1f, the gate-only corrected dataset

To isolate training-data validity without rerunning FEA, `scripts/derive_corrected_dataset.py` derived V1f from the existing historical data. The script removes rows that fail the revised periodic validity filter and rebalances row multiplicities within family/split cells to preserve the matched training comparison. Tensor labels are copied bit-for-bit from surviving source cells. No new FEA solves were needed.

| Dataset | Rows | Valid rows | Unique grids |
|---|---:|---:|---:|
| V1 | 2,400 | 2,104 | 1,023 |
| V1f | 2,400 | 2,400 | 935 |

V1f answers a specific experimental question about the effect of training on geometry that passes the validity gate. It increased training validity while further restricting effective diversity. Because V1f has different training property distributions, it has its own normalization statistics. Sampling a V1f checkpoint requires `--train-config configs/train_baseline_v1f.yaml`. The wrong configuration maps target values into the wrong normalized coordinates and materially alters output.

![Historical V1f coverage and row multiplicity](../figures/project_baseline/fig05_dataset_coverage.png)

*Historical V1f training coverage and the difference between row counts and unique geometries.* The figure is part of the source-linked [baseline figure set](../figures/project_baseline/README.md). Dataset integrity and derivation are described in [PROJECT.md](../PROJECT.md#5-data-format) and [legacy duplicate analysis](PROJECT_REFERENCE.md#dataset-duplicates-and-physical-density-floors).

## 5. Finite-element labels and validation

### 5.1 The historical tetrahedral solver

`src/fea/homogenization.py` performs legacy periodic finite-element homogenization. MeshIO represents the structured voxel mesh with translation-consistent tetrahedral subdivision, FEniCSx assembles the weak elastic equilibrium problem, and periodic master-slave constraints identify degrees of freedom at opposing faces. Void is represented by a tiny positive stiffness, with historical `void_scale = 1e-6` relative to the solid. The resulting system can be solved numerically for all six unit strain cases. This reproduces the original dataset labels and supports historical model evaluation.

The legacy solver was checked against analytical cases before generating the dataset, including a homogeneous cube, a two-material laminate and aligned rods. The legacy preflight threshold was 5%. Recorded analytical benchmarks reached maximum error of approximately `6.3e-7`, substantially better than that threshold. Six stored cells re-solved in the audit reproduced their original tensors to about `1e-8`. The checked-in `tests/fixtures/homogenization_golden.npz` contains twelve historical cells spanning three families and low/high densities. Its regression protects against solver drift without regenerating the fixture.

These tests established a credible numerical basis for the original dataset. The active dataset later changed the discretization, void convention and acceptance criteria to improve cubic-symmetry fidelity and label quality. Details of that solver appear in Section 12.

### 5.2 Why FEA is important for labels and generated designs

The diffusion model estimates a geometry from requested properties. It does not know whether its candidate actually achieves the target. Re-homogenization solves the physical numerical problem for the actual generated geometry. This lets us measure candidate Young's modulus, density, Poisson ratio and other derived properties independently of the model's intended condition.

The workflow uses numerical labels in two places. Before training, FEA supplies supervised geometry-property pairs. After sampling, FEA verifies candidate response and reveals property errors or numerical failures. A complete evaluation reports geometry-invalid candidates separately and includes numerical convergence statistics. Filtering before expensive FEA can avoid spending compute on already-unacceptable structures.

![Historical FEA benchmark summary](../figures/project_baseline/fig12_fea_benchmarks.png)

*Historical numerical verification figures, belonging to the legacy solver and dataset.* See [legacy benchmark code](../src/fea/benchmarks.py), [solver regression](../tests/test_homogenization.py) and [results index](../outputs/README.md).

## 6. The diffusion model and training pipeline

### 6.1 Why conditional diffusion is used

The same elastic property vector may correspond to several different microstructures. A model that predicts a single deterministic geometry may represent only one solution or average incompatible shapes. The conditional diffusion approach learns a distribution of geometries given a property vector and allows multiple candidate draws. Whether that extra representational capacity offers a practical benefit over retrieval or explicit recipe search is the scientific question to test after a clean baseline.

The original 3D diffusion architecture learns continuous occupancies and ultimately outputs a voxel-sized prediction. It operates on 32³ arrays with one geometry channel and conditions on the three legacy property features. The architecture configuration is [configs/model_baseline.yaml](../configs/model_baseline.yaml).

### 6.2 DDPM training

Given a real, binary occupancy `x0`, sample a timestep `t` and standard normal noise `epsilon`. The forward diffusion process constructs a noisy sample by gradually reducing the signal contribution. Using `alpha_t = 1−beta_t` and the cumulative product `alpha_bar_t`, the closed-form noisy sample is

```text
x_t = sqrt(alpha_bar_t) x0 + sqrt(1 - alpha_bar_t) epsilon
```

The network receives `x_t`, the timestep and the normalized target condition `c`. It predicts `epsilon_hat`. The standard noise-prediction loss encourages the network to estimate the sampled noise.

```text
L_diffusion = mean((epsilon - epsilon_hat(x_t, t, c))²)
```

The original schedule uses `T = 1000` steps with linearly spaced `beta` values from `0.0001` to `0.02`. The model sees a range of noise levels during training, learning to recover geometry information in a way that depends on the target properties. Its predicted clean occupancy for the noise-prediction parameterization is derived by rearranging the forward equation.

```text
x0_hat = (x_t - sqrt(1 - alpha_bar_t) epsilon_hat) / sqrt(alpha_bar_t)
```

This soft reconstruction is used by the connectivity loss prior to thresholding. The underlying implementation is [src/models/diffusion.py](../src/models/diffusion.py).

### 6.3 The conditional 3D U-Net

The model uses convolutional residual blocks to learn local features and progressively downsampled feature representations to learn larger geometric structures. A four-level U-Net uses channels 32, 64, 128 and 256. Its encoder reduces the spatial dimensions, the bottleneck operates at low resolution, and the decoder reconstructs a prediction at the original voxel size. Skip connections preserve spatial information from the encoder for reconstruction. Self-attention at the 4³ bottleneck allows distant coarse spatial locations to interact. The legacy architecture contains approximately 12.15 million parameters.

The timestep embedding and property-vector embedding each have dimension 256. Feature-wise linear modulation (FiLM) transforms internal feature channels according to learned scales and shifts driven by those embeddings. This supplies the model with the denoising timestep and the requested elastic condition. Conditioning order and normalization must match training. The architecture uses self-attention at the bottleneck with four heads and excludes cross-attention. Model code is [src/models/unet3d.py](../src/models/unet3d.py).

### 6.4 Training controls and reproducibility

The historical configuration used AdamW with learning rate `1e-4`, weight decay `0.01`, cosine learning-rate scheduling, seed 0, batch size 32, and bfloat16 where supported. The documented matched experiments reached 30,000 iterations each. Gradient norm clipping at 1.0 was essential for controlling unstable connectivity-loss gradients in the original experiments. The training loop saves model and optimizer states, learning-rate scheduling state, EMA parameter shadows and run configuration, and logs scalar diagnostics and generated samples through TensorBoard or W&B.

Proper 3D rotations are applied to training examples with deterministic per-seed, epoch and step generation. This avoids the older bug where a sample received the same rotation every epoch. Transforming a tensor under rotation protects label semantics. Mirror reflection is excluded from training augmentation. The current legacy implementations and configurations are [src/train.py](../src/train.py), [src/data/augment.py](../src/data/augment.py), [original training config](../configs/train_baseline.yaml) and [V1f training config](../configs/train_baseline_v1f.yaml).

### 6.5 EMA parameter selection

Exponential moving average (EMA) maintains a smoothed shadow of model parameters during training. The original single-decay setup used `0.9999`, which has an effective averaging window of about 10,000 steps. In a 30,000-step run still changing substantially late in training, that shadow retained weights from an earlier, less-converged region. Its sampled geometries fragmented severely.

The implementation was improved to track multiple EMA decay rates (`0.999`, `0.9995`, `0.9999`) using early-step warmup. A 90-target validation set selects weights based on validity, with documented tie-breaking. The selected weights were `ema-0.9999` for both corrected V1 arms, `ema-0.9995` for V1f physics-on and `live` for V1f physics-off. This is a run-dependent validation choice. A held-out test or off-manifold target set must remain independent of weight selection. See [the weight selection script](../scripts/select_ema_weights.py) and [measured results](../outputs/README.md).

### 6.6 DDIM inference and sample verification

At inference, sampling starts with random Gaussian noise and iteratively denoises it while conditioning on the desired property vector. DDIM can use 50–100 selected sampling steps from the 1,000-step training schedule. The current legacy default is 50 steps with `eta = 0`, so a fixed target, input noise, checkpoint and sampling configuration define a deterministic sampling path. Multiple initial noise draws yield multiple candidate cells. The model's clean estimate is constrained to the occupancy range `[0,1]`, and the final candidate becomes a binary grid by thresholding.

The evaluator applies periodic structural validity criteria and re-solves valid candidates using real FEA, calculating achieved properties, target-relative errors and other metrics. It keeps failure reasons to make errors diagnosable. The export command ranks valid designs by property errors, creates a surface mesh from voxels, tiles periodic cells where appropriate, applies void padding and verifies the resulting mesh. These operations are handled by [src/sample.py](../src/sample.py), [src/evaluate.py](../src/evaluate.py) and [src/export/export_stl.py](../src/export/export_stl.py).

![Historically generated 32³ V1f candidates](../figures/project_baseline/fig07_generated_structures_v1f.png)

*Representative FEA-evaluated legacy candidates, shown as visual periodic tilings. This is evidence from V1f.*

![Historical watertight STL exports](../figures/project_baseline/fig08_exported_stl_montage_v1f.png)

*Five legacy V1f physics-off mesh exports, with watertightness checked. They illustrate the completed digital export path.*

The 64³ replacement dataset has a different feature order, resolution and acceptance protocol. The existing model still enforces its legacy three-input interface. Model adaptation and fresh training are explicitly downstream work, as discussed in Section 17.

## 7. The physics-informed loss

### 7.1 What Option B was intended to accomplish

Directly solving a finite-element problem inside every training step would greatly raise cost and would require a suitable differentiable mechanics interface. The historical baseline instead uses a differentiable structural proxy. It is intended to discourage disconnected regions and fragmented materials before hard thresholding by encouraging connectivity in the model's predicted soft occupancy.

Let `p` be the soft clean occupancy prediction clamped to `[0,1]`. Connect each voxel to its 26-neighbor periodic neighborhood and weight edges by the product of endpoint occupancies. If `A` is the adjacency matrix and `D` its degree matrix, the normalized graph Laplacian and the corresponding walk matrix are

```text
A_ij = p_i p_j         for valid periodic neighbor pairs
D_ii = sum_j A_ij
L    = I - D^(-1/2) A D^(-1/2)
M    = D^(-1/2) A D^(-1/2)
```

The Fiedler value (second-smallest Laplacian eigenvalue) is a graph connectivity measure. Disconnected components produce zero algebraic connectivity in the ideal graph. The implementation approximates the value using deflated power iteration on `M`, removing the trivial first eigenmode proportional to the square root of node degree and estimating the next mode by a Rayleigh quotient. This is differentiable through the soft graph and avoids dense graph-matrix construction by using local neighborhood operations. Periodic wrapping makes opposing cell faces neighbors, consistent with tiling.

The proxy is normalized by a reference solid-grid spectral gap at the same resolution. Its approximate penalty is the squared deficit, clipped to a unit reference ratio.

```text
L_conn = (1 - min(lambda_2_hat / lambda_ref, 1))²
L_total = L_diffusion + lambda_1(t) L_conn
```

The configured physics weight warms linearly from zero to `0.05` over the first 20% of training. The configured power-iteration budget is 60. The physics-off control uses `lambda_1 = 0` under otherwise matched conditions. The proxy encourages soft graph connectivity and does not directly evaluate stiffness, wall thickness or geometric pinch contacts. Thresholded structures still require the hard geometry filter and real FEA.

The previous Option A proposal was a learned surrogate critic, which would provide more direct physical guidance using a trained predictor. It remains a research contingency. See the exact [loss functional form](../src/losses/README.md) and [implementation](../src/losses/physics_loss.py).

### 7.2 What went wrong with the original proxy and how it changed

The original soft neighborhood used zero padding at cell faces. The hard filter treated the cell as periodic. This gave two different definitions of connectivity at the boundary of a unit cell. A strut crossing a boundary could receive a misleading soft penalty even though it was joined in the infinite tiling. The proxy was corrected to circular periodic neighborhoods and verified against reference neighborhood calculations.

Historical gradient forensics also established large pre-clipping excursions when physics loss was active. The baseline run with the older proxy reached gradient norms over 4,000 while its control remained around order one. Clipping bounded updates and enabled stable training. The later corrected periodic proxy reduced the extreme absolute scale of the physics contribution, but the matched experiments still did not establish a reliable performance advantage from the chosen connectivity weight. Geometry constraints such as minimum thickness are physically different from connectivity itself, and a connectivity-only penalty can reward a thin connected path that fails a feature-size rule.

One further possibility, precision rounding, was checked experimentally with the corrected implementation. An eight-seed fp32/bf16 probe found identical reported mean connectivity losses and paired gradient relative RMS difference zero under that tested path. This particular probe did not support precision rounding as the cause of physics-loss behavior. All conclusions remain tied to the recorded test configurations. [legacy evidence appendix](PROJECT_REFERENCE.md#87-legacy-evidence-appendix) records the legacy gradient, wall-thickness and precision investigations.

## 8. Historical experiments and findings

### 8.1 Original experiment before the proxy correction

The original legacy physics-on baseline reached 46/50 valid held-out candidates (92.0%) and 105/108 valid off-manifold candidates (97.2%) using live weights. The `lambda_1=0` control reached 47/50 (94.0%) and 106/108 (98.1%). Both used real re-evaluation with no reported solver failures. The 50-target legacy physics-on run had mean relative errors of 3.63% in E, 1.51% in density and 0.99% in ν on valid candidates. These results belong to the zero-padded-proxy configuration and its corresponding evaluation artifacts. The original stale 0% and pre-filter 54% reports were retired after hard-filter behavior was corrected.

The on-manifold set consists of exact reference-cell property labels. A result can be strong when a model reproduces a close training-style geometry. The off-manifold controls were introduced to exercise targets lying between recorded cells. An early target construction drew Poisson ratio independently of E and density and created unreachable targets. The target generator was corrected to scatter ν around its fitted family-specific relationship with E and density, using the declared jitter and seed. Off-manifold results are evidence about conditional interpolation behavior on the tested target set. They cannot alone prove absence of memorization or successful design at arbitrary properties.

Five legacy STL exports passed watertightness checks after fixing mesh winding, vertex welding and source-grid selection. Periodic unit cells that intersect the boundary require suitable treatment when converting to a finite enclosed geometry. A tiled, padded mesh was used to produce closed surfaces for the legacy export examples. The original evidence-pack entry point `src.evidence` ties selected designs, achieved properties, reference grids and output visuals to recorded artifacts.

### 8.2 The four matched corrected-proxy experiments

The periodic soft proxy and V1f validity correction motivated a two-by-two experiment. V1 and V1f each supply a dataset, and physics-on and physics-off are run on each with matched settings. All four recorded runs reached 30,000 iterations on seed 0, with no nonfinite logged scalars. The weights were selected on validation targets. The 50 held-out targets and 108 corrected synthetic targets were then evaluated once per condition.

The following results use the full-target validity fraction. Mean absolute relative errors are shown in percent on valid samples. R² is a separate measure of fidelity across the target distribution, with a value nearer one indicating better agreement.

| Dataset and arm | Target set | Validity | Mean E error | Mean ρ error | Mean ν error | E / ρ / ν R² |
|---|---|---:|---:|---:|---:|---|
| V1 on | 50 held-out | 88.0% | 6.82% | 1.23% | 2.35% | 0.961 / 0.998 / 0.765 |
| V1 off | 50 held-out | 94.0% | 2.88% | 1.12% | 1.01% | 0.996 / 0.998 / 0.955 |
| V1 on | 108 synthetic | 95.4% | 16.15% | 1.39% | 3.02% | 0.719 / 0.993 / 0.595 |
| V1 off | 108 synthetic | 98.1% | 12.59% | 1.95% | 1.40% | 0.849 / 0.983 / 0.896 |
| V1f on | 50 held-out | 90.0% | 5.53% | 1.12% | 3.07% | 0.989 / 0.998 / 0.564 |
| V1f off | 50 held-out | 94.0% | 3.26% | 1.16% | 1.23% | 0.996 / 0.999 / 0.934 |
| V1f on | 108 synthetic | 95.4% | 13.96% | 1.32% | 3.58% | 0.792 / 0.994 / 0.418 |
| V1f off | 108 synthetic | 96.3% | 13.07% | 1.23% | 3.44% | 0.825 / 0.995 / 0.432 |

Every recorded corrected evaluation reported zero FEA solver failures. The table is derived from the historical [corrected results index](../outputs/README.md) and [matched metrics in PROJECT.md](../PROJECT.md#81-corrected-proxy-matched-results-current-evidence). The V1 and V1f run summaries and per-sample files reside under `outputs/final_acceptance/` and `outputs/final_acceptance_v1f/` respectively.

![Historical matched V1 and V1f results](../figures/project_baseline/fig02_matched_results.png)

*The paired physics-on/off comparisons across original and corrected datasets. Error measures use validity-passing candidates.*

The main conclusions are as follows.

- Physics-off gives 94% held-out validity on both datasets. It also gives better held-out ν reconstruction than physics-on in both matched comparisons.
- V1f physics-on improved the observed held-out validity from 88% to 90% and improved E error, while ν R² deteriorated from 0.765 to 0.564. Data correction changed the error trade-off.
- The selected physics-on training objective did not deliver a reliable improvement across all properties and target sets. This is a meaningful null or negative finding for the tested proxy and weight.
- Off-manifold E R² remains below 0.85 in every corrected arm. Some mean E errors also exceed the original 15% target. Mean relative error and R² capture different aspects of performance, so both belong in evaluation.
- The original baseline's 90% held-out validity and 0.85 property R² lock-in targets are met by the physics-off control for the tested held-out sets. The physics-on arm does not uniformly meet the complete criteria. The historical baseline's independent human reproduction and sign-off requirements remain open.

The experiments are single-seed comparisons. They do not establish training-seed uncertainty, a generally optimal physics weight or model superiority over simpler baselines. The original roadmap required documenting the ablation outcome, including negative findings. The matched experiments fulfill that experimental comparison.

### 8.3 Multi-draw and low-density behavior

The V1f multi-draw follow-up used five draws for each of 108 corrected synthetic targets (540 candidates per arm). Physics-on yielded 516/540 valid (95.6%), with target-level 95% CI [93.5%, 97.6%]. Physics-off yielded 521/540 (96.5%), with CI [94.0%, 98.9%]. These overlapping intervals and the single training seed provide limited evidence for a difference in multi-draw validity. Multiple draws vary candidate noise, whereas multiple independent training seeds measure variability in the fitted model itself.

Failures were concentrated at lower density. For example, some historical gyroid targets cannot satisfy the configured 2-voxel minimum wall criterion at their target densities. The underlying reference cells themselves fail that check. A satisfiable-subset analysis was reported alongside the full-set result to distinguish geometric infeasibility from proposal error. On the 47 satisfiable held-out targets, both V1 and V1f physics-off reached 47/47 valid. The full 50-target figures remain the acceptance input. A generated candidate can also pass validity but miss a requested property, so geometrical validity and target success are distinct metrics.

![Historical validity stratified by family and density](../figures/project_baseline/fig10_family_density_validity.png)

*Family/density variation in the legacy results, useful for diagnosing low-density failure modes.* See [PROJECT.md](../PROJECT.md#81-corrected-proxy-matched-results-current-evidence) and the [baseline figure source data](../figures/project_baseline/README.md).

### 8.4 The lookup baseline and the research lesson

A dated retrieval audit on October 29 (script preserved at [`baseline/tools/audit_lookup_baseline.py`](../baseline/tools/audit_lookup_baseline.py)) used the 1,920 V1f training rows. Each target was matched to its nearest training row by Euclidean distance after scaling the three property-vector components by training standard deviations. All retrieved cells passed the configured legacy validity filter: 50/50 held-out (47 distinct training rows) and 108/108 off-manifold (73 distinct rows). Retrieval labels came from stored FEA tensors and retrieved cells were not newly solved as part of that audit. Mean absolute relative property error:

| Target set | Method | E | Relative density | ν |
|---|---|---:|---:|---:|
| Held-out | 1-NN, valid retrievals | 2.91% | 2.66% | 0.24% |
| Held-out | V1f physics-on, valid outputs | 5.53% | **1.12%** | 3.07% |
| Held-out | V1f physics-off, valid outputs | 3.26% | **1.16%** | 1.23% |
| Off-manifold | 1-NN, valid retrievals | **10.31%** | 3.94% | **0.65%** |
| Off-manifold | V1f physics-on, valid outputs | 13.96% | **1.32%** | 3.58% |
| Off-manifold | V1f physics-off, valid outputs | 13.07% | **1.23%** | 3.44% |

The lookup baseline had lower E and ν error on both sets while diffusion had lower density error; it is a property-conditioned retrieval baseline that can only return training geometries and does not establish a general ranking.

This historical fixed-target result has an important implication. A well-covered low-dimensional property manifold can make nearest-cell retrieval very competitive. The final research comparison must therefore identify what the generative model offers at equal evaluation budgets, such as more distinct feasible candidates, better hard-target success, or useful target interpolation. Plain accuracy on easy held-out examples is insufficient to establish novel-topology discovery. The dated retrieval numbers have not been requalified under v1.2.

### 8.5 Other completed engineering investigations

| Investigation | Finding or reason | Change made |
|---|---|---|
| Legacy checkpoint resume | Older records lacked a sample index, causing checkpoint serialization problems. | Recovered index from filenames for compatible resumes. |
| Export integrity | Incorrect surface winding, missing vertex merging, and wrong sample directory priority could yield incorrect output. | Corrected mesh orientation, welding and source resolution. |
| Resolution check | A malformed noncubic array could pass a check of only its first dimension. | Require the full expected cubic shape. |
| Physics option | Configuration could specify an unsupported Option A silently. | Explicitly validate the implemented Option B setting. |
| Augmentation | Fixed sample-wise rotations limited variation across epochs. | Epoch- and step-keyed proper rotations with deterministic tests. |
| Sampling clamp | The original `[-1,1]` clamp was inconsistent with binary occupancy. | Configured `[0,1]`; a 540-per-arm test favored its density error while validity difference was inconclusive. |
| Batching | Inference chunking changes the computation layout. | Tested 20 targets × 5 draws with comparable validity/density error; no assertion of bitwise equivalence across chunk sizes. |
| Filter-before-FEA | Invalid samples needlessly consumed numerical work. | Apply hard geometry screens first. A fixed 12-grid historical example took 35.6 s with filtering and 89.4 s without, with differing numbers of solves. |
| FEA profiling | Legacy cost was dominated by six iterative linear solves rather than matrix assembly. | Documented timings to guide optimization priorities. |
| Training diagnostics | Separate diffusion and weighted physics-loss values were not recorded in older logs. | Added independent scalar logging and a regression that verifies their sum. |

Detailed per-check measurements are in §8.7 below. Their measurements describe specific historical software and hardware conditions. The active 64³ solver, throughput and production limits are qualified independently.

### 8.6 The broader October repository audit

On October 28 a repository-wide audit reran the full then-current 175-test suite (301 s), examined configuration and report parsing, checked relative links, and reconciled V1/V1f manifest and HDF5 row counts. It found additional architectural and reproducibility issues. The legacy model and its sampler contained fixed 32³ attention-shape and noise dimensions, creating a real obstacle to a later 64³ model. The tests of that model were also limited to the old resolution. The replacement dataset implementation was subsequently separated from the old model interfaces, allowing dataset engineering to proceed while preserving the verified legacy control. The model-side resolution and conditioning adaptation remains pending for the fresh training phase.

The audit also identified conflicting test counts and acceptance claims across the earlier documents, and pointed out that important source files, CI workflow, test files and large artifacts were outside the then-committed tree. Later documentation maps and evidence indexes improved the record. The locally tested working tree still includes important untracked v1.2 source, config and test files, so reproducing the server campaign requires synchronizing the full audited source set. A successful local test run describes that working tree. Repository tracking and an independently clean reproduction are separate evidence. The dated defect register in the retired `FINDINGS.md` used stale line numbers and is superseded by the current documentation map, CI gate, and this reference.

### 8.7 Legacy evidence appendix

Detailed measurements from the retired `FINDINGS.md` appendix, retained because cited figures and claims below depend on them. All numbers describe the **historical 32³ V1/V1f pipeline**; they are not current v1.2 qualification.

#### Legacy zero-padded physics proxy (retired)

Three questions were tested against the legacy zero-padded proxy before the periodic replacement: whether `lambda_1` was mis-scaled, whether the gradient path was pathological, and whether the proxy could detect the failures rejected by the hard filter. Source: `train/grad_norm_preclip` and `train/loss` in `runs/baseline_clipfix_30k` (`lambda_1 = 0.05`) and `runs/baseline_physics_off` (`lambda_1 = 0`), 601 matched steps.

| Run | Median | p75 | p90 | p99 | Max | Steps > 1.0 (clip bit) |
|---|---:|---:|---:|---:|---:|---:|
| physics-on | 0.1146 | 0.2051 | 0.3222 | **277.86** | **4,229.23** (iter 27,600) | 14 (2.33%) |
| physics-off | 0.1116 | 0.2018 | 0.3245 | 0.8688 | 5.90 (iter 1) | 3 (0.50%) |

On 97.7% of steps the physics term added essentially nothing to the gradient (median ratio 1.026; median absolute difference +0.0014 on a base of ~0.11), while 5 steps exceeded 1,000 with bursts ~10⁴–10⁵× the contemporaneous diffusion gradient; 7 of the 14 burst steps landed in the late cosine-annealed phase. Loss did not spike with gradient spikes (Pearson r = −0.003 all steps / +0.006 excluding warm-up). With `optimizer.grad_clip: 1.0`, a burst was >99.99% pure physics direction, so clipping converted it into a full-magnitude pure-physics update that displaced the diffusion step — the mechanistic account of the legacy ablation. The corrected periodic proxy's worst pre-clip norms were 37.2 / 23.2, not 4,229; the *outcome* (physics-off leading) reproduced, but the legacy mechanism does not transfer.

A 36-cell discrimination experiment (12 validity-passing cells per family × control, fragmented, thinned-gentle, thinned-strict; mean of 7 fixed-seed power-iteration inits at `iterations=60`) showed the proxy was blind to thin walls: paired contrasts vs control were fragmented +0.0139 (Wilcoxon p = 3.3e-05), thinned-gentle +0.0007 (p = 0.35 n.s.), thinned-strict −0.0012 (p = 0.18 n.s.). Gentle thinning cost only −8.6% relative density at the gate boundary, while uniform 1-voxel walls cost −49%. Slab-like splits scored 0.00–0.07 at 60 iterations and 0.35–0.95 at 400–1000, so the docstring's fast-convergence assumption held for compact islands but not realistic fragmentation at the training budget. Verdict: Option B as configured (`lambda_1 = 0.05`, 60 iterations) provided no median-scale guidance or thin-wall protection and injected 14 adversarial clipped updates; the current verdict rests on the matched corrected-proxy runs in §8.2.

#### Where validity failed (low-density corner)

Sources: `outputs/acceptance_30k/evaluate_live/` (50 held-out, physics-on), `outputs/synthetic_30k/evaluate/` (108 off-manifold, physics-on), `outputs/synthetic_30k/evaluate_k5/` (540, 5 draws), `outputs/ablation_30k/evaluate/` and `evaluate_synthetic/` (physics-off).

| Set | Fails | `min_wall_thickness` | `connectivity` | `overhang` |
|---|---:|---:|---:|---:|
| on-manifold ON (50) | 4 | 4 | 0 | 0 |
| off-manifold ON (108) | 3 | 2 | 1 | 0 |
| k5 (540) | 42 | 39 | 3 | 0 |
| on-manifold OFF (50) | 3 | 3 | 0 | 0 |
| off-manifold OFF (108) | 2 | 2 | 0 | 0 |

93%+ of failures were `min_wall_thickness`; rare connectivity failures sat at ρ = 0.18–0.455, and no overhang failures occurred. Pooled physics-on by target density (n = 698):

| Target ρ bin | n | Fail | Fail % |
|---|---:|---:|---:|
| < 0.15 | 28 | 25 | **89.3%** |
| 0.15–0.25 | 119 | 17 | 14.3% |
| 0.25–0.40 | 306 | 6 | 2.0% |
| 0.40–0.55 | 228 | 1 | 0.4% |
| > 0.55 | 17 | 0 | 0.0% |

ρ < 0.25 was 21.1% of samples but carried 42/49 = 85.7% of failures; above ρ = 0.25, pooled validity was 98.7% (544/551). All 4 legacy on-manifold failures were gyroid at ρ < 0.25, ν ≈ 0.30 (t14, t26, t34, t49), while every non-gyroid ρ < 0.25 target passed (9/9) and all 37 ρ ≥ 0.25 targets passed in both arms. In the low-ρ half of k5, low-E targets failed 24.4% vs 5.9% for high-E; the 4 targets failing 0/5 draws were all octet-like with E ≤ 0.10 and ρ = 0.132–0.239. Invalid k5 samples undershot target density (mean −1.1 pp, max −5.3 pp, vs −0.05 pp for valid ones). The physics-off arm showed the same spatial pattern, and corrected runs repeated it (ρ ≥ 0.25 validity 100% on held-out, 97–99% off-manifold). Any legacy validity figure therefore travels with this density conditioning.

#### Dataset duplicates and physical density floors

Sources: `data/manifest.parquet` (SHA-256 over grid bytes at `voxel_path`) and a full re-run of `evaluate_validity` with `configs/evaluate.yaml` (`min_wall_voxels: 2`, `max_thin_fraction: 0.05`): gyroid 197/800 fail, octet 99/800, cubic 0/800, all `min_wall_thickness`.

| Family | Unique grids / 800 | Duplicate rows | Largest group | Distinct achieved-ρ values |
|---|---:|---:|---:|---:|
| cubic_strut | 515 (64.4%) | 285 | 17 | 457 |
| gyroid | 368 (46.0%) | 432 | 12 | 174 |
| octet_truss | **140 (17.5%)** | **660** | **54** | **123** |

Octet contributed 47.9% of all 1,377 duplicate rows; at 32³ the rasterizer quantized thin struts into ~123 densities (largest plateaus: ρ = 0.2959 with 54 rows, 0.1191 with 41, 0.3545 with 35, 0.1543 with 34). Integrity held: 0 of 418 duplicate groups crossed splits and `E_eff` spread was exactly 0 within every group (implicit loss weights, not label noise). Effective V1 training set: 658 unique grids of 1,920 rows; V1f: 935 unique grids of 2,400 rows.

Gyroid has a hard density floor: 100% failure below ρ = 0.20 (175/175), 47.7% at 0.20–0.22, 25% at 0.22–0.24, and 0% at ρ ≥ 0.24 (0/559). The analytic 2-voxel sheet density at 32³ is `3.544 × 2/32 = 0.2215`, matching the measured fail-maximum 0.2217; 175 rows (7.3% of dataset) were guaranteed invalid by construction. Octet failed 100% below ρ = 0.14 (65 cells, ~3.00-voxel diagonal struts) and 0% from ρ = 0.15 (~3.32-voxel struts), giving a measured floor ≈0.15 despite the analytic 2-voxel diameter value ≈0.07. A marginal residual island at ρ = 0.237–0.240 (34 rows, 6 unique grids, thin fraction 0.061) could be admitted with `max_thin_fraction ≈ 0.07`. Cubic passed at every density. All 35 out-of-band cells were in-band targets pushed out by rasterization (max overshoot 0.0121 below 0.1 / 0.0143 above 0.6), smaller than the worst in-band miss (0.0293). Guided by this, `data/v1f/` implemented only the gate-only correction (dropping the 296 invalid rows, 100% valid) while leaving density floors and dedup open.

#### Profiling, precision, clamp, and batch checks

- **Augmentation (A1):** production applies 24 proper rotations on GPU per batch with a fresh per-(seed, epoch, step) generator, replacing fixed per-sample rotations; tests cover epoch diversity, determinism, exact equality with `rotate_voxels`, and voxel-count preservation.
- **Precision (A2):** corrected-proxy fp32/bf16 probe paired 8 power-iteration seeds on CUDA; mean losses were exactly equal (0.2409067452), paired gradient relative RMS difference 0, fp32 seed-to-seed variation 0.870. No autocast exclusion was added (`outputs/physics_precision.json`).
- **Clamp range (A3):** same checkpoint, targets, live weights, draw seeds, 540 samples per arm: `[0,1]` gave 525/540 valid (97.22%), density error 0.00479; legacy `[-1,1]` gave 524/540 (97.04%), 0.00609; paired arms differed by mean 3,155 voxels (9.63%). Validity difference inconclusive; density error favored `[0,1]`. A 12-pair FEA follow-up was mixed and descriptive only (`outputs/audit_clamp_summary.json`, `outputs/audit_clamp_fea/paired_fea_summary.md`).
- **Sampling batch (P1-7):** 20 targets × 5 draws; batch size 5 vs chunk size 32 both gave 97/100 valid, mean absolute density error 0.005455 vs 0.005448, 0.55 mean voxel flips/sample — validity/density equivalence, not bitwise equivalence (`outputs/audit_sampling_batch/summary.json`).
- **Filter before FEA (P1-1):** a fixed mixed 12-grid sample took 35.6 s for 8 FEA solves with filtering vs 89.4 s for 12 solves unfiltered (60.2% wall-time reduction for that one mix; do not generalize). Evidence: `outputs/filter_timing/`.
- **Profiles:** six full-resolution legacy FEA solves took 12.1–29.3 s each (assembly + condensation ~0.20 s; six CG solves dominated at 289–636 iterations); historical full-dataset mean 85.5 s/cell (p95 126, max 170), `outputs/fea_profile.json`. A 50-step CUDA λ=0 warmup profile at batch 8 averaged 55 ms/step (convolutions dominant, AdamW ~4.2 ms/step); batch 32 exceeded profiler memory, `outputs/training_profile.{txt,json}`. Sparse Cholesky/AMG preconditioning, per-sample dolfinx assembly precomputation, and resolution/architecture changes were deferred as unjustified.
- **Regression coverage added:** periodic physics pool vs reference convolution (value and gradient), 24 GPU rotation permutations, multi-decay EMA vs reference, filter-before-FEA metrics, zero grid-hash overlap across splits, the 12,154,113-parameter model with three `SelfAttention3D` modules at 4³, diagonal wrap-around connectivity, seeded stochastic-DDIM path, and the persistent 12-cell FEA golden fixture (passed at 1e-4 relative scale). The six-cell audit reproduced stored C₆ to ~1e-8.

## 9. Why the dataset was redesigned

### 9.1 Design deficiencies motivating the replacement

The original dataset was adequate for learning how the pieces of the pipeline worked, but its reduced resolution, duplicate rows, restricted family coverage and invalid geometry at low density constrained the strength of the scientific study. V1f fixed the immediate validity issue using existing labels but lost additional unique examples. Reusing those cells for the next baseline would carry forward the same limitations. The project therefore adopted a fresh dataset policy, while retaining both historical datasets and checkpoints as comparison controls.

The proposal evolved from broad construction-library expansion into a narrower, defensible task. A technical review considered alternative 3D lattice and TPMS families and public datasets for their methodological relevance. The active agreement keeps a single material law, one resolution, reproducible explicit recipes, carefully measured diversity, and one qualified release. The final scope is a self-generated dataset because its labels, discretization, geometry checks and provenance must match the numerical protocol. Public source material and literature inform the design choices without supplying unqualified rows or labels.

The retired initial dataset proposal `DATASET_SPEC.md` explored a much broader mixture of topology families, graph-based and topology-optimized candidates, and different symmetry classes and evaluation regimes. Reviewers raised issues concerning coverage, actual capacity, simulation cost, novelty and whether the project could defensibly label and compare such a library. The active scope selected an expanded periodic cubic recipe library and uses geometry-capacity evidence to control release size. The initial specification remains historical planning provenance.

The most consequential insight was that it is possible to sample arbitrarily many recipe parameters while obtaining very few separated physical geometries. A dataset-size target selected before assessing how many genuinely distinct valid cells fit within the recipe space could be unattainable. Capacity measurement therefore became the blocking first stage. More attempts are useful only while they contribute independent geometric coverage.

### 9.2 Approved decisions and deviations

| Decision | Technical reason and consequence |
|---|---|
| DL-1, Nov 9, 2026, approved Dec 6 | Revised v1 into v1.1 after review. Replaced fixed 10,000 count with capacity-based targeting and lowered the release floor to 2,000. Added periodic connectivity conventions, sheet offsets, hex8 solver, independent verification, directional constants and evaluation gates. Removed the additional periods as a variety lever. |
| DL-2, Nov 24, approved Dec 6 | Strengthened v1.2 after independent criticism. Capacity now precedes production qualification, geometry deduplication covers all 48 cube orientations and translations, point welds are excluded, weak tensor modes are checked separately, L7 becomes a calibrated warning, and the logarithmic conditioning vector includes anisotropy. |
| DL-3, Dec 6 | Fixed resolution at 64³, approved the conditional shortfall procedure and exhaustive opening calibration. Narrowly deferred the laminate and period diagnostics at that time. |
| DL-4, Dec 6 | Excluded the octet from released families after poor V3/V6 geometry yield. Its generator and solver diagnostic remain available. |
| DL-5, Dec 8 | Capped the local geometry diagnostic at two total wall-clock hours across five families including checkpointing/reporting. Extensions were separately authorized. |
| DL-6, Dec 20 | Closed the completed local diagnostic with provisional observed counts and `eps_open=0.04`. Permitted a smaller pre-release experimental pilot while preserving qualified release requirements. |
| DL-7, Dec 22 | Corrected ideal-truss scaling comparisons to use the directional E100 quantity for BCC and octet. Retained the original diagnostic tolerances at this step. |
| DL-8, Dec 22 | Adopted independently assembled solid-only hex8 as the primary same-physics solver comparison, retaining the `1e-4` tensor and invariant limits. Both positive-void contrast solves remain mandatory measured diagnostics. |
| DL-9, Dec 22 | Reinstated exact x/y heterogeneous laminate and rotation tests as mandatory `1e-6` gates. Retained ideal-truss scaling as a mandatory disclosed diagnostic since finite-resolution trusses do not justify a strict slender-limit acceptance law. |

The detailed scientific rationale and all approval records are in [DATASET_SCOPE.md](../DATASET_SCOPE.md#12-change-control). DL-8 and DL-9 control the latest numerical qualification. The `k=2` period-invariance diagnostic is the remaining permitted post-release deferral. The other required G1–G12 gates still apply.

### 9.3 Legacy versus active dataset requirements

| Aspect | Historical V1/V1f | Active golden dataset v1.2 |
|---|---|---|
| Resolution | 32³ | Fixed 64³, divisible by four |
| Families | Cubic, octet, gyroid | Cubic, BCC, gyroid, Schwarz-P, Diamond nodal; conditional random field only on converged shortfall |
| Released count | 2,400 rows with duplication | Capacity- and time-determined 2,000–10,000 separated accepted cells |
| Geometry sampling | Primarily radius or thickness | Density and real variety axes, including hybrid struts, class radii, joint thickness, TPMS offsets/blends |
| Geometry identity | Identical-grid grouping | 48-orientation hashes and minimum translated/reflected voxel distance, plus property duplicates |
| Solid stability | Legacy periodic 26-neighbor connectivity and wall screen | Periodic winding, open void, minimum feature, additionally face-connected/no point-weld gate |
| Solver | Periodic tetrahedra with positive-void scale | Solid-only fully integrated hex8 with independent same-physics reference |
| Tensor validation | Legacy numerical preflight and basic properties | L1–L8, full Kelvin norms, per-invariant cubic errors, directional constants |
| Conditioning | `[E, rho, nu]` | `[log10 E_Hill, rho, nu_Hill, log10 A]`, with a pre-approved ν-demotion rule |
| Validation | Historical matched baseline generation tests | Capacity-first qualification, full pilot, independent checks, refinement, integrated dry run and G1–G12 |
| Reuse | Historical controls | Fresh geometry, labels, split and model training inputs |

## 10. The active v1.2 geometry and acceptance contract

### 10.1 Deterministic family recipes

The new geometry is defined in [golden_families.py](../src/geometry/golden_families.py) and the conditional candidate in [golden_random_field.py](../src/geometry/golden_random_field.py). A recipe captures the family, requested density, construction mode and geometric parameters. Randomness is used to choose parameters, followed by deterministic rasterization at voxel centers. Every attempt records the stable family, slot ID, retry index, master seed `20261108` and exact recipe. Seeds derive from SHA-256 of these inputs and use NumPy PCG64, so regeneration does not depend on Python's process-randomized hash or input position in a manifest.

For struts, periodic distances from a voxel center to the line segments and joints determine occupancy. A radius threshold is selected to match density. The class multiplier controls the relative radii of different types of rods, and joint factors enlarge intersections. Their ranges are respectively 0.7–1.3 and 1.0–1.6. Hybrid modes mix axial and diagonal strut classes, providing distinct geometry at the same density.

For the sheet/network families, consider physical unit cell coordinates `u` and angular coordinates `x,y,z = 2 pi u`. The trigonometric fields define shapes via level sets. An implicit sheet uses points whose field deviates from an offset by at most a threshold, whereas a network uses the field below a threshold.

| Active family | Geometry and variation |
|---|---|
| `cubic_strut` | Axial rods through the periodic origin with an optional cubic/BCC hybrid combining diagonals and class-specific radii. |
| `bcc_strut` | Center node joined to eight corner images along body diagonals, with optional hybrid axial struts. |
| `gyroid` | `sin(x) cos(y) + sin(y) cos(z) + sin(z) cos(x)`, sheet or network, with shifted sheets and optional blends with Schwarz-P. |
| `schwarz_p` | `cos(x) + cos(y) + cos(z)`, sheet/network and optional blends with gyroid. |
| `diamond_nodal` | `cos(x) cos(y) cos(z) − sin(x) sin(y) sin(z)`, a Diamond-type nodal approximation, sheet/network. |

Offset is sampled as `a * sigma(F)` with `a` between 0 and 0.5, and `sigma(F)` the population standard deviation of the field over voxel centers. Sampling both positive and negative offsets earlier produced physically equivalent mirror or translation twins. The restricted range retains meaningful variation. For supported blended modes, `F_w = (1−w)F_own + w F_other` with weight `w` sampled from 0.05–0.95. The original parent family is retained in the recipe record. Blends and offsets require actual cubic elastic verification. Each cell contains one period across each edge, since doubling the field periods creates a smaller subcell replication rather than a distinct continuum structure.

`octet_truss` remains an FCC strut generator for diagnostics, following its exclusion under DL-4. Screening found 49/50 pinched candidates in one recipe audit, and only 2/100 candidates passed the combined V1–V3 plus V6 checks in the retry audit. The active library retains the generator for scientific benchmarks. `sym_random_field` is a possible cubic-symmetrized random Fourier-field candidate, gated by a converged five-family capacity below 2,000. Any inclusion requires independent eligibility evidence and enough new separated capacity to address the shortfall. The conditional screening code exists and the actual decision remains open.

### 10.2 Attainable density and exact symmetry

The requested density range is 0.10–0.60, organized into ten bins of width 0.05, with accepted achieved density 0.09–0.61 and an absolute discrepancy from the requested density of at most 0.01. Rasterization uses an attainable-threshold search. It determines the occupancy threshold that comes closest to the target, respecting a `1e-12` inclusion tolerance and whole tied value groups. If two attainable counts are equally close, choose the lower density. Tied values often correspond to symmetry-equivalent voxel positions. Including them together preserves geometric equivalence and protects against silently choosing unequal symmetric elements.

At 64³, quarter-cell translations are represented by exact integer shifts of sixteen voxels. Translated affine symmetries of gyroid and Diamond-type geometries can therefore be tested without resampling. Fixing a resolution divisible by four is a deliberate numerical and geometric decision. Actual elastic symmetry is screened by L5 even when the recipe is intended to be cubic.

### 10.3 Geometry acceptance V1–V6

The primary geometry filter is [golden_geometry.py](../src/validation/golden_geometry.py), assembled with [golden_acceptance.py](../src/validation/golden_acceptance.py). A separate implementation [golden_independent.py](../src/validation/golden_independent.py) provides independent sampled checks at release. The gates run before label computation, ensuring that invalid geometry is rejected at comparatively low cost.

| Gate | What the gate measures | Reason |
|---|---|---|
| V1 Density | The achieved density lies within 0.09–0.61 and within 0.01 of the requested density for recipe generation. | The array must faithfully represent the stated density, and unreachable targets are recorded. |
| V2 Periodic solid connectivity | One 26-connected solid component with periodic cycle lattice equal to `Z³`. | The repeated solid has three-axis periodic continuity; a cropped-cell component count is inadequate. |
| V3 Open void | Every 6-connected void component has nonzero cycle-lattice rank. | Screens completely trapped voids, motivating an interconnected pore-space requirement. |
| V4 Minimum feature | Periodic opening by a 19-voxel digital ball removes no more than calibrated `eps_open` of each phase; opened solid still satisfies the full winding constraint. | Thin necks and walls are screened while limited concave joint-tip loss is tolerated. |
| V5 Exact uniqueness | No already accepted/pending matching canonical identity under the 48-element cube group. | Identical or symmetry-equivalent arrangements should consume one unique geometry slot. |
| V6 Pinch and face connectivity | Face-connected solid, cycle lattice `Z³`, and zero pinch count. | Edge or corner-only connections can create a spurious welded load path in finite elements. |

Periodic cycle vectors are calculated while traversing a connected component and recording integer cell-wrap offsets. The difference when reaching an already visited voxel through a different path gives a winding vector. Full rank alone is insufficient for V2 because the integer lattice generated by all cycles must be the entire `Z³`, covering each repeated cell class. The integer-minor GCD condition helps detect incomplete winding lattices. V3 is a weaker nonzero-rank requirement for each pore component because it tests whether the pore continues through periodic copies.

V4 uses morphological opening (erosion followed by dilation) of solid and void with the digital ball of offsets `o` satisfying `|o|² ≤ 2` in the 3×3×3 neighborhood. It removes thin regions and trims some creases, so a zero-removed-material rule would reject legitimate joints. The fraction of each phase lost through opening and the post-opening topology jointly distinguish mild geometric clipping from lost connectivity. Two hand-built thin-feature must-fail fixtures parameterize the calibration, and the code audit strengthened them to require valid pre-opening connectivity so they test the opening criterion meaningfully.

V6 matters because the solid hex8 mesh shares nodes at corresponding edges and corners. Two cubes touching only at a point would have a shared displacement degree of freedom in such a discretization, potentially transferring force through a finite stiffness that does not represent a robust continuum connection. Face-connected solid continuity and the explicit local pinch motifs screen this issue. Neither the voxel wall criterion nor the trapped-void screen establishes process-specific printable limits. The three-voxel feature scale corresponds to `3/64` of the normalized unit-cell length, and its physical size depends on the later fabrication scale.

### 10.4 Exact identity and global separation

Raw voxel SHA-256 is computed with a resolution-tagged format and little-endian packed bits in C-order. This creates a stable content identifier. The canonical hash is the smallest raw hash over all 48 operations of the cube group, comprising 24 proper rotations and 24 orientation-reversing operations. This handles exact geometric equality under permutations and reflections of the grid. It does not roll the array during canonical hashing. Translation-aware separation handles periodic origin shifts separately.

Given two occupation grids A and B, `delta_nd` is the minimum fraction of mismatching voxels over those 48 operations and all periodic cyclic translations. Computing every translation directly would be expensive. FFT cross-correlation computes overlap for all translations of each orientation simultaneously. The minimum Hamming distance follows from maximum solid-solid overlap.

```text
corr_g = IFFT(FFT(A) * conjugate(FFT(g(B))))
overlap_max = max over cube orientations g and shifts of corr_g
delta_nd(A, B) = (number_solid_A + number_solid_B - 2 overlap_max) / R³
```

The threshold is `tau_nd = 0.02`. Since density difference is always at most the Hamming difference, comparing only candidates within an absolute density window of 0.02 is lossless at this rejection threshold. The implemented geometry separation index also uses safe patch and Fourier bounds to avoid exact FFT comparisons whenever the result is already mathematically certain. This is important at 64³ because the candidate-to-anchor workload grows as the accepted anchor set grows. Raw and canonical hashes, blocker identities and distances support auditing.

Separation is global across families. A rotated, reflected or translated copy of a geometrical pattern should occupy one quota slot regardless of its family metadata. A shape with a different recipe but effectively identical voxel occupancy also contributes very little additional geometric training information. The stricter separation metric therefore informs capacity as much as it protects data splits. The 48 orientation operations are used for deduplication and the generated-cell symmetrization protocol. The training augmentation rule remains the 24 proper rotations. See [golden_similarity.py](../src/geometry/golden_similarity.py) and [the formal separation definition](../DATASET_SCOPE.md#33-hash-identity-and-similarity).

### 10.5 Deterministic attempts, retries and blockers

There are ten requested-density strata. Each stable slot is assigned a requested density from its attempt-zero seed, and retries preserve that density while changing recipe details. Fixed pass ordering with seeded family permutations avoids favoring an alphabetically early family. Each slot is allowed at most ten attempts, and the overall production attempt cap is ten times the accepted target. A qualifying geometry is compared against all earlier accepted cells and all earlier geometry-passing cells in its current retry pass, including candidates that may later fail FEA or labels. The same-pass policy prevents a change in blocking behavior when FEA tasks finish in different orders.

Rejection due to an earlier anchor that later fails labels is deliberately one-way. The efficiency cost is measured in the coverage report. Once a pass ends, failed anchors are removed for later passes. The final local scheduler correction preserves original blocker order across worker batch boundaries and resume. Equal-in-content ledger replay therefore measures more than merely whether accepted IDs agree. It compares recipe identity, geometry diagnostics, blocker IDs, outcomes and tensors in original attempt order.

### 10.6 Tensor and property acceptance L1–L8

Once a separated candidate succeeds in all six solver cases, [golden_labels.py](../src/validation/golden_labels.py) applies the physical and numerical label checks. The checks are independent of the geometry protocol. A geometry can be topologically valid while exhibiting an unacceptable or incomplete numerical label.

| Gate | Requirement |
|---|---|
| L1 | All tensor entries and derived elastic values finite. |
| L2 | Relative Kelvin symmetry error ≤ `1e-6`, record preceding asymmetry and symmetrize. |
| L3 | Minimum Kelvin eigenvalue ≥ `1e-6`, to enforce positive-definite stiffness with the declared floor. |
| L4 | Voigt stiffness bound `rho C_s − C` positive semidefinite within numerical tolerance `−1e-6 rho`. |
| L5 | Relative full-tensor cubic projection error ≤ 0.02 and each weak/invariant residual for K, `c11−c12`, and c44 ≤ 0.02. Record all values and report the median symmetry-defect flag. |
| L6 | Recomputed derived scalar properties agree with stored values at relative `1e-9`. |
| L7 | Hashin–Shtrikman bulk-bound warning with calibrated `hs_slack`, clamped to 0.01–0.05. Record violations. |
| L8 | Reject a property duplicate if all three cubic invariants are within relative `1e-3` of an earlier accepted cell and density differs by at most 0.001. |

L4 prevents physically implausible stiffness greater than the imposed Voigt upper bound for the modeled solid fraction. L5 identifies tensors that are outside the intended cubic elastic class, even when the global norm appears satisfactory. Its implementation checks the full residual actions on hydrostatic, normal-deviatoric and shear subspaces so cross-coupling errors cannot be hidden by examining diagonal blocks alone. L6 catches incorrect extraction or serialization. L8 provides an independent check of mechanical redundancy when geometry distance alone considers two cells sufficiently different.

For the Hashin–Shtrikman (HS) check, the relevant bulk bound in the active contract is

```text
K_s = E_s / (3(1 - 2 nu_s))
G_s = E_s / (2(1 + nu_s))
K_HS = 4 G_s K_s rho / (3(1 - rho) K_s + 4 G_s)
```

The tolerance multiplies the bound by `(1+hs_slack)`. The slack is derived from the 95th percentile of measured maximum per-invariant refinement differences. Conforming finite-element discretization can overestimate stiffness of a fixed voxel solid, particularly near thin features. V1.2 therefore keeps a recorded L7 warning and derives an empirical slack from refinement, preserving the separate L4 hard physical check. This avoids silently deleting families because of a poorly justified ultra-small bound slack. Calibration remains pending until the full refinement study.

## 11. Phase 0 capacity and calibration

### 11.1 The capacity-first rule

Phase 0 creates and screens geometries using the same core recipe, validation and separation rules intended for production. It avoids the cost of FEA until there is evidence that sufficient distinct geometry is available. Begin with 5,000 actual candidates per family, then double to 10,000, 20,000 and 40,000 as necessary. All family counts use the same selected threshold for each comparison. A family is considered saturated when its retained geometry count grows by less than 5% upon doubling. Its capacity is the retained count at the first qualifying doubling. A still-growing count at the 40,000-candidate ceiling remains an unsaturated lower bound.

The study runs three identity/separation audits (proper rotations, 48 cube orientations and full translation-invariant separation) at thresholds 0.01, 0.02 and 0.04. The adopted production separation threshold is 0.02. The comparison is a sensitivity report rather than a search for a permissive threshold. Similarly the seeded family order is compared with a fixed ascending family order to assess greedy-order dependence.

Opening tolerance uses the initial grid `{0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04}` with a subsequent localized refinement by multipliers 0.5, 0.75, 1, 1.5 and 2, clipped to the allowed range. Choose the greatest separated geometry retention subject to the minimum strut-pass condition (90%), post-opening connectivity and mandatory must-fail fixture behavior. Ties select the smallest qualifying value. If no threshold meets the rule, the specified fallback is 0.02 with disclosure. The full curves and fixture outcomes are recorded. The Phase 0 code and checkpoint CLI are [probe_golden_capacity.py](../src/data/probe_golden_capacity.py) with [report replay](../src/data/golden_capacity_replay.py).

### 11.2 The completed local diagnostic

Early development probes exercised reduced count schedules and deterministic resumption, including the December 6 small five-family diagnostic which retained 309 under its applicable stream and threshold. The larger local campaign ran from 100 candidates per family through doubling rounds to 3,200. All six candidate rounds saved a checkpoint. The two-hour local budget was exceeded after separately authorized extensions, and the final reporting replay was recovered afterward from the completed checkpoint with a separate SQLite replay journal. The final report was completed December 20.

| Candidates per family | Cubic | BCC | Gyroid | Schwarz-P | Diamond nodal | Total separated |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 27 | 22 | 58 | 52 | 32 | 191 |
| 200 | 36 | 35 | 112 | 87 | 55 | 325 |
| 400 | 51 | 52 | 171 | 149 | 88 | 511 |
| 800 | 70 | 66 | 276 | 246 | 114 | 772 |
| 1,600 | 85 | 77 | 423 | 386 | 136 | 1,107 |
| 3,200 | 97 | 92 | 619 | 595 | 157 | 1,560 |
| Final doubling growth | 14.1% | 19.5% | 46.3% | 54.1% | 15.4% | 40.9% |

The 16,000 attempts contained 320 candidates per family and density bin. No recorded seed or held-density discrepancies were found. The final diagnostic thresholds were `eps_open=0.04` and `tau_nd=0.02`. The two mandatory thin-feature fixtures gave the expected rejections (zero false negatives among two fixtures). The full translated-distance audit retained 2,868 at threshold 0.01, 1,560 at 0.02 and 602 at 0.04. Ascending-family replay retained 1,559 compared to 1,560 under seeded order. Report-only recovery reprocessed 11,499 eligible replay records in 26 min 17 s. All five final growth rates exceed 5%.

The output therefore provided empirical lower-bound evidence and an opening value for the provisional pilot. It did not reach converged capacity or establish support for the qualified release floor. Later December 21 corrections changed the candidate stream and feature fixtures, so the qualified capacity campaign must use the corrected, source-bound implementation. The earlier diagnostic remains a valuable record of sampling difficulty and replay correctness.

The owner approved DL-6 to close the local diagnostic and proceed with explicitly provisional development. The qualified server campaign starts afresh on the correct source. It can determine whether the lower-bound growth eventually saturates above the required floor and whether conditional random-field screening becomes necessary. See the [final diagnostic report](../outputs/phase0_local.CSbrgs/phase0_report.json), [exit checklist](PHASE0_2_DIAGNOSTICS.md) and [run history](../PROGRESS.md#2026-12-20--phase-0-diagnostic-result-review).

## 12. Phase 1 solver and validation implementation

### 12.1 The new solid-only hexahedral solver

The active solver `src/fea/golden_hex8.py` creates one trilinear eight-node hexahedron for every occupied voxel. Void elements are omitted, representing actual absence of solid. The previous tetrahedral diagonal subdivisions can introduce orientation bias, while the structured hex8 mesh preserves the intended grid-based cubic transformations. Fully integrated 2×2×2 Gauss quadrature is adopted. Each voxel contributes stiffness using the same isotropic base material and the full-cell volume normalization.

The implementation enumerates compact node IDs and groups periodic degrees of freedom using integer lattice coordinates modulo R. An expansion matrix maps reduced periodic displacements to all equivalent mesh nodes. FEniCSx and Basix construct the hexahedral mesh and displacement basis, and UFL expresses the elastic weak forms. The assembled operator is reduced using the expansion matrix. Three constant translation null modes are projected out of the reduced linear solve. SciPy conjugate gradient uses a projected diagonal preconditioner, and the expanded displacement is shifted to have zero solid-volume mean after a successful solve. This fixes the mathematical translation freedom without imposing an independent physical restraint on the cell.

All six prescribed strain load cases use this reduced operator. The solver checks each residual against the configured `1e-8` relative tolerance and records the iteration count, status, near-tolerance flag, assembled mesh information and time. Production rejects an invalid zero right-hand side per its documented numerical policy. Analytic solid-cube and heterogeneous laminate tests have separate benchmark-only handling for exactly balanced zero force, where zero fluctuation is a correct closed-form solution. Only six converged load cases produce a full stiffness tensor.

An important implementation detail is that each cell solve is serial with respect to MPI ranks and runs in its own independent process when using multiple workers. Multiple candidate cells can be labeled concurrently across server CPUs. A single cell's numerical reductions remain governed by the frozen worker/thread environment. At 128³ refinement, the same 64³ geometry is subdivided into eight hexahedra per original occupied voxel. That can be much more costly in RAM and iterative solve time, so the planned refinement campaign is a separate server workload. See [golden_hex8.py](../src/fea/golden_hex8.py).

### 12.2 Analytic checks, symmetry and independent computation

Analytical verification exercises special materials with known effective stiffness. The homogeneous solid cube must recover the isotropic base-material tensor. The two-layer heterogeneous cube contains equal volumes with modulus values 1 and 0.5 and Poisson ratio 0.3. The exact solution follows traction continuity normal to the interface and compatible in-plane strain. Checking the full tensor with interfaces normal to x and y then comparing the rotated solution verifies both material handling and component permutations. The benchmark-specific material-scale interface is used only for these cases.

Translated symmetry fixtures test whether the solver reproduces the cubic elastic symmetry expected of carefully generated periodic configurations. Some operations combine rotation/reflection and a quarter-cell translation; origin-centered permutations alone would miss those symmetries. The code finds exact affine operations that leave each fixture invariant. These actions later support soft generated-geometry symmetrization.

Independent checks are especially important because a repeated solve using identical numerical code can reproduce the same systematic mistake. The active independent solid-only reference assembles fully integrated eight-node elements separately and checks the same physical/discrete problem without relying on the primary FEniCSx assembly path. Fully integrated FFT-preconditioned positive-void reference calculations at `1e-6` and `1e-8` also examine sensitivity to a fictitious stiffer void phase. Together, the suite provides both an independent same-physics check and a diagnostic separating material-contrast differences from discretization errors. Code includes [golden_reference_hex8.py](../src/fea/golden_reference_hex8.py), [golden_fft.py](../src/fea/golden_fft.py), [golden_benchmarks.py](../src/fea/golden_benchmarks.py), and [qualification CLI](../src/fea/qualify_golden.py).

### 12.3 Scientific code audit and optimization

Before and alongside the bounded real numerical campaign, the implementation was reviewed for errors that could affect the geometry stream, qualification evidence or computational cost. The December 21–22 code audit found the following substantive issues and implemented corrections.

| Area | Defect or risk | Resolution |
|---|---|---|
| Density inversion | Threshold search could miss a closest attainable density across a tied occupancy plateau. | Search actual monotone achievable counts and preserve the chosen tolerance-aware threshold. |
| Random recipe variety | Density and first radius multiplier shared a random draw, mode cycling correlated modes with density bins, and joint distance could use the wrong radius class. | Distinct deterministic draws, density-stratum mode cycling and class-specific node distances. |
| Opening fixtures | Earlier thin-feature cases failed topology even before V4. | Stronger otherwise-eligible thin fixtures so opening failure measures the intended gate. |
| Symmetry and twins | Rotation-only audit could merge reflected grids, and affine tests needed exact allowed shifts. | Correct family sets, proper rotation audit and exact affine-operation enumeration. |
| Capacity bins | Using last-round bin counts could disagree with a family's first saturation-round count. | Preserve saturation snapshots and reconcile family/stratum totals. |
| Greedy blockers | Earlier geometry-passers could be omitted from same-pass checks, or labels could reorder diagnostic blockers. | Preserve all required anchors and fixed attempted-order blocker lists. |
| Cubic residuals | A global norm and diagonal-block comparisons could miss errors in weak modes and cross-couplings. | Check Kelvin residual actions on three subspaces and reject indefinite tensors. |
| Pilot selection | Tiny samples could concentrate in early density partitions and underestimate Poisson span. | Spread stratified selections, validate bounds and use stratified bootstrap with disclosed singleton strata. |
| Evidence binding | Reports and dry-run configuration did not always establish exact source and cell membership. | Bind report, configuration, geometry and implementation hashes; compare reconstructed complete dry-run config. |
| Runtime estimate | Pooled yields and checking the time-optimal target only once could hide failure under joint attempt/time limits. | Family-aware resampling, quota-prefix search and joint feasibility criterion. |
| Performance | Repeated orientation FFTs, redundant comparisons, expensive checkpoint rewriting and excessive mesh memory. | Safe bounds, symmetry-aware reuse, cached descriptors, compact node indices and transactional SQLite checkpoints. |

The optimized exact similarity calculation in one synthetic symmetry-rich 64³ pair benchmark decreased median pair-comparison time from about 203.9 ms to 9.9 ms with identical measured distance. This is a measured microbenchmark; campaign throughput still depends on candidate diversity and number of anchors. The complete optimization evidence and limitations are in [the scientific code audit](PHASE0_2_DIAGNOSTICS.md). Local regression tests establish the implemented mechanisms, while qualified numerical tests and full capacity measurements validate their behavior at the required workload.

## 13. Phase 2 pilot and numerical qualification

### 13.1 Why a qualified pilot is mandatory

Geometry capacity gives a ceiling on distinct geometries, not a guarantee that their elastic labels will converge or satisfy cubic symmetry. The production pilot therefore measures multiple additional quantities in a representative, stratified sample before committing to thousands of FEA labels. It also freezes the environmental and geometric settings that need to remain identical throughout production and audits.

For each eligible candidate family, generate 100 recipes in each of ten requested-density bins, yielding 1,000 per family. Reproduce geometries from the recorded recipes, apply V1–V6 and global separation, then solve a representative 30 geometry-passing cells. Selection cycles through density and mode partitions, sorting by seed, so no one mode or density corner dominates. Report attempted, accepted, rejected and insufficient-support counts, as well as FEA convergence and the label gates.

A family remains eligible only if all required conditions hold.

- All pilot recipes regenerate bit-identically in the frozen environment.
- At least 400 of the 1,000 geometry attempts pass the required geometry checks and uniqueness.
- At least 30 geometry-passing cells exist for FEA and at least 27 of 30 solves converge.
- At least half of the converged solves pass the cubic budget. L7 warnings are reported.
- The converged Phase 0 capacity for that family is at least 150 separated cells.

A density bin is supported only if at least 15 of its 100 pilot recipes pass the geometric and uniqueness criteria and the converged capacity report retains at least five separated cells in it. Unsupported parts of the density domain and failed families are removed from production support and disclosed in the data card.

### 13.2 How the pilot resolves the conditioning space

The active target vector is `[log10 E_Hill, rho, nu_Hill, log10 A]`. E and A can span strongly varying positive scales, so log transformation gives more suitable coordinates for interpolation and nearest-neighbor distances. The density and ν remain linear. The training dataset will supply train-only means and standard deviations for the exact final feature vector. Raw scalars and directional constants remain stored even though the model receives transformed inputs.

For illustration, a hypothetical property vector with `E_Hill = 0.1`, `rho = 0.3`, `nu_Hill = 0.25`, and `A = 2` becomes `[-1, 0.3, 0.25, 0.30103]` before standardization. Each entry is then centered and scaled using the frozen training statistics. These numbers illustrate the input transformation; their joint physical attainability must be assessed against actual released support and numerical witness geometry.

The pilot examines the empirical `nu_Hill` range both per family and overall, with a 95% stratified bootstrap interval. If the entire overall interval lies below a span of 0.05, ν is demoted automatically under the owner-approved rule. The resulting input becomes `[log10 E_Hill, rho, log10 A]`, with Poisson ratio still available in the stored labels and reports. If the upper confidence limit is at least 0.05, retain ν as a conditioning coordinate. This avoids committing model capacity to an effectively constant variable. A pilot with too few data in a stratum yields unreliable or degenerate bootstrap evidence and requires careful interpretation. The qualified endpoint remains the measured span in the full representative campaign. Implementation is in [golden_pilot.py](../src/data/golden_pilot.py) and [the pilot runner](../src/data/run_golden_pilot.py).

### 13.3 The first provisional numerical campaign

After DL-6, the local 64³ bounded real campaign used ten recipes per requested-density bin and up to three FEA solves per family (500 recipes across five families, one worker). The solid cube passed, with maximum entry relative error `1.86e-11`. All five symmetry fixtures passed, with largest recorded residual `1.70e-12`. The pilot retained 213/500 separated geometries, all 15 selected FEA cases converged and 14/15 passed labels. One Schwarz-P blend exceeded the cubic residual allowance. The initial 15 truss-scaling solves converged but the three scaling comparisons failed. The original FFT comparison passed only one of five representative cells under both the global and invariant limits. The 128³ refinement was interrupted during its first fine-grid solve by the owner's direction.

This campaign was scientifically informative because actual numerical comparisons exposed open issues that code-only tests could not settle. It motivated a review of whether the quantities and separate solver discretizations being compared actually described the same physical observable. Artifacts are listed under [the provisional numerical qualification](../outputs/README.md#golden-v12-provisional-numerical-qualification--2026-12-22).

### 13.4 The truss scaling review and DL-7/DL-9

The slender idealized axial laws used in the scaling study are approximately `E100/E_s ≈ rho/3` for axial cubic rods, `E100/E_s ≈ rho/9` for an ideal octet, and `E100 ∝ rho²` for bending-sensitive BCC direction response. An ideal rod axial model derives a stiffness tensor by averaging fourth-order dyads of the rod orientation `n`, proportional to `rho E_s <n⊗n⊗n⊗n>`. Such laws assume slender members and idealized joints. At finite voxel resolution, joint overlap and topology, achievable radius, and numerical locking can change response.

The original BCC and octet analysis compared Hill-averaged values to ideal directional laws. For the ideal axial octet tensor, cubic directional compliance gives the 1/9 coefficient for E100, while the Hill modulus coefficient is `53/333`. For ideal axial BCC, `c11 = c12`, so the normal-deviatoric stiffness tends toward zero in the axial limit, and Hill averaging includes different modes from directional E100. These are different elastic summaries and can show different density scaling. DL-7 corrected the comparison observable.

Using the recorded converged directional values, the corrected cubic ratios were 1.233–1.359, BCC E100 exponent 2.477 and octet E100/(`rho E_s/9`) ratio 1.419–1.748. Thus the original scaling thresholds still failed after correcting the observable. A lower-density local geometry feasibility study from density 0.025–0.10 found cubic and BCC fixtures satisfied V2/V6, while all five octet fixtures were pinched. The lower-density cubic ratio was 1.098–1.233, and BCC directional exponent was 2.320 compared with the old `2 ± 0.2` criterion. No claim of the ideal asymptote at fixed 64³ follows from these data.

DL-9 consequently restored exact heterogeneous laminate tests as mandatory numerical acceptance criteria and kept truss scaling as a required disclosed scientific diagnostic, including invalid geometry, radius/density, all measured differences and fitted exponent. This decision uses known exact continuum solutions and independent same-physics checks for the solver gate while retaining the finite-density asymptotic evidence as context. The numerical verification thresholds, required independent representative samples, geometry gates, release size and fixed resolution remain unchanged.

### 13.5 The independent solver discrepancy and DL-8

The original forward-difference FFT calculation evaluated a different discretization and used fictitious positive-void stiffness. Convergence of each solver only demonstrates that it solved its own discretized equations to the specified residual. It does not ensure that the other scheme models the same interface response or converges to the same answer at this resolution.

The worst prior case was Diamond nodal, with the following measured comparisons against the primary hex8 solver.

| Reference discretization/material | Relative Kelvin Frobenius error | Maximum invariant error |
|---|---:|---:|
| Original forward-difference FFT, void `1e-6` | 0.17205 | 0.16360 |
| Fully integrated FFT, void `1e-6` | 7.24e-5 | 1.30e-4 |
| Fully integrated FFT, void `1e-8` | 7.25e-7 | 1.30e-6 |
| Independently assembled solid-only hex8 | 6.01e-9 | 4.48e-10 |

The corrected fully integrated material-contrast calculation drastically reduced the discrepancy and showed approximately contrast-proportional changes in this example. The independent zero-void solver agreed to the required same-discretization precision. Ten provisional same-physics comparisons across the five active families (two each) passed locally, with maximum global error `6.01e-9` and maximum per-invariant error `2.53e-9`. The full approved primary-plus-two-contrast comparison protocol was run on the worst prior Diamond nodal case; all load sets converged. The higher-contrast diagnostic exceeded the old invariant comparison tolerance and is reported as a material-contrast difference under DL-8.

The revised scientific protocol requires a fresh representative comparison across **at least ten qualified pilot cells covering every included family**, using the independently assembled solid-only hex8 reference, and requiring both Kelvin Frobenius and maximum per-invariant errors ≤ `1e-4`. Both positive-void comparisons must converge and be disclosed at their specified contrasts. The ten-cell local provisional primary comparisons and one complete protocol case support local implementation confidence, while the full qualified comparison remains server work. The detailed derivations, reference tables and artifacts are in [Phase 0–2 diagnostics](PHASE0_2_DIAGNOSTICS.md) and [the measured results](../outputs/README.md#2026-12-22-production-readiness-follow-up).

### 13.6 Exact numerical gates and refinement

The full Phase 2 numerical qualification requires the source-bound homogeneous cube, translated symmetry fixtures, exact x/y laminate tensors and rotation, independent same-physics/contrast comparisons and the low-density scaling disclosure. Cube and laminate entry errors and laminate rotation use tolerance `1e-6`. The symmetry benchmark requires cubic residual ≤ `1e-6`. Regular accepted cells may have global and weak-mode cubic residual up to 0.02 under L5. The stricter fixture checks help distinguish solver defects from real deviations caused by varied geometric recipes.

Refinement uses twenty representative geometries. Each original hexahedron is subdivided into eight finer cells, preserving precisely the same physical voxel solid. The finite-element solution is then compared at the finer discretization against the original tensor for the same geometry. Report relative Kelvin Frobenius error and the four per-invariant errors for K, `c11−c12`, c44 and E_Hill. The 95th percentile of the maximum per-invariant errors calibrates `hs_slack` in `[0.01,0.05]`. The median maximum invariant error above 5% is explicitly disclosed as discretization sensitivity. Production labels remain calculated on the prescribed 64³ voxel mesh.

This refinement assesses FE mesh discretization error at fixed voxel geometry. It cannot measure how well the binary voxel surface approximates an underlying ideal smooth surface or fabricated structure. The twenty-cell refinement remains uncompleted and cannot be inferred from the successful local laminate or same-mesh comparisons.

### 13.7 The 200-attempt integrated dry run and target freeze

After the representative pilot, numerical checks and refinement, the finalizer constructs a dry-run-ready configuration from qualified capacity, supported bins and family inclusion. A real 200-attempt integrated dry run tests the entire attempt pipeline, including geometry generation, all rejection gates, parallel FEA, deterministic checkpoint writing, reopening mid-run, HDF5 readback and independent uninterrupted replay. The dry run measures wall time and per-family acceptance costs under the same worker/thread/reduction settings intended for production.

For qualified family capacity `capacity_f`, cap each family at 2,000 and account for supported bins. Let `capacity_total` be the sum of eligible capped capacities. The initial target is

```text
initial_target = min(10000, floor(0.9 * capacity_total))
```

The safety margin reserves some of the measured supply rather than targeting the whole estimated capacity. In order for the 0.9 factor alone to admit 2,000 accepted cells, the eligible capped supply must be at least 2,223, before applying runtime, density support or label yield restrictions. The release floor cannot be bypassed with a smaller qualified output.

As a hypothetical sizing example, if five eligible families each support 600 separated cells after calibration and bin restrictions, `capacity_total = 3,000`. The initial target would be 2,700 cells. If the measured joint runtime/attempt projection supports only 2,300, freeze 2,300 if every other qualification gate passes. If it supports only 1,900, the qualified release floor remains unmet and the campaign needs a documented decision about compute/time or scope before proceeding. Actual counts must come from the converged server reports.

The time projection runs 10,000 bootstrap replicates using seed `master_seed+1`. It resamples observed acceptance and per-attempt cost within families, scales by actual observed wall time and evaluates seeded family quota prefixes, checking both the 120-wall-hour production limit and ten-attempts-per-target cap. A zero-success bootstrap replicate for an active family requires infinite projected attempts/time and therefore reduces feasibility. The chosen target is the largest supported quota prefix jointly feasible with probability at least 97.5% under the empirical projection. The projected time still depends on stationarity of the sampled yields and throughput, and long-run separation exhaustion must be monitored during production.

The finalizer verifies the exact Phase 0 evidence, pilot membership, benchmark results, same source fingerprint, actual dry-run report, complete dry-run configuration and independent replay. Only then may it emit `config_frozen.yaml` with `qualification_status: frozen` and its linked `pilot_evidence.json`. The freeze records final family eligibility, supported density bins, target size, opening threshold, HS slack, ν decision, solver settings, resource policy, translation actions and report hashes. Draft entries are intentionally unresolved until the measured evidence supports them. The local smoke and provisional configurations are explicitly barred from qualified production. See [finalizer source](../src/data/finalize_golden_pilot.py), [integrated dry run](../src/data/run_golden_dry_run.py), and [server qualification commands](SERVER_QUALIFICATION.md).

## 14. Production, release and data integrity

### 14.1 What will happen during production

After Phase 2 exit and separate authorization, the frozen config and evidence bundle are passed to `src.data.generate_golden`. The production entry point checks source identity and hashes of the real qualification reports. It validates the resolved capacity, target size, settings, supported families and evidence before running solves.

Production generates stable recipe slots in seeded quota order, checks geometry sequentially against the shared cross-family separation index, and submits only separated candidates for FEA in bounded independent worker batches. Acceptance decisions are committed in deterministic attempted order. The label checks reject incomplete, nonfinite, indefinite, over-bound, noncubic or property-duplicate candidates. Passing rows are added to the accepted list with their raw tensors, recipe provenance and all diagnostics.

An append-only SQLite journal makes the process resumable across repeated job allocations. The durable record includes every outcome, including `rejected_unreachable`, `rejected_geometry`, `rejected_duplicate`, `rejected_near_duplicate`, `rejected_solver`, `rejected_label`, and `accepted`. The raw packed grid, hashes and solver information support exact verification. A resumed campaign must use identical configuration, implementation and evidence identity. This prevents a changed parameterization or numerical solver from silently mixing results with an existing run. Runtime timing values can differ on replay, while the deterministic candidate decisions and stored labels must agree.

The configured target, family quota and attempts cap limit execution. Shortfalls should be handled within the approved target/family rules, and below 2,000 accepted cells the qualified release remains unavailable. Production-scale shortfall redistribution, blocker accounting and full audit/report review remain on the Phase 3 work register. Existing code provides the production journal, batching, normalization, staging export and initial release safeguards, with final G1–G12 evidence and packaging pending. See [golden_production.py](../src/data/golden_production.py), [generate_golden.py](../src/data/generate_golden.py) and [Phase 3 progress](../PROGRESS.md#4-phase-3--production-work-prepared-in-advance).

### 14.2 Splits, normalization, and evaluation targets

Once accepted cells exist, assign individual separated cells to train/validation/test at 80/10/10, stratified by family and five achieved-density bins with a global one-percentage-point tolerance. Global geometry separation already guarantees the approved minimum geometry distance, so the group identity is the sample identity. The split must preserve separation and avoid leakage. The train partition alone supplies normalization mean and population standard deviation for the adopted conditioning vector and raw-label statistics; the feature order and training identity hash are saved. A zero-variance accepted conditioning coordinate fails the release requirement.

The test labels are used as valid witness targets. Distance to the nearest training cell is measured in standardized conditioning space. The top `ceil(0.25 N_test)` farthest cells are flagged hard. This property-distance definition quantifies the difference between reconstructing sparsely covered targets and those close to existing train points. A property-leakage report also measures the fraction of test cells whose nearest train neighbor is within relative E 2% and absolute density 0.01. Geometry separation and property closeness describe different forms of similarity. The lookup baseline and hard-target indicators account for both concerns during interpretation.

### 14.3 Release contents and what each file means

The qualified release will live at `data/golden/`, as an immutable checksummed directory. The intended schema is documented in [DATASET_SCOPE.md](../DATASET_SCOPE.md#8-release-contents).

| Artifact | Contents |
|---|---|
| `dataset_train.h5`, `dataset_val.h5`, `dataset_test.h5` | Accepted binary 64³ `uint8` voxels, symmetrized float64 stiffness `(N,6,6)`, float64 conditioning `(N,D)` and directional constants `(N,3)`, sample/family IDs, raw hashes and canonical recipe JSON. |
| `manifest.parquet` | One row per accepted cell with full family, geometry, label, residual, runtime, solver and recipe metadata. |
| `ledger.parquet` | One row per attempt, passing or rejected, with mutually exclusive primary outcome and secondary warnings. |
| `splits.parquet` | Sample identity, split, group ID and hard flag. |
| `normalization.json` | Train-only statistics, feature order and identity hash. |
| `config_frozen.yaml` | All pilot-resolved settings, supported families/bins, sizes, solver and acceptance parameters. |
| `environment.lock` | Reproducible package/environment identity; code revision and report hashes establish source provenance. |
| `qa/`, `eval/` | Qualification, coverage, numerical verification, leakage, lookup and evaluation evidence. |
| `checksums.sha256`, `data_card.md` | Integrity hashes, dataset description, measured ranges, rejection causes, scientific caveats, deviations and decisions. |
| `LICENSE_DATA`, `LICENSE_CODE`, `CITATION.cff` | Approved data CC-BY-4.0 and MIT code licensing, plus citation metadata. |

An HDF5 file provides efficient typed multidimensional arrays for loading by training and analysis code. Parquet stores tabular metadata, including provenance fields and independent checks. Both must agree with the journal and with each other by count and identity. An exported file without this reconciliation is merely staging output.

### 14.4 Mandatory release gates G1–G12

| Gate | Required proof |
|---|---|
| G1 Freeze | Qualified config, source revision and environment lock written and hashed before production. |
| G2 Geometry | All accepted cells pass V1–V6 and a separate geometry implementation agrees on a reproducible 5% sample, with required fixtures checked. |
| G3 Identity | All canonical hashes and IDs unique, recomputed from stored voxels, with `delta_nd` audit. |
| G4 Labels | Accepted rows pass L1–L6/L8, solver convergence and completeness. L7 warning rates disclosed. |
| G5 Solver | Qualified numerical tests plus a fresh single-threaded re-solve of 100 stored cells within `1e-6` global and `1e-4` maximum invariant errors, and at least ten independent comparisons. |
| G6 Splits | Translation/reflection-safe nonleaking geometry assignment, correct fractions, train-only normalization, hashed split file, and property-leakage report with intervals. |
| G7 Reconciliation | Ledger, manifest, HDF5 and checksums agree on all counts and IDs. |
| G8 Loadability | A clean-checkout loader reads every split with the declared shapes, types and units. |
| G9 Reproduction | Three reproducible batches regenerate exactly in the qualified environment and reproduce stiffness within the required tensor/invariant tolerances. |
| G10 Independent review | Teammate regenerates at least three accepted rows for every included family and supervisor signs off. |
| G11 Coverage | Publish family/bin counts, shortfalls, supported domains, converged capacity/threshold evidence, ν/Zener ranges, warnings, sensitivity and bootstrap intervals. |
| G12 Evaluation harness | Run the evaluation protocol and train-only lookup, including re-computation of twenty held-out cell labels. |

Before sealing, assemble the required reports and reviewed licensing/citation material, verify checksums and keep two verified copies on separate storage. Set the final release read-only. The learning-curve report at 25%, 50% and 100% of training data follows release and informs model work. The deferred `k=2` period diagnostic remains recorded as post-release work. These are production-release requirements, and they cannot be satisfied by a diagnostic ten-cell export. Commands and precise criteria are in [SERVER_QUALIFICATION.md](SERVER_QUALIFICATION.md) and [the release gate contract](../DATASET_SCOPE.md#11-release-gates-every-gate-is-mandatory-121-as-amended-by-dl-9-defers-the-period-diagnostic).

### 14.5 How generated cells will be evaluated under v1.2

The active evaluation protocol applies cubic symmetrization to the continuous occupancy using verified family-specific rotations/reflections and translations before thresholding at 0.5. This is required because a network output generally has only approximate symmetry and origin-centered averaging alone is insufficient for translated operations of gyroid-like structures. Any family action choices supplied to the evaluation harness must be recorded. Family IDs and recipe parameters in the golden dataset remain metadata rather than model-condition inputs. The final target and symmetrization selection procedures must respect the evaluation protocol and available information.

The resulting grid passes V1–V6 with the generated-cell density rule, then undergoes real production FEA and L1–L6/L8. L7 warnings are recorded. Compare achieved scalar properties and, where applicable, full tensor and invariant differences to the held-out target. Novelty is minimum `delta_nd` to train, with candidates within 0.02 counted as copies. Diversity is measured through average pairwise geometry distance and the number of separated candidates across repeated draws at a target. Report the overall and hard-subset metrics with 95% confidence intervals using the specified reproducible sampling. This protocol preserves the historical principle that candidate geometry and mechanical property verification are necessary for a scientific inverse-design claim.

The geometry/evaluation primitives, held-out lookup, hard targets, and staging adapters are implemented in [evaluation_golden.py](../src/evaluation_golden.py), [evaluate_golden.py](../src/evaluate_golden.py), and [golden_evaluation_manifest.py](../src/data/golden_evaluation_manifest.py). Full G12 execution and neural experiments require the actual qualified dataset and final evaluation configuration.

## 15. Final local engineering audit and evidence

### 15.1 What the completed audit established

The owner authorized the remaining workstation checks on December 22 and excluded the expensive qualified server campaign. The implementation was checked for geometry and numerical correctness, dataflow integration, resume semantics, evidence binding, test coverage and dependency/workspace hygiene. The complete final CPU regression suite passed **236 tests in 186.55 s**, including the real legacy FEniCSx regression fixtures. This is the final recorded count for the tested source, as opposed to earlier intermediate counts of 36, 51, 56, 59 or 233.

Specific new regressions cover deterministic blocker ordering when a worker batch or checkpoint boundary interrupts the same pass, a valid smaller target when the time-limited maximum target fails the attempt cap, and a synthetic full configuration-freeze workflow with exact report binding and rejection of a modified dry-run setting. These tests exercise the normal code paths and important failure modes. The synthetic fixture tests construct temporary evidence to validate the contract implementation. Scientific qualification still relies on real reports generated from actual server measurements.

The audit also inventoried historical and current local artifacts. Initially 251 tracked or non-ignored files were examined. Four redundant empty `.gitkeep` files were removed. Byte-identical report and data copies with distinct run provenance were preserved because their original paths can be referenced by evidence manifests. The broader local artifact inventory found 763 duplicate-content groups containing 1,817 additional copies, predominantly legacy voxel rows and run-specific reports or exports. Reading 12,918 NumPy headers, 20 HDF5 containers, 16 Parquet metadata records, 126 JSON reports and eight SQLite journals established basic file readability. Scientific validation of the new release still needs the dedicated gates.

Unused direct declarations for Gmsh and tqdm were removed from the Conda environment specification. The installed environment satisfied remaining requirements and passed `pip check`. A fresh-prefix Micromamba dependency solve from current Conda-forge metadata successfully resolved 403 packages in a dry run. No new environment installation was performed. The temporary solver-cache root was removed, and 12 disposable project cache directories were cleaned after testing. Ruff, duplicate-key YAML checks, Git whitespace checks and relative Markdown file references passed. Existing user work and experiment artifacts were retained. [Phase 0–2 diagnostics](PHASE0_2_DIAGNOSTICS.md) records the complete inventory and corrections.

### 15.2 Final current-source 64³ smoke campaign

The latest completed bounded campaign is under `outputs/golden_local_audit.q66rIf/`. It used four independent single-thread CPU workers and explicitly diagnostic configurations. The four real numerical reports carry the implementation SHA-256 `eadf7296c7ae6105b043b071c126876d550fb275139572dff5196d257ffff39e`, verified against the source at the end of the audit. The actual environment lock was captured. Its scope and results are

| Check | Recorded result |
|---|---|
| CPU regression suite | 236/236 passed in 186.55 s. |
| Independent environment smoke | Relative C1111 error `5.59e-15`. |
| Cube and five symmetry fixtures | 6/6 passed. |
| Exact heterogeneous laminate x and y | Maximum entry errors `3.85e-11` and `3.81e-11`, rotation error `1.90e-13`. |
| 50-recipe bounded pilot | 37 separated candidates; all five selected FEA solves converge and pass label acceptance. |
| Integrated local dry run | 25 attempts, ten accepted, 155.57 seconds in the primary journal. |
| Uninterrupted replay | All deterministic payloads and every recorded raw voxel blob match across the 25 attempts. |
| Diagnostic export | Eight train, one validation and one test cell. Geometry, labels, normalization, split, file reconciliation and loadability audit pass. |
| Evaluation adapter | Eight training cells and one held-out test cell materialized for evaluation. |
| Clean dependency resolution | Manifest dry-run solved, 403 packages. |

Source artifacts are the [fixture report](../outputs/golden_local_audit.q66rIf/fixtures.json), [laminate report](../outputs/golden_local_audit.q66rIf/laminate.json), [pilot report](../outputs/golden_local_audit.q66rIf/pilot/pilot.json), [integrated report](../outputs/golden_local_audit.q66rIf/local.json), [staging audit](../outputs/golden_local_audit.q66rIf/staging-audit.json), and [environment resolution](../outputs/golden_local_audit.q66rIf/environment-resolve.json). They are indexed in [outputs/README.md](../outputs/README.md#2026-12-22-final-local-phase-02-audit-campaign).

An important result of the dry run is that the 10,000-replicate runtime projection returned **zero feasible cells** at the 97.5% joint criterion for this tiny local sample. The limited family-level yield data and provisional capacities cannot support an optimistic qualified target. This is expected behavior of conservative projection with sparse evidence. The ten accepted diagnostic cells and complete replay still successfully establish the integration behavior of the pipeline within that sample and configuration.

### 15.3 Current readiness, interpreted accurately

**Golden v1.2 status.** Local Phase 0–2 diagnostics are complete. Phase 3 production requires qualified server evidence and a verified configuration freeze. See the [Phase 3 entry checklist](../PROGRESS.md#before-starting-phase-3).

Local implementation and bounded numerical verification work through Phase 2 is complete within the authorized audit. This includes substantial real FEA checks and successful end-to-end staging export of actual computed labels. The active implementation is ready to undergo a qualified server campaign.

Scientific production readiness requires additional measured evidence because the 16,000-attempt Phase 0 campaign was unsaturated and predates geometry-stream corrections. The 50-recipe pilot and ten-cell staging audit verify an explicitly local diagnostic configuration. All required representative numerical comparisons, 20-cell refinement and the real 200-attempt dry run need to be performed with qualified capacity and the actual server-bound environment. Phase 3 production and release readiness additionally require all remaining gate implementation/review and executed audit evidence. The final data release and new generative model have yet to be produced. These distinctions preserve the scientific validity of the results already achieved.

## 16. HPC transition and remaining work

### 16.1 Known server resources

The user has provided [HPC_CONF.md](HPC_CONF.md), which records preliminary environment and Slurm findings. The compute-node allocations will be managed by the user rather than by direct assistant access.

| Resource | Recorded preliminary finding |
|---|---|
| Relevant compute nodes | Two nodes (`asaicomputenode02`, `asaicomputenode03`). |
| CPUs | 96 reported on each compute node. CPU model/topology needs verification on the actual allocation. The master node has a separately documented AMD EPYC configuration. |
| RAM | Approximately 770 GB and 768 GB reported for the two compute nodes. Actual per-job allowed memory remains unknown. |
| GPU hardware | Two A100 GPUs reported per compute node, with successful allocation and driver compatibility pending. |
| Scheduler | Slurm 24.11.0, `workq` partition, `normal` QoS, `cluster` account, 72-hour maximum partition wall time. |
| OS and software | Ubuntu 24.04.4 LTS and x86_64 reported; Conda 25.1.1 and Mamba 0.11.3 via modules. Compute-node environment requires confirmation. |
| Storage | Large shared home filesystem at `/dist_home`, per-user quota and scratch policy unknown. |

The master-node access policy is restricted. Student-relevant compute nodes should be used through authorized Slurm allocations. The active v1.2 homogenization workload uses independent CPU cell workers, with one MPI rank and one numerical thread per worker. GPU and CUDA availability become relevant for future model training and GPU inference. The hardware advertised in aggregate is not an allocation guarantee. A safe worker count will be measured under actual memory and CPU allocations, particularly because finer-mesh refinement can require much more memory than a 64³ case.

### 16.2 Information that still needs confirmation

1. The permitted per-user CPU and RAM request, node-sharing rules and actual job limits under `normal` QoS.
2. Maximum concurrent/submitted jobs, any mandatory Slurm directives and whether a specific node can be requested.
3. Personal/project storage quota, approved persistent output path, official scratch path and cleanup policy.
4. User-installed Conda/Python policy, whether package metadata can be downloaded on an appropriate permitted node, and the procedure for making the environment available to compute jobs.
5. Actual compute-node architecture and usable memory. Later model work also needs a confirmed GPU allocation, VRAM, drivers and CUDA compatibility.

With these resolved, the server-specific configuration and batch/resume scripts can be finalized. The current generic [server qualification runbook](SERVER_QUALIFICATION.md) is the source for the scientific execution sequence. HPC memory figures and Slurm requests must be confirmed before choosing final worker numbers or scheduling long jobs.

### 16.3 Source transfer and reproducibility on the server

The verified local state includes modified tracked files and numerous untracked v1.2 modules, configs, tests and documentation. The earlier audit did not create a commit or push because those were outside its authorization. An HPC checkout of an older committed revision could therefore omit the very qualification code just validated. Synchronize the exact audited source and required fixture files, then verify its implementation fingerprint on the server. Retain the code-revision identifier and source-bound report hashes alongside the new campaign. This is particularly important for Phase 0, because the corrected geometry-stream implementation has a different fingerprint from the completed historical diagnostic.

For the active environment, create a new supported server environment from `environment.yml`, record the actual resolved package versions, and run the focused tests and numerical preflight from the synchronized root. The local dependency dry run established that the manifest resolved in its tested software repository state. The real server install, package access, GPU stack for future model work and reproducible execution environment need verification through the actual server policy. The production campaign should preserve run-specific reports and journals in the approved persistent/scratch arrangement, and validate after any job interruption.

### 16.4 Execution order from here

| Stage | Action | Required output before proceeding |
|---|---|---|
| Server preparation | Sync current source, create and validate the environment, profile a bounded allocation and choose safe CPU worker/thread settings. | Actual environment lock, source fingerprint, resource policy and submission scripts. |
| Phase 0 | Run corrected-stream capacity schedule at 64³ with the full opening and separation audits. Screen conditional random field only on the specified converged shortfall. | Reviewed converged capacity, selected production `eps_open`, geometry shortlist and supported supply. |
| Phase 1/2 numerical qualification | Run the full source-bound homogeneous cube, laminate, affine symmetry and mandatory scaling disclosure; complete independent representative comparisons. | Exact numerical fixtures pass, all mandatory reference/contrast evidence is complete. |
| Phase 2 characterization | Generate and classify 100 recipes per bin and family, solve the stratified selection of 30, refine 20 cells, report ν span and L4/L7. | Qualified family/bin inclusion, conditioning decision, calibrated slack and solver records. |
| Phase 2 integrated test | Run the 200-attempt real dry run, resume, verify uninterrupted replay and compute 10,000-replicate projection. | Feasible target in 2,000–10,000, successful full readback and replay. |
| Phase 2 exit | Freeze evidence-bound `config_frozen.yaml` and `pilot_evidence.json`. | `qualification_status: frozen`, verified current source and qualification reports. |
| Phase 3 | Separately authorize production, finish outstanding production-scale and audit items, execute and resume as necessary. | Accepted dataset staging, G1–G12, licenses, independent review, checksums, backups and a read-only release. |
| Model study | Adapt the feature order and 64³ training interface, train fresh matched controls and evaluate all methods against sealed targets. | New numerical baseline and appropriate research evidence. |

Slurm's 72-hour maximum job duration and the contract's 120-wall-hour production budget are different constraints. The former is a maximum individual allocation length, and the latter is the projected total production campaign duration for the frozen target. Checkpoint and resume mechanisms allow long workloads to be continued on later authorized allocations with fixed scientific configuration and source identity. Actual server throughput, memory behavior, and the queuing/resource policy will determine the scheduling strategy. The qualified Phase 2 exit is the immediate milestone.

## 17. The downstream study and research opportunities

### 17.1 Adaptation of the model to the new dataset

The existing working model is trained for 32³ arrays and three normalized features ordered `[E,relative_density,nu]`. The active 64³ dataset introduces a new feature order, logarithmic E and Zener ratio and the pilot ν decision. Once the release is qualified, the loader, model conditioning interface, training configuration, rotation handling, target input process, generated-cell evaluator and tests must be adapted to the final schema. The old checkpoints and historical training labels serve only as controls. Training on the new dataset begins with fresh weights and the new train-only statistics.

The eightfold increase in voxel count means the memory/throughput operating point of the 32³ model cannot simply be assumed at 64³. The U-Net architecture and downsampling/attention placement, batch size, mixed precision, inference steps and training budget need evidence-based profiling for the actual GPU allocation. The required DDPM schedule and proper-rotation convention remain project constraints. A learning-curve experiment at 25%, 50% and 100% of training geometries informs whether the released dataset provides enough effective coverage. The final dataset count and measured ν span should determine the conditioning space before this adaptation.

### 17.2 The selected recipe-constrained study

The approved study charter frames the central question as whether conditional generation returns a geometrically valid, FEA-verified candidate meeting a feasible target within adopted tolerances, and whether it offers an advantage over retrieval and direct recipe search using matched evaluation budgets. The primary endpoint is a paired target-level success comparison on the pre-declared hard subset. Proposed superiority margin and target-set size need to be frozen by a power analysis before sealing the target set. The tolerance requirements already approved for the study are

| Property or criterion | Per-candidate success requirement |
|---|---|
| E_Hill | ≤ 5% relative error |
| ρ | ≤ 0.02 absolute error |
| ν | ≤ 0.05 absolute error under the approved study tolerance, with its use in the final target-success protocol to be resolved if the pilot demotes ν from conditioning |
| A | ≤ 10% relative error |
| Geometry and labels | Required V1–V6 and L1–L6/L8 pass; L7 warning reported |

Targets are held-out labels with reference cells and measured coverage after the pilot. Proposals for secondary interpolated targets require actual FEA-verified witness cells within the tolerance band. Infeasible or unsupported requests are disclosed separately. Hard targets are derived from train-only standardized property distance, not selected after model outcomes are observed.

At the 2,000-cell release floor, a 10% test split would contain about 200 cells and its top quartile only about 50. The charter's proposed useful improvement of at least ten percentage points with a 95% CI excluding zero may be underpowered at that size. A predeclared power analysis and achievable target count determine the appropriate inferential or descriptive study framing. The hard-target comparison, equal candidates and new-FEA-label evaluation budgets, and sealed protocol protect against tuning the method on final results.

The comparison will include global and family-constrained nearest-cell retrieval, direct recipe search over the same allowed construction parameters, and conditional model sampling. Retrieval uses stored training labels and its family-constrained setting should be evaluated with explicitly available family knowledge. Candidate search and diffusion use equal declared candidate or new-label budgets. Report property errors, validity, target-level success, diversity, minimum train similarity and compute cost, with confidence intervals. Under the selected research boundary a separated returned cell represents variation within the tested recipe-constrained domain. See §17.2 above.

### 17.3 Planned tolerance-robust research direction

The historical `RESEARCH.md` proposes a follow-on study of tolerance-robust, feasibility-aware inverse design. It envisions candidate generation followed by independent geometric screening, nominal FEA, declared periodic geometric perturbations (such as erosion, dilation or correlated surface offsets), perturbed response assessment, and diverse multi-objective selection. The core comparison is whether robustness-aware selection improves target success under the same computational budget versus ordinary nominal and feasibility-only best-of-N selection.

That is a proposed research direction. A physical process, tolerance magnitude convention, perturbation policy and verification budget would have to be defined. Until calibrated against a physical manufacturing process, the result would characterize tolerance robustness under the stated perturbation model. The active v1.2 scope overrides earlier proposed conditioning orders, alternative resolutions and family sets in the research note. The new recipe-constrained benchmark and clean baseline come first. Any learned physical critic or further topology expansion requires a separate reviewed study. See [historical research proposal](../RESEARCH.md).

## 18. Repository guide and glossary

### 18.1 Where the code lives

| Location | Function |
|---|---|
| `configs/` | Source of run hyperparameters and frozen scientific settings. Legacy model/dataset configs are separate from v1.2 Phase 1 draft and local diagnostic profiles. |
| `src/geometry/lattice_families.py`, `mesh_utils.py`, `voxelize.py` | Maintained historical geometry and tetrahedral meshing path. |
| `src/geometry/golden_families.py`, `golden_random_field.py`, `golden_similarity.py` | Active deterministic recipes, optional gated field candidate and exact/similarity geometry identity. |
| `src/fea/homogenization.py`, `property_extraction.py`, `benchmarks.py` | Legacy numerical implementation and fixture checks. |
| `src/fea/golden_hex8.py`, `golden_reference_hex8.py`, `golden_fft.py`, `golden_properties.py`, `golden_benchmarks.py`, `qualify_golden.py` | Active numerical assembly, independent checks, tensor properties and scientific qualification CLI. |
| `src/data/probe_golden_capacity.py`, `golden_capacity_replay.py` | Phase 0 geometry-only candidate stream, threshold calibration, indexed separation and resumable reporting. |
| `src/validation/golden_geometry.py`, `golden_acceptance.py`, `golden_labels.py`, `golden_independent.py` | V1–V6, L1–L8, deterministic blockers and independent geometry validation. |
| `src/data/prepare_golden_pilot.py`, `run_golden_pilot.py`, `golden_pilot.py`, `select_golden_benchmarks.py` | Pilot input binding, geometry/FEA sample, family inclusion, coverage, ν statistics, runtime projection and representative benchmark manifests. |
| `src/data/run_golden_dry_run.py`, `finalize_golden_pilot.py` | Integration, independent resume equivalence and qualified configuration freeze. |
| `src/data/generate_golden.py`, `golden_production.py`, `golden_release.py` | Evidence-gated production, durable attempt journal, quota and solver execution, dataset staging/export. |
| `src/data/qualify_golden_release.py`, `audit_golden_samples.py`, `package_golden_release.py` | Release auditing, independent sampled verification and publication machinery prepared for future qualified evidence. |
| `src/evaluation_golden.py`, `src/evaluate_golden.py` | Active evaluation geometry and property helpers. |
| `src/models/`, `src/losses/`, `src/train.py`, `src/sample.py`, `src/evaluate.py`, `src/export/` | Working historical conditional diffusion training, sample generation, evaluation and mesh export implementation. |
| `tests/` | Regression tests, numerical fixtures, CPU smoke and legacy tensor regression reference, including `tests/fixtures/homogenization_golden.npz`. |
| `data/`, `data/v1f/`, `runs/` | Historical experiment data and model checkpoints. |
| `outputs/`, `figures/` | Evidence, numerical reports, audits, charts, diagnostic exports and source-linked baseline figures. |

### 18.2 How to navigate documentation and evidence

The following source documents remain useful when more detail is required. This reference consolidates their purpose, reasoning and findings so the project can be understood without reading all of them sequentially.

| Source | What it establishes |
|---|---|
| [DATASET_SCOPE.md](../DATASET_SCOPE.md) | Active dataset specifications and scientific acceptance, including all approved deviations. |
| [PROJECT.md](../PROJECT.md) | Historical architecture, model and run measurements, with current status banner. |
| [outputs/README.md](../outputs/README.md) | Citation map for measured numerical, dataset and model results. |
| [legacy evidence appendix](PROJECT_REFERENCE.md#87-legacy-evidence-appendix) | Historical gradient, geometry, performance, pipeline audits and issues. |
| [PROGRESS.md](../PROGRESS.md) | Current implementation and experiment status, pending work and dated run register. |
| [Phase 0 diagnostics and exit criteria](PHASE0_2_DIAGNOSTICS.md#phase-0--geometry-diagnostic-similarity-and-capacity) | Local geometry diagnostic closure and full capacity exit requirements. |
| [Phase 1 code audit and local verification](PHASE0_2_DIAGNOSTICS.md#phase-1--solver-and-numerical-code-audit) | Scientific/code findings, corrections, repository cleanup, final local verification and residual qualification requirements. |
| [Phase 2 scientific review](PHASE0_2_DIAGNOSTICS.md#phase-2--pilot-independent-solver-and-scientific-readiness) | Detailed analytic/numerical derivations and evidence supporting DL-7, DL-8 and DL-9 independent verification. |
| [hand-off.md](../hand-off.md) and [SERVER_QUALIFICATION.md](SERVER_QUALIFICATION.md) | Execution sequence, report provenance, and qualified capacity through production commands. |
| [HPC_CONF.md](HPC_CONF.md) | Available server information and remaining operational unknowns. |
| [selected study charter](PROJECT_REFERENCE.md#172-the-selected-recipe-constrained-study) | Selected study, tolerances, matched baselines, claim boundary and proposed statistical endpoint. |
| [RESEARCH.md](../RESEARCH.md) | Historical tolerance-robust study proposal and hypotheses. |
| [Documentation map](README.md) | Current versus archived source authority and repository organization. |

Read numeric results from their run-specific reports and check the configuration/source identity before comparing them. Dataset contracts and historic ROADMAP/BASELINE text contain different phase names and some superseded values. The active `DATASET_SCOPE.md` determines the golden dataset requirements. The configurations lock implemented hyperparameters, with unresolved pilot fields explicitly marked. The historical `DATASET_SPEC.md` and legacy zero-padded proxy reports preserve the evolution of decisions rather than setting the current qualification. `outputs/evaluate/` is a stale result directory and should never supply headline metrics.

### 18.3 Glossary

| Term | Explanation |
|---|---|
| Unit cell | The cube that repeats periodically to create the cellular material. |
| Voxel | One small cubic element of a sampled solid/void geometry. |
| TPMS | Triply periodic minimal-surface-inspired geometry, here represented through trigonometric nodal fields. |
| BCC/FCC | Body-centered and face-centered cubic arrangements of lattice nodes. |
| Homogenization | Numerical estimation of the effective constitutive response of a representative unit cell. |
| FEA | Finite-element analysis, solving discretized mechanics on the geometry. |
| FEniCSx | Finite-element software used by the project through DOLFINx, UFL and Basix. |
| Hex8 | A linear hexahedral element with eight corner nodes. |
| PBC | Periodic boundary conditions, identifying corresponding repeated-cell behavior at opposing faces. |
| Voigt/Kelvin | Matrix representations of stress, strain and stiffness with explicit shear scaling conventions. |
| Hill average | Arithmetic mean of Voigt and Reuss estimates used to form effective scalar elastic summaries. |
| Zener ratio | Cubic anisotropy ratio `2 c44/(c11−c12)`. |
| HS bound | Hashin–Shtrikman theoretical effective-modulus bound. The project's L7 uses a calibrated warning slack. |
| Cycle lattice | Integer span of winding cycles in the periodic voxel graph. |
| Pinch | A point- or edge-only contact pattern screened to avoid artificial welded load paths. |
| Canonical hash | Stable symmetry-invariant identifier calculated over the transformed grid identities. |
| `delta_nd` | Minimum normalized voxel Hamming distance under all 48 cube orientations and translations. |
| Capacity | Converged number of separated geometry-passing cells under the prescribed sampling and separation protocol. |
| V1–V6 / L1–L8 / G1–G12 | Geometry, label and full dataset release acceptance checks respectively. |
| DDPM | Training diffusion process that learns to reverse successive noise addition. |
| DDIM | Faster conditional denoising inference method with a configurable stochasticity parameter. |
| U-Net / FiLM | Multiscale denoising neural network and feature-wise conditional modulation. |
| EMA | Exponential moving average of model weights, selected per run using validation evidence. |
| R² | Coefficient of determination for property reconstruction across a target set. |
| 1-NN | Nearest-neighbor retrieval constrained to training-set cells. |
| Bootstrap CI | Empirical uncertainty interval from reproducible resampling of observations. |
| SQLite journal | Durable per-attempt record used to preserve identity, order, geometry and labels across interruptions. |
| HDF5 / Parquet | Structured multidimensional array format and columnar metadata table format respectively. |
| DL | Approved deviation-log decision in the binding dataset scope. |
| Frozen config | Final source-bound, evidence-verified production configuration emitted after Phase 2 qualification. |
| Slurm | HPC workload scheduler that allocates resources and runs submitted jobs. |

The project has progressed from a working simulation-to-model baseline through a technically reviewed redesign and a verified local data pipeline. The decisive next experiment is the qualified server capacity and pilot campaign. Its measurements determine the actual range, size and configuration of the dataset that will support a fair recipe-constrained inverse-design study. A clean, independently reviewed release and new matched model experiments then supply the evidence needed for the final scientific conclusions.
