# Baseline figure set

Publication-style, source-linked figures generated from the corrected baseline artifacts.

## Fig01 Pipeline

![End-to-end dataset generation, model training, sampling, verification, and export.](fig01_pipeline.png)

End-to-end dataset generation, model training, sampling, verification, and export.

## Fig02 Matched Results

![Corrected V1/V1f physics-on versus physics-off results; Wilson intervals for validity; property errors and R² are computed on valid candidates.](fig02_matched_results.png)

Corrected V1/V1f physics-on versus physics-off results; Wilson intervals for validity; property errors and R² are computed on valid candidates.

## Fig03 V1F Parity

![Target versus FEA-achieved properties for both arms; crosses denote filter-invalid samples.](fig03_v1f_parity.png)

Target versus FEA-achieved properties for both arms; crosses denote filter-invalid samples.

## Fig04 Validity By Density

![V1f validity by target density; points show proportions and bars show 95% Wilson intervals.](fig04_validity_by_density.png)

V1f validity by target density; points show proportions and bars show 95% Wilson intervals.

## Fig05 Dataset Coverage

![V1f training split property coverage after counting each grid hash once; companion panel compares rows and unique geometries.](fig05_dataset_coverage.png)

V1f training split property coverage after counting each grid hash once; companion panel compares rows and unique geometries.

## Fig06 Training Diagnostics

![V1f seed-0 TensorBoard traces; faint lines are logged values and strong lines are rolling medians.](fig06_training_diagnostics.png)

V1f seed-0 TensorBoard traces; faint lines are logged values and strong lines are rolling medians.

## Fig07 Generated Structures V1F

![Representative valid corrected V1f candidates at low, medium, and high target density; surfaces show a 2×2×2 periodic tiling.](fig07_generated_structures_v1f.png)

Representative valid corrected V1f candidates at low, medium, and high target density; surfaces show a 2×2×2 periodic tiling.

## Fig08 Exported Stl Montage V1F

![The five corrected V1f physics-off STL exports; each is checked for watertightness.](fig08_exported_stl_montage_v1f.png)

The five corrected V1f physics-off STL exports; each is checked for watertightness.

## Fig09 Same Target Diversity V1F

![Five fixed-seed draws for the median-density synthetic target; candidate properties are FEA measurements.](fig09_same_target_diversity_v1f.png)

Five fixed-seed draws for the median-density synthetic target; candidate properties are FEA measurements.

## Fig10 Family Density Validity

![Generated validity stratified by target-family metadata and target-density bin. Family is diagnostic metadata, not a model conditioning input; Wilson intervals and valid/total counts are shown.](fig10_family_density_validity.png)

Generated validity stratified by target-family metadata and target-density bin. Family is diagnostic metadata, not a model conditioning input; Wilson intervals and valid/total counts are shown.

## Fig11 Satisfiable Targets

![Full-set and physically satisfiable-subset validity across corrected evaluations; the full-set result remains primary and unsatisfiable-target counts are disclosed.](fig11_satisfiable_targets.png)

Full-set and physically satisfiable-subset validity across corrected evaluations; the full-set result remains primary and unsatisfiable-target counts are disclosed.

## Fig12 Fea Benchmarks

![Maximum relative error against analytical homogenization benchmarks; dashed line marks the 5% acceptance tolerance.](fig12_fea_benchmarks.png)

Maximum relative error against analytical homogenization benchmarks; dashed line marks the 5% acceptance tolerance.

## Figure conventions and literature basis

There is no single mandatory figure checklist for metamaterials papers. This set follows common research-paper evidence: a workflow schematic; data/property coverage; training diagnostics; target-versus-FEA parity; matched quantitative comparisons; validity and uncertainty; representative 3D designs; and a multi-draw diversity panel. Recent diffusion metamaterials work similarly separates workflow, response matching, unseen-target tests, diverse generation, and physical validation ([DiffuMeta, Nature Machine Intelligence, 2026](https://www.nature.com/articles/s42256-026-01218-8); [conditional anisotropic diffusion, 2026](https://www.techscience.com/cmc/v89n2/68836)).

For reproducible figure reporting, captions should state the exact n, whether observations are targets or repeated draws, the uncertainty interval, and how invalid samples are handled. These choices follow Nature's statistical reporting guidance ([initial submission guidance](https://www.nature.com/nature/for-authors/initial-submission); [reporting summary](https://www.nature.com/articles/s41594-023-00932-w.pdf)). The validity charts use Wilson intervals; they do not treat five draws of one target as five independent targets.

## Scope and caveats

All plots use corrected V1/V1f outputs and local TensorBoard events; no training or FEA was run to produce them. V1f is the corrected dataset with 935 unique grids among 2,400 rows. The corrected experiments are seed-0 comparisons; the V1f five-draw panel shows draw variation for one target and one trained model, not training-seed uncertainty. The family-density plot reports generated validity only; family is diagnostic metadata rather than a model input, and small stratum counts limit precision. Benchmark errors are from the recorded analytical validation table. No external method baseline or multi-seed training comparison is present. The generated gallery is illustrative, not a pass-rate estimate. The STL montage is specifically the V1f physics-off export. The old `outputs/acceptance_30k/evidence/` images are legacy and are not mixed into these figures.

## Rebuild

```bash
.mamba/envs/metamaterials/bin/python -m src.project_figures
```

Each quantitative figure is saved as 300-dpi PNG and vector PDF; the workflow is also saved as SVG. Minimal plotted source tables are in `source_data/`.
