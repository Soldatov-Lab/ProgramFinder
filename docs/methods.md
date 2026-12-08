# Methodology

ProgramFinder discovers interpretable cellular programs directly from raw sparse
single-cell count matrices by combining **matrix-free residual null models**,
**leak-free rank estimation**, **explicitly centred Block Krylov PCA**,
**feature-space ICA (gICA)**, and **out-of-sample program validation**.
For visual schematics of both the unimodal and multi-modal tracks, see the
{doc}`Pipeline overview <overview>`.

```text
Unimodal workflow (RNA or ATAC)
  counts (AnnData)
    -> pp.residual_null      matrix-free NB (UMI) or Bernoulli (ATAC) residual null
    -> tl.rank_scan          cross-validated feature-half prefix-CCA PCA rank -> r*
    -> tl.rank_screen        (optional) IC-space CV GLM or cross-split screen -> plateau
    -> tl.pca                explicitly centred Block Krylov PCA + Ritz checks
    -> tl.gica               feature-whitened ICA (JADE or Picard)
       ├─ core: tl.feature_split_glm -> tl.classify_poles -> get.program_features / UMAP
       ├─ optional QA: tl.gica_stability (feature or cell bootstraps -> IC kNN / Leiden / FA2)
       └─ optional (ATAC): tl.genomic_* chromosome-scale dosage read-outs

Multi-modal workflow (paired RNA + ATAC)
  paired counts (rna, atac) + pp.feature_coordinates(atac)
    -> pp.residual_null      per-modality matrix-free residual nulls
    -> tl.mcv_weight_sweep   zero-prior MCV modality weight sweep -> Pareto knee w*
    -> tl.joint_rank_scan    cross-validated feature-half prefix-CCA joint rank -> r*
    -> tl.joint_rank_screen  (optional) balanced-JADE CV GLM screen -> plateau
    -> tl.joint_pca          bulk-noise-weighted stacked Block Krylov PCA
    -> tl.gica               modality-balanced JADE (modality_weights="balanced")
       ├─ core: tl.feature_split_glm (RNA + ATAC) -> tl.classify_poles -> get.program_features / UMAP
       ├─ optional QA: tl.gica_stability (stratified feature or cell bootstraps -> IC map)
       └─ optional (ATAC): tl.genomic_* chromosome-scale dosage read-outs
```

```{toctree}
:hidden:
:maxdepth: 1

methods/residuals_and_pca
methods/rank_selection
methods/multimodal
methods/gica_and_stability
methods/validation_and_genomics
methods/pole_classification
```

## Topic guides

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item-card} {fas}`wave-square` Residual nulls & Block Krylov PCA
:link: methods/residuals_and_pca
:link-type: doc
:shadow: none

Matrix-free NB / Bernoulli Pearson and deviance residuals, `clip="auto"`,
explicit `CentredOperator` mean-centring, Randomized Block Krylov PCA, and
per-PC Ritz residual diagnostics.
:::

:::{grid-item-card} {fas}`chart-line` Choosing the rank (PCA & ICA)
:link: methods/rank_selection
:link-type: doc
:shadow: none

Visual schematics and math for all three leak-free rank selectors:
prefix-CCA PCA rank estimation (`tl.rank_scan`, `tl.joint_rank_scan`),
feature-split CV GLM, and cell-split cross-projection ICA (`tl.rank_screen`).
:::

:::{grid-item-card} {fas}`layer-group` Multi-modal weighting & joint PCA
:link: methods/multimodal
:link-type: doc
:shadow: none

Bulk-noise standardization (`StackedOperator`), zero-prior Molecular
Cross-Validation weight sweeps (`tl.mcv_weight_sweep`) with Pareto Utopia
knees, and weighted joint PCA (`tl.joint_pca`).
:::

:::{grid-item-card} {fas}`shapes` Feature-space ICA & bootstrap IC stability map
:link: methods/gica_and_stability
:link-type: doc
:shadow: none

Shared feature whitening (`jade` and `picard`), modality-balanced JADE,
feature/cell bootstrap refits, and IC `|r|` kNN / Leiden / ForceAtlas2
connected-component stability maps (`tl.gica_stability`, `pl.stability_map`).
:::

:::{grid-item-card} {fas}`microscope` Program validation & genomic read-outs
:link: methods/validation_and_genomics
:link-type: doc
:shadow: none

Leak-free `cv_folds=2` feature-split joint GLM screening and target discovery
(`tl.feature_split_glm`), plus chromosome-scale dosage and TV segmentation
read-outs (`tl.genomic_*`).
:::

:::{grid-item-card} {fas}`arrows-left-right` Pole classification & orientation
:link: methods/pole_classification
:link-type: doc
:shadow: none

Visual schematics and math for MAD-`z` tail reach, bootstrap orientation,
FWL within-sample rescaling, and view-time architecture calls
(`tl.classify_poles`).
:::

::::

For end-to-end worked examples on real data, see the
{doc}`PBMC 10k RNA <tutorials/pbmc10k_rna>` and
{doc}`PBMC 10k Multiome <tutorials/pbmc10k_multiome>` tutorials.

## Where results land on `AnnData`

| Slot | Content | Accessor / Plot |
|---|---|---|
| `var["pf_residual_*"]`, `obs["pf_residual_depth"]`, `uns["pf_residual"]` | Null parameters, residual type, and clip settings so `pp.residual_operator` rebuilds without refitting | `pp.residual_operator` |
| `var["pf_chrom"]`, `var["pf_start"]`, `var["pf_end"]`, `var["pf_mid"]` | Parsed or copied genomic feature coordinates (bp) | `pp.feature_coordinates` |
| `uns["pf_rank_scan"]` | Unimodal prefix-CCA PCA rank scan (`selected_rank`, `scopes`, `counts`, `spectra`, `fold_singular_values`) | `get.rank_scan_table`, `pl.rank_scan` |
| `obsm["X_pf_pca"]`, `varm["pf_pca_components"]`, `var["pf_pca_mean"]`, `uns["pf_pca"]` | Centred residual PCA scores, loadings, residual column means, variance, and Block Krylov / Ritz provenance | `get.pcs` |
| `uns["pf_mcv_weight_sweep"]` *(optional `target` or returned dict)* | Zero-prior MCV weight sweep (`recommended_w`, `knees`, pooled & within-sample excess $\Delta R^2$) | `get.mcv_weight_table`, `pl.mcv_weight_sweep` |
| `uns["pf_joint_rank_scan"]` *(optional `target` or returned dict)* | Multi-modal prefix-CCA joint PCA rank scan (`selected_rank`, `scopes`, `counts`, `spectra`, `weights`) | `get.joint_rank_scan_table`, `get.joint_rank_spectra_table`, `pl.joint_rank_scan` |
| `joint.obsm["X_pf_joint_pca"]`, `joint.varm["pf_joint_pca_components"]`, `joint.var["modality"]`, `joint.uns["pf_joint_pca"]` | Lightweight joint `AnnData` returned by `tl.joint_pca` (scores, loadings, `feature_offsets`, `noise_energy`, `modality_variance_nu`, Ritz provenance) | `get.pcs(..., key="pf_joint_pca")` |
| `uns["pf_rank_screen"]` | Unimodal ICA rank-screen summary (`method`, `plateau_rank`, `n_plateau_programs`, `per_rank`) for GLM and/or cross-split | `get.rank_screen_table`, `get.screen_table`, `pl.rank_screen` |
| `obsm["X_pf_gica"]`, `varm["pf_gica_loadings"]`, `uns["pf_gica"]` | Unit-SD positive-skew activities, feature loadings, `W`, `K`, kurtosis, diagnostics, plus subkeys `feature_split_glm` (or `feature_split_glm_<modality>`), `poles`, `stability` (including `ic_map` & `groups`), `genomic_autocorr`, `chromosome_effects` / `arm_effects`, `copy_number`, `genome_profiles` | `get.activities`, `get.loadings`, `get.feature_split_glm_table`, `get.feature_split_glm_features`, `get.pole_table`, `get.program_features`, `pl.pole_summary`, `pl.pole_diagnostics`, `get.stability_table`, `get.stability_groups`, `pl.stability_map`, `get.copy_number_table` |
