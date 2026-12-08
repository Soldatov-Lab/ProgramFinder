# ProgramFinder: Residual PCA & feature-space ICA cell-program discovery

ProgramFinder discovers interpretable gene and chromatin programs from raw
single-cell count matrices by **matrix-free residuals → centred randomized PCA
→ feature-space ICA (gICA)**, with a scanpy-style API on AnnData, leak-free
rank selection (held-out prefix-CCA PCA rank scans, feature-split CV GLM
screening via `cuglm`, and modality-agnostic cell-split cross-projection ICA), stability and subspace analysis, and
chromosome-scale read-outs for copy-number-like components.

```python
import programfinder as pf

pf.pp.residual_null(adata, model="nb", clip="auto")
scan = pf.tl.rank_scan(adata, candidates=[10, 15, 20, 25, 30, 35, 40, 50])
pf.pl.rank_scan(adata)

r = scan["selected_rank"]
pf.tl.pca(adata, n_comps=r, check_seed=1)
pf.tl.gica(adata, n_comps=r, contrast="jade")
pf.tl.feature_split_glm(adata, cv_folds=2, null=True)
```

The residual matrix is never materialized: both the Negative Binomial (UMI) and
depth-adjusted Bernoulli (ATAC) null models expose matrix-free `matmat` /
`rmatmat` products over depth bins, so a 40k × 220k ATAC matrix runs on one GPU
in hundreds of MB of device memory.

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item-card} {fas}`route` Pipeline overview
:link: overview
:link-type: doc
:shadow: none

End-to-end visual schematics for both the **unimodal (RNA / ATAC)** and
**multi-modal (RNA + ATAC)** workflows, core spine vs. optional stability and
genomic branches.
:::

:::{grid-item-card} {fas}`download` Installation
:link: install
:link-type: doc
:shadow: none

CPU and RAPIDS (`rapids-cu12` / `rapids-cu13`) GPU setup, optional extras
(`graph`, `glm`, `picard`, `io`, `plot`).
:::

:::{grid-item-card} {fas}`flask` Tutorials
:link: tutorials/index
:link-type: doc
:shadow: none

Worked examples on **PBMC 10k RNA** (unimodal `rank_scan`, gICA, `cv_folds=2`
feature-split GLM) and **PBMC 10k Multiome** (adding paired ATAC via MCV
weighting, `joint_rank_scan`, and modality-balanced JADE).
:::

:::{grid-item-card} {fas}`diagram-project` Methodology
:link: methods
:link-type: doc
:shadow: none

Matrix-free residual nulls, leak-free PCA & ICA rank selection, stability,
subspaces, and genomic copy-number read-outs.
:::

:::{grid-item-card} {fas}`code` Python API
:link: api/index
:link-type: doc
:shadow: none

Scanpy-style namespaces: `pp`, `tl`, `pl`, `get`, and streaming `io`.
:::

::::

```{toctree}
:hidden:
:caption: Guide

install
overview
methods
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/index
```

```{toctree}
:hidden:
:caption: Reference

api/index
development
```
