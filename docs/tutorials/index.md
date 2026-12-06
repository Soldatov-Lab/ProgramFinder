# Tutorials

Worked examples running ProgramFinder end-to-end on real single-cell count data.

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item-card} {fas}`flask` Gene programs in PBMC 10k RNA
:link: pbmc10k_rna
:link-type: doc
:shadow: none

Unimodal RNA workflow on 11,306 PBMC nuclei: matrix-free NB residuals with
`clip="auto"`, held-out feature-half prefix-CCA PCA rank scan (`tl.rank_scan`),
JADE gICA, and leak-free `cv_folds=2` feature-split GLM validation.
:::

:::{grid-item-card} {fas}`layer-group` Joint RNA + ATAC programs in PBMC 10k Multiome
:link: pbmc10k_multiome
:link-type: doc
:shadow: none

Paired multiome workflow on the same 11,306 PBMC nuclei: zero-prior MCV
modality weighting, prefix-CCA joint rank selection, modality-balanced JADE
gICA, and cross-modal `cv_folds=2` feature-split GLM validation.
:::

::::

```{toctree}
:hidden:
:maxdepth: 1

pbmc10k_rna
pbmc10k_multiome
```
