# Python API

ProgramFinder follows scanpy conventions with five top-level namespaces on
`AnnData`: preprocessing (`pp`), tools (`tl`), plotting (`pl`), DataFrame
accessors (`get`), and streaming HDF5 input (`io`).

```{toctree}
:hidden:
:maxdepth: 2

pp
tl
pl
get
io
```

::::{grid} 1 1 2 3
:gutter: 2

:::{grid-item-card} {fas}`sliders` Preprocessing — `pf.pp`
:link: pp
:link-type: doc
:shadow: none

Fit matrix-free NB / Bernoulli residual nulls, rebuild operators, and parse
genomic feature coordinates.
:::

:::{grid-item-card} {fas}`gears` Tools — `pf.tl`
:link: tl
:link-type: doc
:shadow: none

Centred randomized PCA, leak-free rank scanning and screening, feature-space gICA,
stability, subspaces, and genomic dosage read-outs.
:::

:::{grid-item-card} {fas}`chart-line` Plotting — `pf.pl`
:link: pl
:link-type: doc
:shadow: none

GLM-hit plateau rank-screening plots and chromosome-scale dosage figures.
:::

:::{grid-item-card} {fas}`table` Accessors — `pf.get`
:link: get
:link-type: doc
:shadow: none

Labelled pandas DataFrames of activities, loadings, PCA scores, rank screens,
stability, and copy-number calls.
:::

:::{grid-item-card} {fas}`file-import` Streaming I/O — `pf.io`
:link: io
:link-type: doc
:shadow: none

Stream row and column subsets straight out of large `.h5ad` files without
loading them into memory.
:::

::::
