# Residual nulls & Block Krylov PCA

ProgramFinder operates directly on raw sparse count matrices without ever
materializing a dense `cells × features` residual matrix. This page covers the
matrix-free residual null models ({func}`~programfinder.pp.residual_null`) and
explicitly centred Randomized Block Krylov PCA ({func}`~programfinder.tl.pca`).

## Matrix-free residual null models

{func}`~programfinder.pp.residual_null` fits a feature-wise null model once and
records its parameters on the `AnnData` so
{func}`~programfinder.pp.residual_operator` can rebuild the operator
deterministically on CPU or GPU without a second fit.

In the default depth-binned mode (`depth_bins=256` equal-count depth bins), the
residual matrix decomposes into a sparse observed matrix minus a compact
`depth_bins × features` null table:

$$Z = S_{\text{sparse}} - N_{\text{binned}}$$

As a result, `matmat`, `rmatmat`, and `column_sumsq` execute via sparse
products plus low-rank bin contractions, keeping memory in hundreds of MB even
for 40k × 220k ATAC matrices.

- **UMI counts (`model="nb"`):** Expected count $\mu_{ij} = s_i r_j$ with
  per-cell size factor $s_i = d_i / \bar{d}$ (from total UMI counts or
  `depth_key`) and log-rate baseline $\log r_j$.
  - **Pearson residuals (`residual="pearson"`, default):**

    $$Z_{ij} = \frac{X_{ij} - \mu_{ij}}{\sqrt{\mu_{ij} + \phi_j \mu_{ij}^2}}$$

    using per-feature method-of-moments overdispersion $\phi_j$
    (`dispersion="mom"`, clipped to $[10^{-4}, 10^3]$).
  - **Deviance residuals (`residual="deviance"`):** Signed Negative Binomial
    deviance residuals, smoothly reducing to exact Poisson deviance at
    $\phi = 0$, which compress rare-gene single-cell bursts as
    $O(\sqrt{x \log(x / \mu)})$ without needing a hard clip. By default,
    deviance residuals use fixed `dispersion=0.01` ($\theta = 100$) rather than
    per-feature MoM so biological program variance is not absorbed into
    $\phi$; pass `dispersion=0.0` for exact Poisson deviance, any positive
    scalar, or `"mom"`.
- **Chromatin accessibility (`model="bernoulli"`):** Binarizes counts to
  detections $x_{ij} \in \{0, 1\}$ and fits a per-feature detection rate $q_j$
  by geometric bisection so $\sum_i p_{ij} = \sum_i x_{ij}$ under
  $p_{ij} = 1 - (1 - q_j)^{d_i}$. Requires the genome-wide per-cell fragment
  depth $d_i$ via `depth_key` (row sums of a filtered peak submatrix are not
  the modality depth).
  - **Pearson residuals (`residual="pearson"`, default):**
    $Z_{ij} = (x_{ij} - p_{ij}) / \sqrt{p_{ij}(1 - p_{ij})}$.
  - **Deviance residuals (`residual="deviance"`):** $+\sqrt{-2 \log p_{ij}}$ on
    detections ($x_{ij} = 1$) and $-\sqrt{-2 \log(1 - p_{ij})}$ on zeros
    ($x_{ij} = 0$).

### Residual clipping (`clip="auto"`)

In unclipped Pearson residuals, a single cell expressing a rare gene can reach
$z \approx \sqrt{N}$ and hijack an entire principal component. Passing
`clip="auto"` bounds each entry at

$$c = \operatorname{clip}\!\left(\sqrt{N / 12},\; 10,\; 50\right)$$

damping rare-gene single-cell bursts while preserving genuine subpopulations of
$\ge 12$ cells. On PBMC3k ($N = 2{,}700$), `clip="auto"` resolves to `15.0` and
clips only ~0.07% of non-zero entries.

Clipping modifies the residual operator without changing the fitted null
parameters (which are always estimated on raw counts). In depth-binned mode, as
long as every zero-observation residual stays below $c$ across populated bins,
the clip is folded once into the cached sparse nonzeros (`n_clipped` is
recorded in `adata.uns[key]`) with zero per-iteration overhead; if a
near-ubiquitous feature's zero-observation residual exceeds $c$, operator
construction fails fast.

## Explicitly centred Randomized Block Krylov PCA

An uncentred randomized range finder spends its first direction on the residual
column-mean vector. {func}`~programfinder.tl.pca` wraps the residual operator
in `CentredOperator`:

$$Z_c R = Z R - \mathbf{1}(\mu^\top R), \qquad Z_c^\top B = Z^\top B - \mu(\mathbf{1}^\top B)$$

Column means $\mu$ are accumulated through `rmatmat` over 64 row blocks in
`float64` to preserve precision during cancellation, and verified against
`centring_tol` (default `1e-3`) via $\|Z_c^\top \mathbf{1}\| / \|Z^\top \mathbf{1}\|$.

### Block Krylov vs. subspace power iteration

{func}`~programfinder.tl.pca` and {func}`~programfinder.tl.joint_pca` default
to **Randomized Block Krylov** (`method="krylov"`, `oversample=20`,
`n_power=10`, Musco & Musco 2015) with double classical Gram–Schmidt (CGS2)
block re-orthogonalization instead of subspace power iteration
(`method="power"`, retained for comparison and automatic GPU memory fallback).
The same default propagates to {func}`~programfinder.tl.rank_scan`,
{func}`~programfinder.tl.joint_rank_scan`,
{func}`~programfinder.tl.mcv_weight_sweep`,
{func}`~programfinder.tl.rank_screen`, and
{func}`~programfinder.tl.feature_split_glm` CV refits (replaying stored
`pca_method` on refits, defaulting legacy fits without `pca_method` to
`"power"`):

- Rather than discarding intermediate iterates, Block Krylov accumulates up to
  $q + 1$ orthonormalized blocks
  $[Z_c \Omega,\; (Z_c Z_c^\top) Z_c \Omega,\; \dots,\; (Z_c Z_c^\top)^q Z_c \Omega]$
  with CGS2 re-orthogonalization and rank-revealing thin-QR + small-SVD
  filtering (early stopping on exact range exhaustion, returning up to
  `n_comps` PCs), converging much faster on large flat-bulk spectra.
- On GPU, if the estimated Krylov basis and projected-SVD buffers exceed 60% of
  available VRAM (including CuPy memory-pool free blocks, respecting pool
  limits), `randomized_pca` falls back automatically to `method="power"` with a
  `UserWarning`. CPU runs have no automatic byte cap.

### Per-PC Ritz residuals & provenance diagnostics

Because $Z_c^\top u_j = s_j v_j$ holds identically for any Rayleigh–Ritz SVD of
$Q^\top Z_c$, the per-component Ritz residual

$$r_j = \frac{\|Z_c v_j - s_j u_j\|_2}{\|Z_c v_j\|_2}$$

measures exact out-of-sketch leakage for every PC in a single `matmat` pass.
Both {func}`~programfinder.tl.pca` and {func}`~programfinder.tl.joint_pca`
record `score_invariant_frobenius_relative_error`, `ritz_residual_per_pc`,
`ritz_residual_max`, and `ritz_residual_tail_median` (median over the trailing
quarter of returned PCs) under `uns[key]["provenance"]` and emit a
`UserWarning` if `ritz_residual_max > ritz_warn_tol` (default `0.05`; pass
`ritz_warn_tol=None` to disable).

Two additional provenance checks are available:

- **Feature-block probes (`probe_blocks=4`):** Materializes a few small feature
  blocks in {func}`~programfinder.tl.pca` to verify `matmat` matches the exact
  binned residual definition.
- **Independent sketch check (`check_seed`):** Runs a second Gaussian sketch
  with another seed and records `independent_sketch_agreement` (mean squared
  cosine and smallest canonical correlation between the two spans).
