# Methodology

ProgramFinder decomposes raw single-cell count matrices into interpretable
cellular programs through four stages:

```text
counts (AnnData)
  -> pp.residual_null      matrix-free NB (UMIs) or Bernoulli (ATAC) residual operator
  -> tl.rank_screen        count-split GLM-hit plateau and/or cell-split cross-projection ICA
  -> tl.mcv_weight_sweep   zero-prior Molecular Cross-Validation modality weight sweep (RNA + ATAC)
  -> tl.joint_rank_scan    held-out feature-half prefix CCA vs. permutation null for joint PCA rank
  -> tl.joint_pca          matrix-free weighted stacked multi-modal randomized PCA
  -> tl.pca                matrix-free, explicitly centred randomized PCA
  -> tl.gica               feature-whitened ICA (JADE or Picard)
  -> tl.feature_split_glm  held-out feature-split joint GLM screen via cuglm (RNA NB + ATAC binomial)
  -> tl.gica_stability     schedules / restarts, feature bootstraps, split halves, subspaces
  -> tl.genomic_*          chromosome-scale dosage read-outs of loadings (ATAC / multiome)
```

## Matrix-free residual null and `clip="auto"`

{func}`~programfinder.pp.residual_null` fits a feature-wise null model once and
records its parameters on the `AnnData` without ever materializing a dense
`cells × features` residual matrix:

- **UMI counts (`model="nb"`):** Method-of-moments Negative Binomial Pearson
  residuals over equal-count depth bins. (Matrix-free NB deviance residuals are
  also available via `residual="deviance"`.)
- **Chromatin accessibility (`model="bernoulli"`):** Depth-adjusted Bernoulli
  Pearson residuals; requires the genome-wide per-cell fragment depth via
  `depth_key`.

### Residual clipping (`clip="auto"`)

In unclipped Pearson residuals, a single cell expressing a rare gene can reach
$z \approx \sqrt{N}$ and hijack an entire principal component. Passing
`clip="auto"` bounds each entry at

$$c = \operatorname{clip}\!\left(\sqrt{N / 12},\; 10,\; 50\right)$$

damping rare-gene single-cell bursts while preserving genuine subpopulations of
$\ge 12$ cells. On PBMC3k ($N = 2{,}700$), `clip="auto"` resolves to `15.0` and
clips only ~0.07% of non-zero entries.

## Randomized Block Krylov PCA and Ritz residuals

{func}`~programfinder.tl.pca` and {func}`~programfinder.tl.joint_pca` default to
**Randomized Block Krylov** (`method="krylov"`, `oversample=20`, `n_power=10`,
Musco & Musco 2015) with CGS2 block re-orthogonalization instead of subspace
power iteration (`method="power"`, retained for comparison and automatic GPU
memory fallback). The same default propagates to {func}`~programfinder.tl.rank_scan`,
{func}`~programfinder.tl.joint_rank_scan`, {func}`~programfinder.tl.mcv_weight_sweep`,
{func}`~programfinder.tl.rank_screen`, and {func}`~programfinder.tl.feature_split_glm`
CV refits (replaying stored `pca_method` on refits, defaulting legacy objects
without `pca_method` to `"power"`):

- Rather than discarding intermediate iterates, Block Krylov accumulates up to
  $q + 1$ orthonormalized blocks
  $[Z_c \Omega,\; (Z_c Z_c^\top) Z_c \Omega,\; \dots,\; (Z_c Z_c^\top)^q Z_c \Omega]$
  with double classical Gram–Schmidt re-orthogonalization and rank-revealing
  thin-QR + small-SVD filtering (early stopping on exact range exhaustion,
  returning up to `n_comps` PCs), converging much faster on large flat-bulk
  spectra.
- On GPU, if the estimated Krylov basis and projected-SVD buffers exceed 60% of
  available VRAM (including CuPy memory-pool free blocks), `randomized_pca`
  falls back automatically to `method="power"` with a `UserWarning`. CPU runs
  have no automatic byte cap.
- Because $Z_c^\top u_j = s_j v_j$ is exact for any Rayleigh–Ritz SVD of
  $Q^\top Z_c$, the per-component Ritz residual

  $$r_j = \frac{\|Z_c v_j - s_j u_j\|_2}{\|Z_c v_j\|_2}$$

  measures exact out-of-sketch leakage for each PC in a single `matmat` pass.
  Both `tl.pca` and `tl.joint_pca` record `ritz_residual_per_pc`,
  `ritz_residual_max`, and `ritz_residual_tail_median` (median over the trailing
  quarter of returned PCs) under `uns[key]["provenance"]` and emit a
  `UserWarning` if `ritz_residual_max > ritz_warn_tol` (default `0.05`; pass
  `ritz_warn_tol=None` to disable).

## Rank selection: GLM plateau & cell-split cross-projection ICA

{func}`~programfinder.tl.rank_screen` offers two complementary, leak-free rank
screening criteria (`method="glm"`, `method="cross_split"`, or `method="both"`):

### 1. Binomial count-split GLM-hit plateau (`method="glm"`)

Testing component activities against the **same** counts used to fit PCA + gICA
suffers from severe post-selection double-dipping: even on pure 0-program
Poisson noise, in-sample Wald tests report hundreds of false-positive genes per
component.

With `method="glm"` (default), {func}`~programfinder.tl.rank_screen` eliminates
this circularity via **Binomial count thinning** (`count_split="auto"` → `0.5`
on integer count models):

$$X^{\text{fit}}_{ij} \sim \operatorname{Binomial}(X_{ij},\, 0.5), \qquad X^{\text{test}}_{ij} = X_{ij} - X^{\text{fit}}_{ij}$$

Under a Poisson count model, $X^{\text{fit}}$ and $X^{\text{test}}$ are
statistically independent:

1. Fit the residual null, centred randomized PCA, and gICA **only on
   $X^{\text{fit}}$** across the candidate ranks.
2. Estimate feature-wise MoM dispersion once **strictly on $X^{\text{test}}$**.
3. Run a joint Negative Binomial Wald GLM (`cuglm`) of every gene on the
   candidate IC activities **only on $X^{\text{test}}$**, counting genes with
   $\text{FDR} < 0.05$.
4. Count how many ICs pass the held-out gate (`>= min_hits`). Real programs
   generalize across the split; noise ICs drop to 0 hits, producing a flat
   plateau in `n_glm_pass`.

For Bernoulli ATAC data, `cuglm` supports `family="binomial"` with the
`cloglog` link (`count_split=False`), and for integer fragment counts it also
supports `family="poisson"` with count-splitting.

### 2. Cell-split cross-projection ICA (`method="cross_split"`)

As a **modality-agnostic** complement (working identically on NB RNA, Bernoulli
ATAC, and joint multimodal RNA+ATAC operators without requiring `cuglm`),
`method="cross_split"` tests whether each IC's **entire pipeline** (residual
null → PCA → gICA) reproduces across disjoint 50/50 cell partitions:

1. Partition cells into disjoint halves $A$ and $B$ (`n_splits` repeats).
2. Fit independent residual nulls, centred randomized PCA, and feature-space
   gICA on $A$ and $B$ separately.
3. Cross-project $B$'s residual operator through $A$'s exact matrix-free ICA
   readout filter $F_A = V_A M_A$ ($\hat{A}_{B \leftarrow A} = Z_{c,B} F_A$) and
   symmetrically $A$ through $F_B$.
4. Hungarian-match components on the symmetrized activity correlation

$$r_{\text{sym}}(i, j) = \tfrac{1}{2}\Big(\big|\operatorname{corr}(\hat{A}_{B \leftarrow A, i},\, A_{B, j})\big| + \big|\operatorname{corr}(A_{A, i},\, \hat{A}_{A \leftarrow B, j})\big|\Big)$$

True programs reproduce cleanly ($r_{\text{sym}} \ge \text{min\_r}$, default
`0.30`), while pure noise and few-cell outlier bursts collapse to the null floor
($\sim 0.1$), yielding a matching `n_cross_split_pass` plateau. Pass
`method="both"` to run both criteria side by side.

:::{tip} Fit full-data gICA at `plateau_rank`
`adata.uns["pf_rank_screen"]["plateau_rank"]` is the smallest rank at which the
passing count reaches its plateau. Refit full-data `tl.pca` + `tl.gica` at
`plateau_rank` (rather than truncating to `n_plateau_programs`): ICA needs
subspace slack to unmix all true factors cleanly, and held-out GLM hits or
marker loadings separate real programs from trailing noise ICs.
:::

See the {doc}`PBMC 10k RNA <tutorials/pbmc10k_rna>` and
{doc}`PBMC 10k Multiome <tutorials/pbmc10k_multiome>` tutorials for worked examples
comparing unimodal PCA prefix-CCA ({func}`~programfinder.tl.rank_scan`) and
joint multi-modal rank selection ({func}`~programfinder.tl.joint_rank_scan`).

### 3. Feature-split joint GLM screen ({func}`~programfinder.tl.feature_split_glm`)

Once an ICA basis is fitted (either unimodal `tl.pca` + `tl.gica` or joint
multi-modal `tl.joint_pca` + `tl.gica`), {func}`~programfinder.tl.feature_split_glm`
tests each IC's target genes or peaks by splitting the tested modality's
features into two disjoint 50/50 halves $A$ and $B$ (random 50/50 for RNA;
alternating genomic blocks via `alternating_blocks` or random 50/50 for ATAC):

1. Reconstruct each IC's exact linear feature readout weights $W$ over the
   residual (or stacked) operator and verify $|\operatorname{corr}(X W,\, A_{\text{stored}})| \approx 1$.
2. Zero out half $B$'s weights to project `activities_A` and half $A$'s weights
   to project `activities_B` (keeping the partner modality's weights intact in
   joint fits since they carry no sampling noise of the tested modality),
   recording both joint split reliability `r_ab` and pure within-modality split
   reliability `r_ab_modality` (computed with the partner modality zeroed).
3. Fit chunked joint within-sample GLMs via `cuglm` testing half-$B$ features
   against `activities_A` and half-$A$ features against `activities_B`:

$$\eta_{ij} = \log(\text{depth}_i) + b_{\text{sample}(i)} + \sum_{k=1}^{K} \beta_{jk}\,\operatorname{zscore}(\text{IC}_k^{(-h)})$$

using `family="nb", dispersion="glmgampoi"` for UMI counts and
`family="binomial", link="cloglog"` for binarized ATAC peaks.

- **`cv_folds=2` (default — held-out nuclei CV):**
  Refits residual nulls, PCA, and gICA strictly on each training fold
  (replaying the stored PCA, weighting, and gICA hyperparameters), projects
  unseen held-out nuclei through the frozen training $W$ (with alive-feature
  slicing for both NB and Bernoulli), and fits `cuglm` strictly on held-out
  nuclei. Per-fold two-sided tests are strictly out-of-sample (preventing
  in-sample SVD selection leakage on pure noise), while fold ICs are aligned
  to the stored full-cohort slots on training cells only (`cv_train_r`) for
  exploratory inverse-variance pooling across folds with BH scaled by the
  union of fold-eligible features.
- **`cv_folds=0` (same-cell locked-IC mode):** projects the full-cohort $W$ on
  the same cells used to fit PCA/gICA. Useful for fast full-genome feature
  membership (`scope="all"`) on components at a **pre-selected rank $r^*$**
  (e.g., chosen by {func}`~programfinder.tl.joint_rank_scan`), but **not**
  leak-free for rank selection or screening weak trailing ICs because in-sample
  SVD aligns both feature halves (and the partner modality) with the same noise
  cell vector $u$.
- **`scope="top_union"` (fast IC screen):** fits only the union of the top
  `m_union` positive/negative loaded testable features per IC, applies
  conservative genome-wide BH (scaled by `n_tested_genome`), and scores each
  tail's confirmation share `glm_frac` over the requested top `m_glm` features
  (with matching sign at $q < 0.05$).
- **`scope="all"` (full-genome membership):** fits every feature with
  $\ge \text{min\_feature\_nuclei}$ detections in host-sliced chunks
  (`chunk_features=10_000`) with pooled genome-wide BH.
- **Sample-level & null controls:** {func}`~programfinder.get.feature_split_glm_table`
  flags pure sample-offset ICs via `between_sample_share >= sample_level_share`
  (since $b_{\text{sample}}$ absorbs them) and `null=True` runs a matched
  row-wise within-sample shuffled-IC GLM calibration check (preserving
  within-sample IC covariance). For default RNA depth (total UMI count across
  all genes), a tested gene still contributes slightly to cell depth scaling of
  opposite-half residuals.

**How Feature-Split GLM complements Binomial Count-Thinning (`tl.rank_screen`):**
- Works **natively on binarized 0/1 ATAC peaks** (where Binomial count thinning
  cannot split binary observations into two independent copies).
- **Eliminates 1-gene Negative Binomial overdispersion spikes**, where Binomial
  thinning of a heavily overdispersed burst still leaks correlated counts into
  both halves, whereas feature splitting puts the spike gene strictly in one
  half so it vanishes from the opposite-half activity (`r_ab_modality ≈ 0`).
- **Preserves 100% UMI / fragment depth** in the GLM response matrix.
- With `cv_folds=2` (default), provides **out-of-sample held-out validation**
  aligned to the full-cohort IC numbering (`cv_train_r`).

## Multi-modal joint PCA, weight selection, and rank scan

For paired multi-modal cohorts (e.g. RNA UMI + ATAC peaks over aligned cells),
ProgramFinder extends the matrix-free workflow across modalities:

1. **Weighted concatenated joint PCA ({func}`~programfinder.tl.joint_pca`):**
   Stacks centred per-modality residual operators via
   {class}`~programfinder.StackedOperator`. Bulk noise energy $\text{noise}_m$
   is estimated per modality over random unit cell directions orthogonal to
   leading unimodal PC spans and sample indicators. Each block is normalized
   to unit bulk noise energy $\tilde{X}_m = X_m / \sqrt{\text{noise}_m}$ and
   stacked as $[\sqrt{1 - w}\,\tilde{X}_{\text{RNA}},\, \sqrt{w}\,\tilde{X}_{\text{ATAC}}]$
   (equivalently power-law scaling $\text{noise}_m^{-\alpha / 2}$ with
   $w / (1 - w) = (\text{noise}_{\text{ATAC}} / \text{noise}_{\text{RNA}})^{1 - \alpha}$).
   Returns a joint `AnnData` whose `obsm["X_pf_joint_pca"]`,
   `varm["pf_joint_pca_components"]`, and `uns["pf_joint_pca"]["feature_offsets"]`
   plug directly into {func}`~programfinder.tl.gica`.
2. **Zero-prior MCV weight sweep ({func}`~programfinder.tl.mcv_weight_sweep`):**
   Creates disjoint train/test splits (`mode="hybrid"`: 50/50 Binomial UMI
   thinning for RNA + 1 Mb alternating genomic blocks for ATAC when coordinates
   exist, else random 50/50 split; `mode="feature_split"`: 50/50 random gene +
   ATAC splits), refits independent train/test residual nulls, sweeps
   $w \in [0, 1]$, evaluates held-out excess variance explained
   $\Delta R^2_m(w)$ (pooled and within-sample) as `%` of each modality's
   unimodal endpoint, and selects the Pareto Utopia knee $w^*$ minimizing
   Euclidean distance to $(100\%,\, 100\%)$.
3. **Joint PCA rank scan ({func}`~programfinder.tl.joint_rank_scan`):**
   Runs library-stratified nuclei cross-validation (`n_folds=2`), refits
   training nulls and weighted joint PCA up to $\max(\text{candidates})$,
   projects held-out nuclei through disjoint feature halves (random 50/50 genes
   for RNA; alternating genomic blocks for ATAC via `peak_block_bp`) under the
   frozen training nulls/means, residualizes spline-expanded QC covariates,
   computes one reduced QR per half, and counts prefix-CCA canonical
   correlations exceeding the row-permutation null `null_max_r`. Stops at the
   first candidate with gain `< plateau_gain` and selects
   `floor(mean_reproducible)`.

## Feature-space ICA (gICA) and stability

{func}`~programfinder.tl.gica` whitens the leading `n_comps` residual PCs in
**feature space** and finds an orthogonal rotation `W` that maximizes
non-Gaussianity across genes/peaks (`contrast="jade"` or `contrast="picard"`).
Both contrasts share one whitening `K`, so rotations compose orthogonally and
satisfy the read-out contract `score_to_activity @ loadings == P`.

### Modality-balanced JADE for joint multi-modal fits

On concatenated multi-modal PCA spans (e.g., ~18k RNA genes + ~104k ATAC peaks),
standard pooled JADE computes one 4th-order cumulant tensor across all concatenated
features; whichever modality has larger total 4th-order kurtosis (often the much
larger ATAC peak block or ultra-spiky genes) can dominate the rotation. Passing
`modality_weights="balanced"` (or a custom `{name: weight}` mapping summing to 1)
to {func}`~programfinder.tl.gica`:

1. Keeps the **exact same shared whitening `K`** from the full concatenated
   loadings `P`, preserving orthogonality to the pooled JADE rotation and exact
   activity reconstruction.
2. Computes each modality's centred 4th-order cumulant matrix stack separately
   over its feature mask (resolved from `adata.var["modality"]` so it is
   invariant to feature reordering, falling back to `feature_offsets`),
   normalizes each modality's stack to unit Frobenius norm into a single
   preallocated combined stack, scales by $\sqrt{\text{weight}_m}$, and jointly
   diagonalizes the combined stack.
3. Records `objective_weights`, `raw_assay_cumulant_norm`,
   `assay_diagonal_fraction`, and `assay_weighted_diagonal_fraction` in
   `adata.uns[key]["diagnostics"]` so you can directly inspect whether RNA and
   ATAC share equal diagonalization weight.

Because JADE has no random start, {func}`~programfinder.tl.gica_stability`
evaluates reliability via permuted Jacobi schedules, feature bootstraps
(stratified per modality for balanced-JADE fits), and fixed-whitening split
halves anchored to the stored rotation/whitening (propagating
`modality_weights` automatically, and using restarts for Picard). Inside an
independent subspace where individual ICA axes are not identifiable,
{func}`~programfinder.tl.gica_dependence` proposes partner groups from residual
fourth-order dependence on one fit, and
`tl.gica_stability(..., groups="partners")` tests whether each group's span is
reproducible (`verdict`: `axis`, `group`, `unresolved`, or `low support`).

## Chromosome-scale genomic read-outs

For ATAC or multiome datasets with genomic coordinates
({func}`~programfinder.pp.feature_coordinates`), ProgramFinder provides four
descriptive dosage read-outs on the gICA loadings:

- {func}`~programfinder.tl.genomic_autocorr`: six-lag genomic autocorrelation
  and megabase flatness screen.
- {func}`~programfinder.tl.chromosome_effects`: standardised mean loading
  effect per chromosome or chromosome arm.
- {func}`~programfinder.tl.copy_number_routes`: four gated dosage patterns
  (whole-chromosome share, focal run, opposite arms, multi-chromosome clone).
- {func}`~programfinder.tl.genome_profiles`: winsorised block-mean binning with
  held-out-selected TV and joint group-TV segmentation.

## Where results land on `AnnData`

| Slot | Content |
|---|---|
| `var["pf_residual_*"]`, `obs["pf_residual_depth"]`, `uns["pf_residual"]` | Null parameters and clip settings so `pp.residual_operator` rebuilds without refitting |
| `obsm["X_pf_pca"]`, `varm["pf_pca_components"]`, `var["pf_pca_mean"]`, `uns["pf_pca"]` | Residual PCA scores, loadings, residual column means, variance, and sketch provenance |
| `uns["pf_rank_screen"]` | Rank-screen summary across ranks (`method`, `plateau_rank`, `n_plateau_programs`, `per_rank`) for GLM and/or cross-split |
| `obsm["X_pf_gica"]`, `varm["pf_gica_loadings"]`, `uns["pf_gica"]` | Unit-SD positive-skew activities, feature loadings, `W`, `K`, kurtosis, stability, dependence, and genomic read-outs |
