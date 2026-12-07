# Feature-space ICA, dependence & stability

Principal components span the reproducible cellular subspace, but their axes
are constrained to be orthogonal and typically mix multiple biological programs.
ProgramFinder rotates the leading PCA span in **feature space** (gICA) to
recover sparse, interpretable gene and chromatin programs, then checks whether
each axis—or coupled subspace—is reproducible.

## Feature-space whitening & orthogonal rotation (`tl.gica`)

Given the leading `n_comps` residual PCA scores $Z_c \in \mathbb{R}^{N \times r}$
and loading rows $P \in \mathbb{R}^{r \times G}$, {func}`~programfinder.tl.gica`
row-centres the loadings $x = P - \bar{P}$, computes the feature-space
whitening $K = \Lambda^{-1/2} U^\top$ (where $U \Lambda U^\top = x x^\top / G$
so $K x x^\top K^\top / G = I$), and finds an orthogonal rotation $W \in O(r)$
maximizing non-Gaussianity across features:

- **`contrast="jade"` (default):** Fourth-order cumulant joint
  diagonalization (Cardoso & Souloumiac 1993) via batched round-robin cyclic
  Jacobi on GPU or CPU, with no random initialization.
- **`contrast="picard"`:** Picard-O (`fun="tanh"`, optional `python-picard`,
  CPU-only) run on the **exact same** whitening $K$ so feasible source sets
  coincide across contrasts.

Both contrasts enforce the same display convention—cell activities
$A = Z_c K^{-1} W^\top$ are scaled to unit standard deviation and oriented to
positive skewness, while loadings $G = W K P$ carry the matching scale and
sign—and guarantee exact span reconstruction
`score_to_activity @ loadings == P` ($< 10^{-8}$ relative error).

## Modality-balanced JADE

On concatenated multi-modal PCA spans (e.g. ~18k RNA genes + ~104k ATAC peaks),
standard pooled JADE computes a single 4th-order cumulant tensor across all
features; whichever modality carries larger total 4th-order kurtosis (often the
much larger ATAC peak block or ultra-spiky genes) can dominate the rotation.

Passing `modality_weights="balanced"` (or a custom `{name: weight}` mapping
summing to 1) to {func}`~programfinder.tl.gica`:

1. Keeps the **exact same shared whitening $K$** from the full concatenated
   loadings $P$, preserving orthogonality to pooled JADE and exact activity
   reconstruction.
2. Computes each modality's centred 4th-order cumulant matrix stack separately
   over its feature mask (resolved from `adata.var["modality"]` so it is
   invariant to feature reordering, falling back to `feature_offsets`),
   normalizes each stack to unit Frobenius norm into one preallocated combined
   stack, scales by $\sqrt{\text{weight}_m}$, and jointly diagonalizes the
   combined stack.
3. Records `objective_weights`, `raw_assay_cumulant_norm`,
   `assay_diagonal_fraction`, and `assay_weighted_diagonal_fraction` in
   `adata.uns[key]["diagnostics"]` so you can verify equal diagonalization
   weight across modalities.

## Residual dependence & independent subspaces (`tl.gica_dependence`)

Under an independent-subspace model, JADE is a joint block-diagonalizer of the
4th-order cumulants (Theis 2006). Components belonging to a shared multi-axis
subspace cannot have their individual axes uniquely identified, even when the
subspace itself is strongly reproducible—they leave residual pairwise
dependence in a single fit.

From one fitted basis, {func}`~programfinder.tl.gica_dependence` evaluates two
pairwise dependence statistics on the whitened sources $s$:

- **Energy correlation (`statistic="energy"`, default):**
  $E_{ab} = \operatorname{corr}(s_a^2, s_b^2)$. Under a per-source feature
  permutation null, the exact null mean is $0$ and variance is $1 / (G - 1)$
  regardless of heavy tails, yielding a deterministic z-score

  $$z_E = E \sqrt{G - 1}$$

  free of finite-sample permutation variance.
- **Residual cross-cumulant energy (`zD`):**
  $D_{ab} = \sum_{i,j} \operatorname{cum}(s_a, s_b, s_i, s_j)^2$, referred to
  `reps` sampled permutations (reported for inspection, not recommended for
  partner ranking on heavy-tailed loadings).

To avoid global-threshold chaining through hub components, candidate groups are
proposed via a local **mutual top-`top_k`** rule among supported components
with $z \ge z_{\min}$ (default `top_k=2`, `z_min=5.0`).

## Reliability & subspace span recovery (`tl.gica_stability`)

{func}`~programfinder.tl.gica_stability` combines cell-support, optimiser,
resampling, and subspace checks (tabulated via
{func}`~programfinder.get.stability_table`):

- **Effective support:** Always computes the inverse participation ratio of
  each component's squared cell activities,
  $\text{IPR}_k = 1 / \sum_i p_{ik}^2$ (in cells; default `min_support=100`),
  catching single-cell or few-cell spikes that can still be optimiser-stable.
- **Optimiser stability:** Re-diagonalizes the same cumulant stack under
  permuted Jacobi `schedules` for JADE, or runs random `restarts` for Picard.
  Components satisfying `worst_abs_r > stable_r` (default `0.99`) and
  `effective_support >= min_support` enter the `stable` mask.
- **Feature bootstraps & fixed-whitening split halves (JADE):** `bootstraps`
  refits (including whitening) on resampled features—stratified per modality
  for balanced-JADE fits—while `split_mask` (e.g. `alternating_blocks` for
  ATAC or a random split for RNA) fits both feature halves under the fixed
  full-data whitening, propagating `modality_weights` automatically.
- **Subspace span recovery (`groups`):** Passing `groups="partners"` (top 1–2
  partners from {func}`~programfinder.tl.gica_dependence`),
  `groups="dependence"`, or custom index lists evaluates each group's worst
  smallest canonical correlation across feature-bootstrap refits against
  `group_gate` (default `0.9`), assigning every component a clear `verdict`:
  - `axis`: the individual axis is reproducible;
  - `group`: the axis rotates inside a reproducible multi-component subspace;
  - `unresolved`: neither the axis nor its proposed group reached `group_gate`;
  - `low support`: below `min_support` cells.
