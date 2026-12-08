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

## Bootstrap refits & IC stability map (`tl.gica_stability`)

Under an independent-subspace model, JADE is a joint block-diagonalizer of the
4th-order cumulants (Theis 2006). Components belonging to a shared multi-axis
subspace cannot have their individual axes uniquely identified, even when the
subspace itself is strongly reproducible—across resampled refits they rotate
into one another rather than locking onto fixed individual directions.

{func}`~programfinder.tl.gica_stability` combines cell-support, optimiser,
bootstrap resampling, and **IC-graph connected-component** checks (tabulated via
{func}`~programfinder.get.stability_table` and
{func}`~programfinder.get.stability_groups`, and plotted with
{func}`~programfinder.pl.stability_map`):

- **Effective support:** Always computes the inverse participation ratio of
  each component's squared cell activities,
  $\text{IPR}_k = 1 / \sum_i p_{ik}^2$ (in cells; default `min_support=100`),
  catching single-cell or few-cell spikes that can still be optimiser-stable.
- **Optimiser stability:** Re-diagonalizes the same cumulant stack under
  permuted Jacobi `schedules` for JADE, or runs random `restarts` for Picard.
  Components satisfying `worst_abs_r > stable_r` (default `0.99`) and
  `effective_support >= min_support` enter the `stable` mask.
- **Bootstrap refits (`bootstraps > 0`, features or cells):**
  - **`bootstrap_axis="features"` (default, fast, JADE):** resamples features
    with replacement on the fixed rank-$r$ PCA loadings (stratified per modality
    for balanced-JADE multiome fits) and refits whitening + JADE.
  - **`bootstrap_axis="cells"` (JADE or Picard, unimodal or multiome):**
    resamples cells with replacement, refits the residual null → centred PCA →
    gICA per draw, and projects the full cohort through each refit's loadings so
    all `B * r` refit ICs share the same cell vector (pass `adatas={"rna": rna,
    "atac": atac}` for joint multiome fits).
- **Fixed-whitening split halves (JADE):** `split_mask` (e.g.
  `alternating_blocks` for ATAC or a random split for RNA) fits both feature
  halves under the fixed full-data whitening, propagating `modality_weights`
  automatically.
- **IC `|r|` kNN → Leiden → ForceAtlas2 → connected components (`build_map=True`):**
  Every refit IC across the `B` bootstrap runs is treated as a node (`B * r`
  nodes total):
  1. Build the undirected union `k`-NN graph (`n_neighbors=15`) weighted by
     `|Pearson r|` of cell activities across runs.
  2. Cluster recurring ICs with deterministic Leiden (`igraph` + `leidenalg`,
     with a built-in pure-NumPy greedy modularity fallback when those optional
     packages are not installed) and map each reference IC to its home cluster.
  3. Embed the graph in 2-D with **ForceAtlas2** (`cugraph.force_atlas2` on GPU
     when RAPIDS is installed, or ProgramFinder's vectorized NumPy / CuPy
     ForceAtlas2 solver).
  4. Count inter-cluster kNN *bridge* edges; clusters joined by at least
     `bridge_min_edges` bridges (default `max(2, round(0.25 * B))`)—as well as
     multi-program merged or ring Leiden clusters—form connected-component
     groups whose joint subspace recovery is scored against `group_gate`
     (default `0.9`, allowing up to `max_below_fraction=0.10` outlier draws),
     assigning every component a clear `verdict`:
     - `axis`: the individual axis clears `group_gate` in at least
       `1 - max_below_fraction` of refits;
     - `group`: the axis rotates inside a reproducible multi-component
       connected-component subspace;
     - `unresolved`: neither the axis nor its connected-component group cleared
       the gate;
     - `low support`: below `min_support` cells.

:::{note} Choosing between `bootstrap_axis="features"` and `bootstrap_axis="cells"`
Because gICA runs ICA in feature space, **`bootstrap_axis="features"`** is the
fast default for testing **rotation identifiability** on the fixed rank-$r$ PCA
span (proving an axis is uniquely oriented, not that the PCA span itself is
real; pair with `split_mask=alternating_blocks(...)` on ATAC to guard against
local co-accessibility). Use **`bootstrap_axis="cells"`** as a confirmatory
full-pipeline check (when testing edge-of-rank or low-support components, when
rank was not checked with `cross_split`, or whenever `contrast="picard"`). Note
that cell-bootstrap `|r|` sits on a slightly lower scale than feature-bootstrap
`|r|`, and i.i.d. cell resampling does not replace donor-level generalization
checks.
:::
