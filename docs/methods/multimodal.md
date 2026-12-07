# Multi-modal weighting & joint PCA

For paired multi-modal cohorts (such as RNA UMI counts + ATAC peaks over
aligned nuclei), naive horizontal concatenation lets whichever modality has
more features or larger noise variance (typically ~100k+ ATAC peaks vs. ~18k
RNA genes) dominate the leading principal components.

ProgramFinder solves this in three matrix-free steps: **zero-prior MCV weight
selection** ({func}`~programfinder.tl.mcv_weight_sweep`), **joint PCA rank
estimation** ({func}`~programfinder.tl.joint_rank_scan`), and **bulk-noise
weighted joint PCA** ({func}`~programfinder.tl.joint_pca`).

## Zero-prior MCV weight sweep (`tl.mcv_weight_sweep`)

{func}`~programfinder.tl.mcv_weight_sweep` selects the ATAC weight
$w \in [0, 1]$ without requiring cell-type labels or external priors:

```{raw} html
<figure class="pf-schematic pf-sch-3">
<div class="pf-sch-panels" role="img" aria-label="Schematic of zero-prior Molecular Cross-Validation weight sweep and Pareto Utopia knee selection">
<svg viewBox="0 0 255 265" style="flex-grow: 255" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <marker id="arr-mm1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>
  <!-- Step 1: Hybrid train/test split -->
  <rect x="10" y="12" width="230" height="240" rx="8" class="pf-s-card"/>
  <text x="125" y="34" text-anchor="middle" class="pf-s-tblue">1. Disjoint Train / Test Views</text>
  <rect x="24" y="48" width="202" height="72" rx="5" class="pf-s-blue"/>
  <text x="125" y="67" text-anchor="middle" class="pf-s-tblue">RNA (NB counts)</text>
  <text x="125" y="84" text-anchor="middle" class="pf-s-sub" style="font-size:9px">mode="hybrid": 50/50 Binomial UMI split</text>
  <text x="125" y="100" text-anchor="middle" class="pf-s-sub" style="font-size:9px">or mode="feature_split": 50/50 genes</text>
  <text x="125" y="114" text-anchor="middle" class="pf-s-label">X_rna,tr  |  X_rna,te</text>
  <rect x="24" y="132" width="202" height="72" rx="5" class="pf-s-amber"/>
  <text x="125" y="151" text-anchor="middle" class="pf-s-tamber">ATAC (Bernoulli peaks)</text>
  <text x="125" y="168" text-anchor="middle" class="pf-s-sub">alternating 1 Mb genomic blocks</text>
  <text x="125" y="184" text-anchor="middle" class="pf-s-sub">(or random 50/50 without coords)</text>
  <text x="125" y="198" text-anchor="middle" class="pf-s-label">X_atac,tr  |  X_atac,te</text>
  <text x="125" y="226" text-anchor="middle" class="pf-s-sub">Independent train &amp; test residual</text>
  <text x="125" y="240" text-anchor="middle" class="pf-s-sub">nulls + bulk noise estimates</text>
</svg>
<div class="pf-sch-break" style="--pf-from: 50%; --pf-to: 50%; --pf-up: 5.10cqw; --pf-down: 4.55cqw"><span class="pf-sch-head"></span></div>
<svg class="pf-sch-row-start" viewBox="255 0 264 265" style="flex-grow: 264" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <line x1="240" y1="132" x2="266" y2="132" class="pf-s-link pf-s-line" marker-end="url(#arr-mm1)"/>
  <!-- Step 2: Sweep w -->
  <rect x="270" y="12" width="234" height="240" rx="8" class="pf-s-card"/>
  <text x="387" y="34" text-anchor="middle" class="pf-s-tpurple">2. Sweep w ∈ [0, 1] on Train</text>
  <rect x="286" y="48" width="202" height="58" rx="5" class="pf-s-purple"/>
  <text x="387" y="68" text-anchor="middle" class="pf-s-label">Stacked train PCA U_k(w)</text>
  <text x="387" y="84" text-anchor="middle" class="pf-s-sub">[√(1−w)·X̃_rna,tr , √w·X̃_atac,tr]</text>
  <text x="387" y="99" text-anchor="middle" class="pf-s-sub">w = 0 (RNA only) … 1 (ATAC only)</text>
  <line x1="387" y1="106" x2="387" y2="128" class="pf-s-line" marker-end="url(#arr-mm1)"/>
  <rect x="286" y="132" width="202" height="106" rx="5" class="pf-s-card"/>
  <text x="387" y="152" text-anchor="middle" class="pf-s-label">Score on held-out Test</text>
  <text x="387" y="170" text-anchor="middle" class="pf-s-sub">Excess variance ΔR²_m(w)</text>
  <text x="387" y="186" text-anchor="middle" class="pf-s-sub">above bulk noise floor d·noise_te</text>
  <text x="387" y="205" text-anchor="middle" class="pf-s-tblue">pooled &amp; within-sample</text>
  <text x="387" y="222" text-anchor="middle" class="pf-s-sub">normalized to unimodal 100%</text>
</svg>
<div class="pf-sch-break" style="--pf-from: 50%; --pf-to: 50%; --pf-up: 4.92cqw; --pf-down: 3.99cqw"><span class="pf-sch-head"></span></div>
<svg class="pf-sch-row-start" viewBox="519 0 301 265" style="flex-grow: 301" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <line x1="504" y1="132" x2="530" y2="132" class="pf-s-link pf-s-line" marker-end="url(#arr-mm1)"/>
  <!-- Step 3: Pareto Utopia knee plot -->
  <rect x="534" y="12" width="276" height="240" rx="8" class="pf-s-card"/>
  <text x="672" y="34" text-anchor="middle" class="pf-s-tgreen">3. Pareto Utopia Knee → w*</text>
  <!-- Axes -->
  <line x1="576" y1="205" x2="782" y2="205" class="pf-s-line"/>
  <line x1="576" y1="205" x2="576" y2="62" class="pf-s-line"/>
  <text x="679" y="224" text-anchor="middle" class="pf-s-sub">% RNA unimodal ΔR²</text>
  <text x="559" y="134" text-anchor="middle" class="pf-s-sub" transform="rotate(-90 559 134)">% ATAC unimodal ΔR²</text>
  <!-- 100% dashed reference lines -->
  <line x1="576" y1="84" x2="758" y2="84" class="pf-s-dash"/>
  <line x1="758" y1="84" x2="758" y2="205" class="pf-s-dash"/>
  <!-- Utopia star/circle at (100%, 100%) -->
  <circle cx="758" cy="84" r="4.5" fill="var(--pf-sch-red-stroke)"/>
  <text x="802" y="72" text-anchor="end" class="pf-s-tred" style="font-size:10px">Utopia (100%, 100%)</text>
  <!-- Pareto curve from w=1 (top-left) to w=0 (bottom-right) -->
  <path d="M 616 84 Q 748 80 758 178" fill="none" stroke="var(--pf-sch-blue-stroke)" stroke-width="2.4"/>
  <circle cx="616" cy="84" r="3.5" fill="var(--pf-sch-amber-stroke)"/>
  <text x="616" y="74" text-anchor="middle" class="pf-s-tamber" style="font-size:10px">w=1</text>
  <circle cx="758" cy="178" r="3.5" fill="var(--pf-sch-blue-stroke)"/>
  <text x="774" y="182" class="pf-s-tblue" style="font-size:10px">w=0</text>
  <!-- Knee point -->
  <line x1="758" y1="84" x2="736" y2="103" stroke="var(--pf-sch-green-stroke)" stroke-width="1.5" stroke-dasharray="3 2"/>
  <circle cx="736" cy="103" r="5.5" fill="var(--pf-sch-green-stroke)" stroke="var(--pf-sch-card)" stroke-width="1.5"/>
  <text x="682" y="130" text-anchor="end" class="pf-s-tgreen" style="font-size:11px">w* (min dist)</text>
  <text x="672" y="242" text-anchor="middle" class="pf-s-sub">retains near-100% of both modalities</text>
</svg>
</div>
<figcaption><strong>Zero-prior Molecular Cross-Validation (<code>tl.mcv_weight_sweep</code>).</strong> Evaluating held-out excess variance along <em>w</em> ∈ [0, 1] traces the RNA–ATAC Pareto frontier; the Utopia knee <em>w*</em> maximizes joint retention without any cell labels.</figcaption>
</figure>
```

1. **Disjoint train/test splits:**
   - `mode="hybrid"` (default): 50/50 Binomial UMI thinning for integer RNA
     counts (exact independence under Poisson; empirical heuristic under NB
     overdispersion) plus a 50/50 disjoint ATAC peak split (alternating
     `peak_block_bp=1_000_000` genomic blocks when coordinates exist, else
     random).
   - `mode="feature_split"`: 50/50 random gene split plus 50/50 ATAC peak split.
2. **Sweep & held-out excess variance:** Refits independent train and test
   residual nulls, sweeps $w \in [0, 1]$ (including both unimodal endpoints
   `0.0` and `1.0`, plus a random orthonormal subspace control `"rand"`), and
   evaluates held-out excess variance explained at each subspace dimension
   $k \in \text{eval\_ks}$ (default `(25, 50, 75, 100)`):

   $$\Delta R^2_m(w) = \frac{\|U_k(w)^\top X_{m,\text{test}}\|_F^2 - d \cdot \text{noise}_{m,\text{test}}}{\|X_{m,\text{test}}\|_F^2}$$

   both **pooled** and **within-sample** (via nested orthogonalization against
   sample indicators when `sample_key` is provided, in which case
   `within_sample` is the primary scope).
3. **Pareto knee selection:** Normalizes each modality's curve to its unimodal
   endpoint ($w = 0$ for RNA, $w = 1$ for ATAC) and picks `recommended_w` at
   `primary_k` as the **Pareto Utopia knee** minimizing Euclidean distance to
   $(100\%,\, 100\%)$ (also recording geometric-mean and min-retention knees;
   falling back to min-max scaling with a warning if an endpoint excess is
   non-positive).

Tabulate with {func}`~programfinder.get.mcv_weight_table` and plot with
{func}`~programfinder.pl.mcv_weight_sweep`.

## Joint rank selection (`tl.joint_rank_scan` & `tl.joint_rank_screen`)

With $w^*$ chosen, {func}`~programfinder.tl.joint_rank_scan` estimates the
reproducible joint PCA subspace rank $r^*$ using the cross-validated
feature-half prefix-CCA engine described in {doc}`rank_selection`—combining
random 50/50 RNA gene halves with alternating `peak_block_bp` ATAC genomic-block
halves. To cross-check rank directly at the **Modality-Balanced JADE IC** level
across both RNA and ATAC, {func}`~programfinder.tl.joint_rank_screen` runs the
hoisted 2-fold CV feature-split GLM screen over candidate ranks (counting
either-modality and per-modality passing ICs alongside a matched shuffled-IC
negative control).

## Bulk-noise weighted joint PCA (`tl.joint_pca`)

{func}`~programfinder.tl.joint_pca` puts every modality onto a common bulk
noise unit before concatenating their matrix-free residual operators via
`StackedOperator`:

1. **Bulk noise energy:** For each modality $m$, estimates
   $\text{noise}_m = \mathbb{E}[\|X_m^\top q\|_2^2]$ over `n_noise=64` random
   unit cell directions $q$ projected orthogonal to the leading unimodal PC
   spans (up to `noise_n_comps`, default `min(100, n_comps)`) and sample
   indicators (`sample_key`).
2. **Weighted concatenation:** Normalizes each centred block to unit bulk noise
   energy $\tilde{X}_m = X_m / \sqrt{\text{noise}_m}$ and stacks them as

   $$\big[\sqrt{1 - w}\,\tilde{X}_{\text{RNA}},\; \sqrt{w}\,\tilde{X}_{\text{ATAC}}\big]$$

   Defaulting to equal bulk-noise weighting ($w = 0.5$, $\alpha = 1.0$), this
   is equivalently parameterized as power-law scaling $\text{noise}_m^{-\alpha / 2}$
   with

   $$\frac{w}{1 - w} = \left(\frac{\text{noise}_{\text{ATAC}}}{\text{noise}_{\text{RNA}}}\right)^{1 - \alpha}$$

   or overridden directly via explicit `weights`.
3. **Matrix-free Block Krylov PCA & hand-off:** Decomposes the stacked operator
   with Randomized Block Krylov (`method="krylov"` default) and per-PC Ritz
   residual diagnostics (see {doc}`residuals_and_pca`), returning a lightweight
   joint `AnnData` (no dense `.X`) carrying `obsm["X_pf_joint_pca"]`,
   `varm["pf_joint_pca_components"]`, `var["modality"]`, `var["feature_name"]`,
   and `uns["pf_joint_pca"]` (`feature_offsets`, `noise_energy`,
   `modality_variance_nu`, `provenance`) ready to plug straight into
   {func}`~programfinder.tl.gica`.
