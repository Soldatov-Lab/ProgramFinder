# Program validation & genomic read-outs

After fitting PCA and gICA at the selected rank $r^*$, ProgramFinder provides
**leak-free feature-split joint GLMs** ({func}`~programfinder.tl.feature_split_glm`)
to validate every program and discover its target genes/peaks, plus
**chromosome-scale dosage read-outs** ({func}`~programfinder.tl.genomic_autocorr`,
{func}`~programfinder.tl.chromosome_effects`,
{func}`~programfinder.tl.copy_number_routes`,
{func}`~programfinder.tl.genome_profiles`) for ATAC and multiome cohorts.

## Feature-split joint GLM (`tl.feature_split_glm`)

Once an ICA basis is fitted (unimodal `tl.pca` + `tl.gica` or joint multi-modal
`tl.joint_pca` + `tl.gica`), {func}`~programfinder.tl.feature_split_glm` tests
each IC's target genes or peaks without circularity while preserving **100% of
the UMI / fragment depth** in the GLM response matrix.

```{raw} html
<figure class="pf-schematic">
<svg viewBox="0 0 820 265" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Schematic of held-out CV feature-split joint GLM validation">
  <defs>
    <marker id="arr-vg1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>

  <!-- Step 1: Training fold (cv_folds=2) -->
  <rect x="10" y="12" width="212" height="240" rx="8" class="pf-s-card"/>
  <text x="116" y="34" text-anchor="middle" class="pf-s-tblue">1. Train Fold (cv_folds=2)</text>

  <rect x="24" y="48" width="184" height="62" rx="5" class="pf-s-blue"/>
  <text x="116" y="68" text-anchor="middle" class="pf-s-label">Refit null → PCA → gICA</text>
  <text x="116" y="84" text-anchor="middle" class="pf-s-sub">strictly on training nuclei</text>
  <text x="116" y="99" text-anchor="middle" class="pf-s-sub">→ frozen linear weights W</text>

  <line x1="116" y1="110" x2="116" y2="132" class="pf-s-line" marker-end="url(#arr-vg1)"/>

  <rect x="24" y="136" width="184" height="58" rx="5" class="pf-s-purple"/>
  <text x="116" y="156" text-anchor="middle" class="pf-s-tpurple">Align to full-cohort slots</text>
  <text x="116" y="172" text-anchor="middle" class="pf-s-sub">Hungarian match on train</text>
  <text x="116" y="186" text-anchor="middle" class="pf-s-sub">nuclei only (cv_train_r)</text>

  <text x="116" y="216" text-anchor="middle" class="pf-s-sub">For cv_folds=0: uses full-cohort</text>
  <text x="116" y="232" text-anchor="middle" class="pf-s-sub">W directly (fast post-selection)</text>

  <line x1="222" y1="132" x2="248" y2="132" class="pf-s-line" marker-end="url(#arr-vg1)"/>

  <!-- Step 2: Feature-half readout on held-out nuclei -->
  <rect x="252" y="12" width="262" height="240" rx="8" class="pf-s-card"/>
  <text x="383" y="34" text-anchor="middle" class="pf-s-tamber">2. Opposite-Half Readout (Test)</text>
  <text x="383" y="49" text-anchor="middle" class="pf-s-sub">split tested modality 50/50 (partner kept intact)</text>

  <rect x="268" y="62" width="110" height="56" rx="5" class="pf-s-amber"/>
  <text x="323" y="82" text-anchor="middle" class="pf-s-tamber">Weights W_A</text>
  <text x="323" y="97" text-anchor="middle" class="pf-s-sub">(zero half B)</text>
  <text x="323" y="111" text-anchor="middle" class="pf-s-label">→ activities_A</text>

  <rect x="388" y="62" width="110" height="56" rx="5" class="pf-s-green"/>
  <text x="443" y="82" text-anchor="middle" class="pf-s-tgreen">Weights W_B</text>
  <text x="443" y="97" text-anchor="middle" class="pf-s-sub">(zero half A)</text>
  <text x="443" y="111" text-anchor="middle" class="pf-s-label">→ activities_B</text>

  <!-- Cross arrows into opposite feature halves -->
  <line x1="336" y1="118" x2="430" y2="152" class="pf-s-line" marker-end="url(#arr-vg1)"/>
  <line x1="430" y1="118" x2="336" y2="152" class="pf-s-line" marker-end="url(#arr-vg1)"/>

  <rect x="268" y="156" width="110" height="44" rx="5" class="pf-s-card"/>
  <text x="323" y="175" text-anchor="middle" class="pf-s-label">Test half-A</text>
  <text x="323" y="191" text-anchor="middle" class="pf-s-sub">features via B</text>

  <rect x="388" y="156" width="110" height="44" rx="5" class="pf-s-card"/>
  <text x="443" y="175" text-anchor="middle" class="pf-s-label">Test half-B</text>
  <text x="443" y="191" text-anchor="middle" class="pf-s-sub">features via A</text>

  <text x="383" y="220" text-anchor="middle" class="pf-s-sub">Records split reliability r_ab &amp; r_ab_modality</text>
  <text x="383" y="236" text-anchor="middle" class="pf-s-sub">1-gene NB spikes vanish from opposite half</text>

  <line x1="514" y1="132" x2="540" y2="132" class="pf-s-line" marker-end="url(#arr-vg1)"/>

  <!-- Step 3: Joint within-sample cuglm & pooling -->
  <rect x="544" y="12" width="266" height="240" rx="8" class="pf-s-card"/>
  <text x="677" y="34" text-anchor="middle" class="pf-s-tgreen">3. Joint cuglm &amp; Meta-Pool</text>

  <rect x="560" y="50" width="234" height="68" rx="5" class="pf-s-blue"/>
  <text x="677" y="69" text-anchor="middle" class="pf-s-label">Within-sample joint GLM</text>
  <text x="677" y="86" text-anchor="middle" class="pf-s-sub">RNA: NB (dispersion="glmgampoi")</text>
  <text x="677" y="102" text-anchor="middle" class="pf-s-sub">ATAC: binomial (link="cloglog")</text>

  <line x1="677" y1="118" x2="677" y2="138" class="pf-s-line" marker-end="url(#arr-vg1)"/>

  <rect x="560" y="142" width="234" height="54" rx="5" class="pf-s-green"/>
  <text x="677" y="162" text-anchor="middle" class="pf-s-tgreen">Inverse-variance pool + BH FDR</text>
  <text x="677" y="179" text-anchor="middle" class="pf-s-sub">n_sig • glm_frac • matched null=True</text>

  <text x="677" y="216" text-anchor="middle" class="pf-s-sub">scope="top_union" (fast IC screen)</text>
  <text x="677" y="232" text-anchor="middle" class="pf-s-sub">scope="all" (full-genome targets)</text>
</svg>
<figcaption><strong>Held-out CV feature-split joint GLM (<code>tl.feature_split_glm</code>).</strong> Splitting features across halves prevents 1-gene overdispersion spikes and works natively on binary ATAC peaks, while <code>cv_folds=2</code> eliminates in-sample SVD selection leakage.</figcaption>
</figure>
```

### Algorithm details

1. **Exact linear readout:** Reconstruct each IC's exact linear feature weights
   $W = V_r M_{\text{score}\to\text{act}}$ over the residual (or stacked)
   operator and verify $|\operatorname{corr}(X W,\, A_{\text{stored}})| \approx 1$
   (`rebuilt_r`).
2. **Disjoint feature-half activities:** Partition the tested modality's
   features into two disjoint 50/50 halves $A$ and $B$ (`split_mode="auto"`:
   random 50/50 for RNA; alternating `peak_block_bp=1_000_000` genomic blocks
   for ATAC when coordinates exist, else random with a warning). Zero out half
   $B$'s weights to project `activities_A` and half $A$'s weights to project
   `activities_B`—keeping the partner modality's weights intact in joint fits
   because they carry no sampling noise of the tested modality—and record both
   joint split reliability `r_ab` and pure within-modality reliability
   `r_ab_modality`.
3. **Chunked joint within-sample GLM (`cuglm`):** Test half-$B$ features
   against `activities_A` and half-$A$ features against `activities_B`:

   $$\eta_{ij} = \log(\text{depth}_i) + b_{\text{sample}(i)} + \sum_{k=1}^{K} \beta_{jk}\,\operatorname{zscore}(\text{IC}_k^{(-h)})$$

   using `family="nb", dispersion="glmgampoi"` for UMI counts (default
   `min_feature_nuclei=100`) and `family="binomial", link="cloglog"` for
   binarized ATAC peaks (default `min_feature_nuclei=0`). Effect-size filtered
   metrics (`n_sig_fc`, `glm_fc_frac_*`) additionally require
   $|\beta| \ge \text{min\_abs\_coef}$ (default `0.405`, $\approx 1.5\times$
   fold change).

### Operating modes & controls

- **`cv_folds=2` (default — held-out nuclei CV):** Refits residual nulls, PCA,
  and gICA strictly on each training fold (replaying stored PCA method,
  modality weighting, and gICA hyperparameters), projects unseen held-out
  nuclei through the frozen training $W$ (with alive-feature slicing for both
  NB and Bernoulli), and fits `cuglm` strictly on held-out nuclei. Per-fold
  two-sided Wald tests are strictly out-of-sample, while fold ICs are aligned
  to the stored full-cohort slots on training cells only (`cv_train_r`) for
  exploratory inverse-variance pooling across folds with BH scaled by the union
  of fold-eligible features.
- **`cv_folds=0` (same-cell locked-IC mode):** Projects full-cohort $W$ on the
  same cells used to fit PCA/gICA. Useful for fast full-genome feature
  membership (`scope="all"`) at a **pre-selected rank $r^*$** (chosen by
  {func}`~programfinder.tl.rank_scan` or
  {func}`~programfinder.tl.joint_rank_scan`), but **not** leak-free for rank
  selection or screening weak trailing ICs because in-sample SVD aligns both
  feature halves (and the partner modality) with the same noise cell vector.
- **`scope="top_union"` (default — fast IC screen):** Fits the union of the
  top `m_union=100` positive and negative loaded testable features per IC,
  applies conservative genome-wide BH (scaled by `n_tested_genome`), and scores
  each tail's confirmation share `glm_frac` over the top `m_glm=50`
  matching-sign features at $q < \text{alpha}$ (`0.05`).
- **`scope="all"` (full-genome membership):** Fits every feature with
  $\ge \text{min\_feature\_nuclei}$ detections in host-sliced chunks
  (`chunk_features=10_000`) with pooled genome-wide BH.
- **Controls & caveats:** {func}`~programfinder.get.feature_split_glm_table`
  flags low-support spikes (`effective_support < 100`) and pure sample-offset
  ICs (`between_sample_share >= 0.8`, since $b_{\text{sample}}$ absorbs them),
  while `null=True` runs a matched within-sample row-shuffled-IC GLM
  calibration check (preserving within-sample IC covariance; optionally capped
  at `null_max_features`). Access per-feature statistics via
  {func}`~programfinder.get.feature_split_glm_features`. For default RNA depth
  (total UMI count across all genes), a tested gene still contributes slightly
  to cell depth scaling of opposite-half residuals.

**Why Feature-Split GLM complements Binomial Count-Thinning (`tl.rank_screen`):**
- Works **natively on binarized 0/1 ATAC peaks** (where Binomial thinning
  cannot split binary observations into two independent copies).
- **Eliminates 1-gene NB overdispersion spikes**, where Binomial thinning of a
  heavily overdispersed burst still leaks correlated counts into both halves,
  whereas feature splitting puts the spike gene strictly in one half so it
  vanishes from the opposite-half activity (`r_ab_modality ≈ 0`).
- **Preserves 100% UMI / fragment depth** in the GLM response matrix.
- With `cv_folds=2` (default), provides **out-of-sample held-out validation**
  aligned to the full-cohort IC numbering (`cv_train_r`).

---

## Chromosome-scale genomic read-outs

For ATAC or multiome datasets with genomic coordinates recorded by
{func}`~programfinder.pp.feature_coordinates` (`var["pf_chrom"]`,
`var["pf_start"]`, `var["pf_end"]`, `var["pf_mid"]`), ProgramFinder provides
four descriptive dosage read-outs on the gICA loadings (diagnostic loading
summaries, not formal statistical tests of DNA copy number):

- {func}`~programfinder.tl.genomic_autocorr`: six-lag genomic autocorrelation
  and megabase flatness screen (loadings that stay correlated at megabase
  separation behave like dosage blocks rather than focal regulatory programs;
  {func}`~programfinder.pl.genomic_autocorr`).
- {func}`~programfinder.tl.chromosome_effects`: standardised mean loading
  effect per chromosome (`level="chrom"`) or chromosome arm (`level="arm"`), in
  units of each component's own loading spread
  ({func}`~programfinder.pl.chromosome_effects`).
- {func}`~programfinder.tl.copy_number_routes`: four gated dosage patterns
  (whole-chromosome top-loading share, focal contiguous run `run_z`,
  opposite-sign arms on one chromosome, and multi-chromosome clone second arm;
  excluding `chrY` by default), tabulated via
  {func}`~programfinder.get.copy_number_table` and plotted via
  {func}`~programfinder.pl.copy_number_routes`.
- {func}`~programfinder.tl.genome_profiles`: winsorised block-mean binning with
  batch-means SE, followed by per-component weighted TV and joint group-TV
  piecewise-constant segmentation in the whitened activity metric, with
  regularisation selected by held-out block split and a one-SE rule
  ({func}`~programfinder.pl.genome_profiles`).
