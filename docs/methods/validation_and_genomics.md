# Program validation & genomic read-outs

After fitting PCA and gICA at the selected rank $r^*$, ProgramFinder provides
**leak-free feature-split joint GLMs** ({func}`~programfinder.tl.feature_split_glm`)
to validate every program and discover its target genes/peaks,
**pole classification & orientation** ({func}`~programfinder.tl.classify_poles`)
to distinguish one-tail, repressed, and bipolar axes, plus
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
<figure class="pf-schematic pf-sch-4">
<div class="pf-sch-panels" role="img" aria-label="Schematic of held-out CV feature-split joint GLM validation">
<svg viewBox="0 0 213 332" style="flex-grow: 213; --pf-b: 48.50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <marker id="arr-vg1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>
  <!-- Step 1: 2D Cell (row) & Feature (column) split -->
  <rect x="8" y="12" width="194" height="308" rx="7" class="pf-s-card"/>
  <text x="105" y="32" text-anchor="middle" class="pf-s-tblue">Step 1 · Split cells &amp; features</text>
  <!-- Explicit matrix axis annotations -->
  <text x="113" y="47" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">features (columns)</text>
  <line x1="34" y1="51" x2="192" y2="51" class="pf-s-dash"/>
  <text x="19" y="133" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px" transform="rotate(-90 19 133)">cells (rows)</text>
  <line x1="28" y1="56" x2="28" y2="210" class="pf-s-dash"/>
  <!-- Top half: Train cells (50%), all 100% of features -->
  <rect x="34" y="56" width="158" height="70" rx="4" class="pf-s-blue"/>
  <text x="113" y="75" text-anchor="middle" class="pf-s-tblue">Train cells (50%)</text>
  <text x="113" y="92" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">all 100% of features</text>
  <text x="113" y="109" text-anchor="middle" class="pf-s-sub" style="font-size:9px">residual → PCA → JADE ICA</text>
  <!-- Bottom half: Test cells (other 50%), split into Features A & B -->
  <rect x="34" y="132" width="158" height="78" rx="4" class="pf-s-card"/>
  <text x="113" y="147" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">Test cells (other 50%)</text>
  <rect x="39" y="155" width="72" height="49" rx="3" class="pf-s-amber"/>
  <text x="75" y="171" text-anchor="middle" class="pf-s-tamber" style="font-size:10.5px">Features A</text>
  <text x="75" y="185" text-anchor="middle" class="pf-s-sub" style="font-size:9px">(50% cols)</text>
  <text x="75" y="198" text-anchor="middle" class="pf-s-sub" style="font-size:9px">test counts A</text>
  <rect x="115" y="155" width="72" height="49" rx="3" class="pf-s-green"/>
  <text x="151" y="171" text-anchor="middle" class="pf-s-tgreen" style="font-size:10.5px">Features B</text>
  <text x="151" y="185" text-anchor="middle" class="pf-s-sub" style="font-size:9px">(50% cols)</text>
  <text x="151" y="198" text-anchor="middle" class="pf-s-sub" style="font-size:9px">test counts B</text>
  <text x="105" y="232" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">RNA: random 50/50 genes</text>
  <text x="105" y="248" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">ATAC: 1 Mb alt. blocks</text>
  <text x="105" y="268" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">Fold 2 swaps Train ↔ Test</text>
  <text x="105" y="294" text-anchor="middle" class="pf-s-sub" style="font-size:9px">(cv_folds=0 skips cell split)</text>
</svg>
<svg viewBox="213 0 226 332" style="flex-grow: 226; --pf-b: 51.47%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 2: Opposite-half activities & candidate features -->
  <rect x="224" y="12" width="204" height="308" rx="7" class="pf-s-card"/>
  <text x="326" y="32" text-anchor="middle" class="pf-s-tpurple">Step 2 · Project test halves</text>
  <text x="326" y="47" text-anchor="middle" class="pf-s-sub">at final fitted rank K</text>
  <rect x="236" y="56" width="180" height="56" rx="4" class="pf-s-purple"/>
  <text x="326" y="74" text-anchor="middle" class="pf-s-label">Frozen train weights W</text>
  <text x="326" y="89" text-anchor="middle" class="pf-s-sub">align IC order on train cells</text>
  <text x="326" y="103" text-anchor="middle" class="pf-s-sub">(partner modality kept intact)</text>
  <line x1="314" y1="112" x2="314" y2="133" class="pf-s-line" marker-end="url(#arr-vg1)"/>
  <text x="319" y="126" class="pf-s-sub" style="font-size:8.5px">project each half</text>
  <rect x="236" y="136" width="154" height="78" rx="4" class="pf-s-card"/>
  <text x="251" y="173" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px" transform="rotate(-90 251 173)">cells</text>
  <line x1="258" y1="151" x2="258" y2="195" class="pf-s-dash"/>
  <text x="287" y="147" text-anchor="middle" class="pf-s-sub" style="font-size:9px">K</text>
  <rect x="270" y="151" width="34" height="44" rx="3" class="pf-s-amber"/>
  <text x="287" y="177" text-anchor="middle" class="pf-s-tamber" style="font-size:9.5px">act_A</text>
  <text x="349" y="147" text-anchor="middle" class="pf-s-sub" style="font-size:9px">K</text>
  <rect x="332" y="151" width="34" height="44" rx="3" class="pf-s-green"/>
  <text x="349" y="177" text-anchor="middle" class="pf-s-tgreen" style="font-size:9.5px">act_B</text>
  <text x="313" y="208" text-anchor="middle" class="pf-s-sub" style="font-size:9px">half agreement: r_ab</text>
  <!-- Two explicit arrows Step 1 -> Step 2 (drawn after cards so arrowheads stay on top) -->
  <line x1="192" y1="84" x2="233" y2="84" class="pf-s-link pf-s-line" marker-end="url(#arr-vg1)"/>
  <text x="213" y="78" text-anchor="middle" class="pf-s-link pf-s-sub" style="font-size:8.5px">train W</text>
  <line x1="192" y1="172" x2="233" y2="172" class="pf-s-link pf-s-line" marker-end="url(#arr-vg1)"/>
  <text x="213" y="166" text-anchor="middle" class="pf-s-link pf-s-sub" style="font-size:8.5px">test A,B</text>
  <!-- Straight vertical arrow from train weights down open right lane to Target feature scope -->
  <line x1="406" y1="112" x2="406" y2="227" class="pf-s-line" marker-end="url(#arr-vg1)"/>
  <text x="414" y="172" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px" transform="rotate(-90 414 172)">train loadings</text>
  <rect x="236" y="230" width="180" height="76" rx="4" class="pf-s-card"/>
  <text x="326" y="249" text-anchor="middle" class="pf-s-label">Candidate target features</text>
  <text x="326" y="265" text-anchor="middle" class="pf-s-sub">top_union: top ±100 per IC</text>
  <text x="326" y="280" text-anchor="middle" class="pf-s-sub">selected on train loadings only</text>
  <text x="326" y="295" text-anchor="middle" class="pf-s-sub">or scope="all" genome-wide</text>
</svg>
<div class="pf-sch-break" style="--pf-from: 74.3%; --pf-to: 27.6%; --pf-up: 2.73cqw; --pf-down: 3.15cqw"><span class="pf-sch-head"></span></div>
<svg class="pf-sch-row-start" viewBox="439 0 210 332" style="flex-grow: 210; --pf-b: 55.10%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 3: Opposite-half joint GLM + combine folds -->
  <rect x="450" y="12" width="188" height="308" rx="7" class="pf-s-card"/>
  <text x="544" y="32" text-anchor="middle" class="pf-s-tamber">Step 3 · Held-out GLM</text>
  <text x="544" y="47" text-anchor="middle" class="pf-s-sub">strictly on unseen test cells</text>
  <text x="500" y="57" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">K</text>
  <rect x="483" y="61" width="34" height="40" rx="3" class="pf-s-amber"/>
  <text x="500" y="85" text-anchor="middle" class="pf-s-tamber" style="font-size:9.5px">act_A</text>
  <text x="588" y="57" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">K</text>
  <rect x="571" y="61" width="34" height="40" rx="3" class="pf-s-green"/>
  <text x="588" y="85" text-anchor="middle" class="pf-s-tgreen" style="font-size:9.5px">act_B</text>
  <!-- Cross arrows -->
  <line x1="510" y1="101" x2="578" y2="128" class="pf-s-line" marker-end="url(#arr-vg1)"/>
  <line x1="578" y1="101" x2="510" y2="128" class="pf-s-line" marker-end="url(#arr-vg1)"/>
  <rect x="458" y="132" width="84" height="40" rx="4" class="pf-s-card"/>
  <text x="500" y="149" text-anchor="middle" class="pf-s-tamber" style="font-size:10px">Features A</text>
  <text x="500" y="164" text-anchor="middle" class="pf-s-sub" style="font-size:9px"><tspan class="pf-s-tamber" style="font-size:9px">counts_A</tspan> ~ <tspan class="pf-s-tgreen" style="font-size:9px">act_B</tspan></text>
  <rect x="546" y="132" width="84" height="40" rx="4" class="pf-s-card"/>
  <text x="588" y="149" text-anchor="middle" class="pf-s-tgreen" style="font-size:10px">Features B</text>
  <text x="588" y="164" text-anchor="middle" class="pf-s-sub" style="font-size:9px"><tspan class="pf-s-tgreen" style="font-size:9px">counts_B</tspan> ~ <tspan class="pf-s-tamber" style="font-size:9px">act_A</tspan></text>
  <text x="544" y="191" text-anchor="middle" class="pf-s-sub">RNA: Neg. Binomial GLM</text>
  <text x="544" y="206" text-anchor="middle" class="pf-s-sub">ATAC: Binomial (cloglog)</text>
  <line x1="544" y1="213" x2="544" y2="228" class="pf-s-line" marker-end="url(#arr-vg1)"/>
  <rect x="462" y="232" width="164" height="74" rx="4" class="pf-s-red"/>
  <text x="544" y="250" text-anchor="middle" class="pf-s-tred">Combine CV folds + FDR</text>
  <text x="544" y="266" text-anchor="middle" class="pf-s-sub">merge fold β &amp; SE (all cells)</text>
  <text x="544" y="281" text-anchor="middle" class="pf-s-sub">adjust FDR across genome</text>
  <text x="544" y="296" text-anchor="middle" class="pf-s-sub">optional shuffled-IC control</text>
  <!-- Arrow Step 2 -> Step 3 (drawn after cards) -->
  <line x1="428" y1="166" x2="446" y2="166" class="pf-s-link pf-s-line" marker-end="url(#arr-vg1)"/>
</svg>
<svg viewBox="649 0 171 332" style="flex-grow: 171; --pf-b: 44.87%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 4: Validation & target outputs -->
  <rect x="660" y="12" width="152" height="308" rx="7" class="pf-s-card"/>
  <text x="736" y="32" text-anchor="middle" class="pf-s-tgreen">Step 4 · Validation</text>
  <text x="736" y="47" text-anchor="middle" class="pf-s-sub">per-IC &amp; per-feature stats</text>
  <rect x="671" y="56" width="130" height="78" rx="4" class="pf-s-green"/>
  <text x="736" y="74" text-anchor="middle" class="pf-s-tgreen">Per-IC summary</text>
  <text x="736" y="90" text-anchor="middle" class="pf-s-sub">n_sig &amp; n_sig_fc hits</text>
  <text x="736" y="105" text-anchor="middle" class="pf-s-sub">tail confirm: glm_frac</text>
  <text x="736" y="120" text-anchor="middle" class="pf-s-sub">r_ab &amp; cv_train_r</text>
  <rect x="671" y="144" width="130" height="72" rx="4" class="pf-s-blue"/>
  <text x="736" y="162" text-anchor="middle" class="pf-s-tblue">Target features</text>
  <text x="736" y="178" text-anchor="middle" class="pf-s-sub">effect β, SE, p &amp; q</text>
  <text x="736" y="193" text-anchor="middle" class="pf-s-sub">for every gene / peak</text>
  <text x="736" y="207" text-anchor="middle" class="pf-s-sub">per validated IC</text>
  <rect x="671" y="226" width="130" height="80" rx="4" class="pf-s-amber"/>
  <text x="736" y="244" text-anchor="middle" class="pf-s-tamber">Quality flags</text>
  <text x="736" y="260" text-anchor="middle" class="pf-s-sub">effective_support &lt; 100</text>
  <text x="736" y="275" text-anchor="middle" class="pf-s-sub">between_sample_share</text>
  <text x="736" y="290" text-anchor="middle" class="pf-s-sub">shuffled-IC null hits</text>
  <!-- Arrow Step 3 -> Step 4 (drawn after cards) -->
  <line x1="638" y1="166" x2="656" y2="166" class="pf-s-link pf-s-line" marker-end="url(#arr-vg1)"/>
</svg>
</div>
<figcaption><strong>Held-out CV feature-split joint GLM (<code>tl.feature_split_glm</code>).</strong> Splitting features across halves prevents 1-gene overdispersion spikes and works natively on binary ATAC peaks, while <code>cv_folds=2</code> eliminates in-sample SVD selection leakage and combines fold effects via inverse-variance meta-analysis.</figcaption>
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

- **`cv_folds=2` (default — held-out nuclei CV):** Refits residual models, PCA,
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

**How `tl.feature_split_glm` relates to `tl.rank_screen(method="glm")`:**
- Both use the same **held-out CV + disjoint feature-half** `cuglm` engine—working
  natively on NB RNA and binarized 0/1 ATAC peaks (1 Mb alternating blocks),
  preserving **100% UMI / fragment depth**, and eliminating 1-gene NB
  overdispersion spikes (`r_ab_modality ≈ 0`).
- {func}`~programfinder.tl.rank_screen` sweeps candidate ranks (computing fold
  PCAs and feature-half projections once at $\max(\text{ranks})$ and reusing
  them across all smaller ranks) to select `plateau_rank` before the final fit.
- {func}`~programfinder.tl.feature_split_glm` runs **after** your final
  full-cohort `tl.pca` / `tl.joint_pca` + `tl.gica` fit to validate every
  extracted IC, support **joint multi-modal fits** (`adatas={...}`), and store
  full per-feature effect sizes, standard errors, p/q-values, tail confirmation
  (`glm_frac`), and support diagnostics.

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

---

## Pole classification & orientation (`tl.classify_poles`)

ICA components are defined only up to sign, and their biological geometry falls
into distinct regimes: two opposing cell states (`two_tail_axis`), one active
cell state that also represses an opposing gene/peak set (`one_tail_repressed`),
a single active state with no coherent opposite pole (`one_tail`), or
sample-confounded (`unassessable_sample`) / unsupported (`unconfirmed`) axes
(and `symmetric` in cell-only mode when neither pole clears the tail reach cut
or `orientation == 0` fails the two-tail check).

{func}`~programfinder.tl.classify_poles` runs strictly on CPU after
{func}`~programfinder.tl.gica` (and optionally
{func}`~programfinder.tl.feature_split_glm`, auto-discovering unimodal or
multimodal GLM keys) without mutating `X_pf_gica`:

1. **Cell-space tail geometry & orientation:** standardises each IC by its
   median and MAD ($z = (a - \operatorname{med}) / (1.4826\,\operatorname{MAD})$),
   computes one-sided quantile reaches $r_+ = \max(Q_{1-q}(z), 0)$ and
   $r_- = \max(-Q_q(z), 0)$ (default $q = 0.01$, where $\mathcal{N}(0, 1)$
   reaches $2.33$ on both sides), their bounded symmetry ratio
   $\text{tail\_symmetry} = \min(r_+, r_-) / \max(r_+, r_-)$, and a cell-level
   bootstrap orientation $\in \{+1, 0, -1\}$. When `sample_key` is present, it
   also records `between_sample_share` and the top-1 sample's share of tail
   cells (`top_sample_tail_share`, evaluated on the oriented tail when
   `orientation != 0` and on $|z| > z_{\text{thresh}}$ when `orientation == 0`).
2. **Per-pole within-sample feature support:** rescales sample-fixed-effect
   GLM coefficients back to 1 within-sample SD via Frisch–Waugh–Lovell
   ($\hat{\beta}_{\text{within}} = \hat{\beta}\sqrt{1 - b_k}$, using the
   full-activity `between_sample_share` $b_k$ as a single-factor unit
   conversion), then summarises each pole by its significant feature count
   `n_sig`, squared-loading-weighted median `beta_within`, and weighted
   confirmation fraction `conf_top` over the top `m_top` loaded fitted features.
3. **View-time architecture & oriented features:**
   {func}`~programfinder.get.pole_table` turns the stored continuous statistics
   into transparent, threshold-overridable architecture labels (defaults:
   `min_tail_symmetry=0.70`, `min_beta_within=0.055`, `min_conf=0.40`,
   `min_n_sig=10`, `sample_level_share=0.80`; cell-only mode additionally
   requires `min_tail_reach=2.50` at $q=0.01$, whereas GLM mode relies on
   feature support unless `min_tail_reach` is passed explicitly).
   {func}`~programfinder.get.program_features` extracts oriented primary or
   repressed feature lists, and {func}`~programfinder.pl.pole_summary` /
   {func}`~programfinder.pl.pole_diagnostics` render cohort-wide and
   per-component cell-density + loading-vs-$\hat{\beta}_{\text{within}}$
   diagnostics.
