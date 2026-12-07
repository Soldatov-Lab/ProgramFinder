# Choosing the rank (PCA & ICA)

Choosing how many components to extract is a core challenge in single-cell
factorization: evaluating component significance or variance on the **same**
data used to fit PCA/ICA suffers from severe post-selection double-dipping
(even pure 0-program noise produces inflated in-sample scores and hundreds of
false-positive genes).

ProgramFinder eliminates double-dipping by holding out independent information
along **cells**, **features**, or **counts**, offering a fast **PCA-level**
rank estimator (recommended default) alongside two **ICA-level** rank screens.

## Which rank estimator should I use?

| Method | Level | What is split? | Modalities | Needs `cuglm`? | QC spline control? | When to use |
|---|---|---|---|---|---|---|
| {func}`~programfinder.tl.rank_scan` / {func}`~programfinder.tl.joint_rank_scan` | **PCA** *(recommended)* | **Cells** (CV folds) **& features** (disjoint 50/50 halves) | NB RNA, Bernoulli ATAC, joint RNA+ATAC | No | Yes (`qc_keys`) | Fast default for picking $r^*$ before full-cohort PCA + gICA |
| {func}`~programfinder.tl.rank_screen` (`method="glm"`) | **ICA** | **Counts** (50/50 Binomial thinning) | Integer UMI / fragment counts | Yes | Covariates (`covariates_key`) | Directly count how many ICs have held-out DE genes |
| {func}`~programfinder.tl.rank_screen` (`method="cross_split"`) | **ICA** | **Cells** (disjoint 50/50 halves) | Single-modality NB RNA or Bernoulli ATAC | No | No | Test whether the full null → PCA → gICA pipeline reproduces |

```{raw} html
<figure class="pf-schematic">
<svg viewBox="0 0 820 235" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Comparison of the three leak-free rank selection splitting strategies">
  <!-- Panel 1: Prefix-CCA -->
  <rect x="8" y="8" width="256" height="219" rx="8" class="pf-s-card"/>
  <text x="136" y="30" text-anchor="middle" class="pf-s-tblue">1. Prefix-CCA PCA Rank Scan</text>
  <text x="136" y="45" text-anchor="middle" class="pf-s-sub">tl.rank_scan / tl.joint_rank_scan</text>
  <!-- Matrix icon: split both rows (train/test) and cols (A/B) -->
  <text x="136" y="64" text-anchor="middle" class="pf-s-sub">features (genes / genomic blocks)</text>
  <text x="38" y="114" text-anchor="middle" class="pf-s-sub" transform="rotate(-90 38 114)">cells</text>
  <rect x="52" y="72" width="168" height="44" rx="3" class="pf-s-blue"/>
  <text x="136" y="98" text-anchor="middle" class="pf-s-tblue">Train fold (fit null + PCA)</text>
  <rect x="52" y="120" width="82" height="38" rx="3" class="pf-s-amber"/>
  <text x="93" y="143" text-anchor="middle" class="pf-s-tamber">Test half A</text>
  <rect x="138" y="120" width="82" height="38" rx="3" class="pf-s-green"/>
  <text x="179" y="143" text-anchor="middle" class="pf-s-tgreen">Test half B</text>
  <text x="136" y="177" text-anchor="middle" class="pf-s-label">Do unseen cells agree across</text>
  <text x="136" y="192" text-anchor="middle" class="pf-s-label">disjoint feature halves?</text>
  <text x="136" y="212" text-anchor="middle" class="pf-s-sub">RNA • ATAC • Joint • No cuglm</text>

  <!-- Panel 2: Count-Split GLM -->
  <rect x="282" y="8" width="256" height="219" rx="8" class="pf-s-card"/>
  <text x="410" y="30" text-anchor="middle" class="pf-s-tamber">2. Count-Split GLM Plateau</text>
  <text x="410" y="45" text-anchor="middle" class="pf-s-sub">tl.rank_screen(method="glm")</text>
  <text x="410" y="64" text-anchor="middle" class="pf-s-sub">entrywise Binomial(X, 0.5)</text>
  <!-- Two stacked matrices -->
  <rect x="326" y="74" width="76" height="82" rx="3" class="pf-s-blue"/>
  <text x="364" y="108" text-anchor="middle" class="pf-s-tblue">X_fit</text>
  <text x="364" y="124" text-anchor="middle" class="pf-s-sub">PCA+gICA</text>
  <text x="410" y="118" text-anchor="middle" class="pf-s-title">+</text>
  <rect x="418" y="74" width="76" height="82" rx="3" class="pf-s-amber"/>
  <text x="456" y="108" text-anchor="middle" class="pf-s-tamber">X_test</text>
  <text x="456" y="124" text-anchor="middle" class="pf-s-sub">cuglm</text>
  <text x="410" y="177" text-anchor="middle" class="pf-s-label">How many ICs retain held-out</text>
  <text x="410" y="192" text-anchor="middle" class="pf-s-label">DE genes on thinned counts?</text>
  <text x="410" y="212" text-anchor="middle" class="pf-s-sub">Integer UMI / counts • Needs cuglm</text>

  <!-- Panel 3: Cell-Split Cross-Projection -->
  <rect x="556" y="8" width="256" height="219" rx="8" class="pf-s-card"/>
  <text x="684" y="30" text-anchor="middle" class="pf-s-tgreen">3. Cell-Split Cross-Proj. ICA</text>
  <text x="684" y="45" text-anchor="middle" class="pf-s-sub">tl.rank_screen(method="cross_split")</text>
  <text x="684" y="64" text-anchor="middle" class="pf-s-sub">50/50 cell partitions (n_splits)</text>
  <rect x="600" y="72" width="168" height="40" rx="3" class="pf-s-purple"/>
  <text x="684" y="96" text-anchor="middle" class="pf-s-tpurple">Cell half A (full pipeline)</text>
  <rect x="600" y="118" width="168" height="40" rx="3" class="pf-s-green"/>
  <text x="684" y="142" text-anchor="middle" class="pf-s-tgreen">Cell half B (full pipeline)</text>
  <text x="684" y="177" text-anchor="middle" class="pf-s-label">Do independent half-A &amp; half-B</text>
  <text x="684" y="192" text-anchor="middle" class="pf-s-label">ICs match after cross-projection?</text>
  <text x="684" y="212" text-anchor="middle" class="pf-s-sub">Unimodal RNA / ATAC • No cuglm</text>
</svg>
<figcaption><strong>Three ways ProgramFinder prevents rank-selection leakage.</strong> Prefix-CCA (left) is the recommended default: it splits both cells and features to estimate the reproducible PCA subspace dimension directly in a few seconds, without sweeping ICA or requiring <code>cuglm</code>.</figcaption>
</figure>
```

---

## 1. PCA rank estimation (`tl.rank_scan` & `tl.joint_rank_scan`)

### Intuition

Suppose a principal component captures a genuine biological state—say, a B-cell
or plasma-cell program expressed across dozens of genes (or hundreds of peaks).
If you learn the PCA loadings on **half of the cells** (training fold) and then
project the **remaining unseen cells** (test fold) separately through two
disjoint halves of the features (half $A$ and half $B$), the same unseen cells
will score high on both $Z_A$ and $Z_B$.

By contrast, a **noise PC** or a **single-gene overdispersion burst** fails
twice: its random cell pattern does not carry over to unseen cells, and a
single-gene spike only lives in one feature half so its opposite-half projection
collapses to zero. Canonical correlation analysis (CCA) between $Z_A$ and $Z_B$
counts exactly how many linearly independent dimensions exceed a matched
row-permutation null.

```{raw} html
<figure class="pf-schematic">
<svg viewBox="0 0 820 315" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Step-by-step schematic of cross-validated feature-half prefix-CCA PCA rank estimation">
  <defs>
    <marker id="arr-rs2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>

  <!-- Step 1: Training fold -->
  <rect x="10" y="14" width="188" height="122" rx="7" class="pf-s-card"/>
  <text x="104" y="34" text-anchor="middle" class="pf-s-tblue">Step 1 · Training fold</text>
  <rect x="24" y="45" width="160" height="36" rx="4" class="pf-s-blue"/>
  <text x="104" y="61" text-anchor="middle" class="pf-s-label">Refit residual null(s)</text>
  <text x="104" y="75" text-anchor="middle" class="pf-s-sub">strictly on train cells</text>
  <rect x="24" y="90" width="160" height="36" rx="4" class="pf-s-blue"/>
  <text x="104" y="106" text-anchor="middle" class="pf-s-label">1 Block Krylov PCA</text>
  <text x="104" y="120" text-anchor="middle" class="pf-s-sub">up to k_max → loadings V</text>

  <!-- Step 2: Held-out feature-half projection -->
  <rect x="10" y="162" width="188" height="140" rx="7" class="pf-s-card"/>
  <text x="104" y="182" text-anchor="middle" class="pf-s-tamber">Step 2 · Held-out cells</text>
  <text x="104" y="197" text-anchor="middle" class="pf-s-sub">frozen train null + alive features</text>
  <rect x="22" y="208" width="76" height="44" rx="4" class="pf-s-amber"/>
  <text x="60" y="227" text-anchor="middle" class="pf-s-tamber">Half A</text>
  <text x="60" y="242" text-anchor="middle" class="pf-s-sub">→ Z_A</text>
  <rect x="110" y="208" width="76" height="44" rx="4" class="pf-s-green"/>
  <text x="148" y="227" text-anchor="middle" class="pf-s-tgreen">Half B</text>
  <text x="148" y="242" text-anchor="middle" class="pf-s-sub">→ Z_B</text>
  <text x="104" y="272" text-anchor="middle" class="pf-s-sub">RNA: random 50/50 genes</text>
  <text x="104" y="287" text-anchor="middle" class="pf-s-sub">ATAC: 1 Mb alt. genomic blocks</text>

  <!-- Arrow Step 1 -> Step 2 (frozen V & null) -->
  <line x1="104" y1="136" x2="104" y2="158" class="pf-s-line" marker-end="url(#arr-rs2)"/>
  <text x="112" y="152" class="pf-s-sub">frozen null &amp; V</text>

  <!-- Arrow Step 2 -> Step 3 -->
  <line x1="198" y1="230" x2="228" y2="165" class="pf-s-line" marker-end="url(#arr-rs2)"/>

  <!-- Step 3: Residualize + Single QR + Prefix CCA -->
  <rect x="232" y="14" width="276" height="288" rx="7" class="pf-s-card"/>
  <text x="370" y="34" text-anchor="middle" class="pf-s-tpurple">Step 3 · Single QR &amp; Prefix CCA</text>

  <rect x="248" y="46" width="244" height="54" rx="4" class="pf-s-purple"/>
  <text x="370" y="65" text-anchor="middle" class="pf-s-label">Center + project out QC splines</text>
  <text x="370" y="80" text-anchor="middle" class="pf-s-sub">pooled / within_library • cubic B-splines B_QC</text>
  <text x="370" y="93" text-anchor="middle" class="pf-s-sub">one reduced QR per half → Q_A, Q_B</text>

  <line x1="370" y1="100" x2="370" y2="117" class="pf-s-line" marker-end="url(#arr-rs2)"/>

  <!-- Nested k x k subblock illustration -->
  <rect x="248" y="121" width="244" height="88" rx="4" class="pf-s-card"/>
  <text x="370" y="138" text-anchor="middle" class="pf-s-label">Cross-matrix Q_Aᵀ Q_B (k_max × k_max)</text>
  <!-- Nested squares -->
  <rect x="266" y="147" width="52" height="52" rx="2" class="pf-s-blue" fill-opacity="0.35"/>
  <rect x="266" y="147" width="36" height="36" rx="2" class="pf-s-amber" fill-opacity="0.55"/>
  <rect x="266" y="147" width="20" height="20" rx="2" class="pf-s-green" fill-opacity="0.75"/>
  <text x="276" y="161" text-anchor="middle" class="pf-s-sub" style="font-size:9px">k₁</text>
  <text x="295" y="177" text-anchor="middle" class="pf-s-sub" style="font-size:9px">k₂</text>
  <text x="311" y="195" text-anchor="middle" class="pf-s-sub" style="font-size:9px">k₃</text>
  <text x="334" y="162" class="pf-s-sub">Leading k × k SVD gives</text>
  <text x="334" y="177" class="pf-s-label">canonical r: ρ_{k,1} … ρ_{k,k}</text>
  <text x="334" y="193" class="pf-s-sub">at every candidate k for free!</text>

  <line x1="370" y1="209" x2="370" y2="226" class="pf-s-line" marker-end="url(#arr-rs2)"/>

  <rect x="248" y="230" width="244" height="58" rx="4" class="pf-s-red"/>
  <text x="370" y="249" text-anchor="middle" class="pf-s-tred">Matched permutation null (×20)</text>
  <text x="370" y="264" text-anchor="middle" class="pf-s-sub">permute rows of Q_B, re-orth ⊥ B_QC</text>
  <text x="370" y="279" text-anchor="middle" class="pf-s-label">count m(k) = #{ ρ_{k,j} &gt; τ_k }</text>

  <!-- Arrow Step 3 -> Step 4 -->
  <line x1="508" y1="160" x2="536" y2="160" class="pf-s-line" marker-end="url(#arr-rs2)"/>

  <!-- Step 4: Plateau plot -->
  <rect x="540" y="14" width="270" height="288" rx="7" class="pf-s-card"/>
  <text x="675" y="34" text-anchor="middle" class="pf-s-tgreen">Step 4 · Plateau → r*</text>
  <text x="675" y="49" text-anchor="middle" class="pf-s-sub">mean reproducible m̄(k) across CV folds</text>

  <!-- Mini axes -->
  <line x1="578" y1="215" x2="788" y2="215" class="pf-s-line"/>
  <line x1="578" y1="215" x2="578" y2="75" class="pf-s-line"/>
  <text x="683" y="234" text-anchor="middle" class="pf-s-sub">candidate PCA rank k</text>
  <text x="562" y="145" text-anchor="middle" class="pf-s-sub" transform="rotate(-90 562 145)">reproducible m̄(k)</text>
  <!-- Diagonal y=x dashed -->
  <line x1="578" y1="215" x2="718" y2="75" class="pf-s-dash"/>
  <text x="698" y="88" class="pf-s-sub" style="font-size:9.5px">m = k</text>
  <!-- Horizontal plateau line -->
  <line x1="578" y1="118" x2="784" y2="118" class="pf-s-dash"/>
  <text x="583" y="113" class="pf-s-tgreen" style="font-size:10px">r* = ⌊m̄(k_i)⌋</text>
  <!-- Curve points -->
  <polyline points="598,195 628,166 658,138 690,119 726,117 766,118" fill="none" stroke="var(--pf-sch-blue-stroke)" stroke-width="2.4"/>
  <circle cx="598" cy="195" r="3.5" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="628" cy="166" r="3.5" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="658" cy="138" r="3.5" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="690" cy="119" r="5.5" fill="var(--pf-sch-green-stroke)" stroke="var(--pf-sch-card)" stroke-width="1.5"/>
  <circle cx="726" cy="117" r="3.5" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="766" cy="118" r="3.5" fill="var(--pf-sch-blue-stroke)"/>
  <!-- Bracket showing gain < plateau_gain -->
  <line x1="690" y1="119" x2="690" y2="215" class="pf-s-dash"/>
  <text x="690" y="250" text-anchor="middle" class="pf-s-tgreen">plateau k_i (gain &lt; 1.0)</text>
  <rect x="556" y="260" width="238" height="30" rx="4" class="pf-s-green"/>
  <text x="675" y="279" text-anchor="middle" class="pf-s-tgreen">Fit full-cohort PCA + gICA at r*</text>
</svg>
<figcaption><strong>Prefix-CCA PCA rank estimation (<code>tl.rank_scan</code> / <code>tl.joint_rank_scan</code>).</strong> Each CV fold fits only one PCA at <code>max(candidates)</code> and one QR per feature half; nested <em>k</em> × <em>k</em> subblocks evaluate every candidate rank against a QC-preserving permutation null.</figcaption>
</figure>
```

### Algorithm details

Both {func}`~programfinder.tl.rank_scan` (unimodal) and
{func}`~programfinder.tl.joint_rank_scan` (paired RNA + ATAC) share the same
cross-validated prefix-CCA engine:

1. **Stratified cell cross-validation (`n_folds=2` default):** Partition cells
   into $F$ folds, stratified by `library_key` (or `sample_key`) when given.
2. **Training-fold fit:** Refit the residual null(s) from scratch on training
   cells (inheriting model, residual type, clip, depth bins, and dispersion)
   and run one centred randomized PCA (default `pca_method="krylov"`) up to
   $k_{\max} = \max(\text{candidates})$, producing loadings
   $V \in \mathbb{R}^{G \times k_{\max}}$. In
   {func}`~programfinder.tl.joint_rank_scan`, fixed bulk-noise modality weights
   are resolved once before CV (unless `noise_energy` is supplied).
3. **Disjoint feature-half projection on held-out cells:** Split each
   modality's features into disjoint 50/50 halves $A$ and $B$:
   - In {func}`~programfinder.tl.rank_scan`, `split_mode="auto"` (default) uses
     a fresh per-fold random 50/50 gene split for NB/RNA and alternating
     genomic blocks (`peak_block_bp=1_000_000`, falling back to random when
     coordinates are unavailable) for Bernoulli/ATAC so adjacent co-accessible
     peaks cannot leak across halves.
   - In {func}`~programfinder.tl.joint_rank_scan`, RNA uses a per-fold random
     50/50 split and ATAC uses alternating `peak_block_bp` genomic blocks (else
     random), summing the weighted half projections across modalities.
   - Held-out cells are projected through the **frozen** training null
     parameters and column means, dropping features absent in training via
     alive-feature slicing so newly observed rare features cannot trigger
     spikes or aborts.
4. **Scope & non-linear QC residualization:** Center $Z_A, Z_B$ globally
   (`scope="pooled"`) or within library (`scope="within_library"` — evaluated
   alongside `"pooled"` whenever `library_key` or `sample_key` is provided;
   `selection_scope="pooled"` by default). If `qc_keys` are supplied (e.g.
   depth, mitochondrial fraction, TSS enrichment), group-center each covariate
   by library, expand continuous covariates into cubic B-splines
   (`spline_knots=5`; binary columns stay linear), orthonormalize the nuisance
   basis $B_{\text{QC}}$ on the test fold, and project it out of both halves.
5. **Single QR & prefix-CCA spectra:** Compute one reduced QR per half,
   $Z_A = Q_A R_A$ and $Z_B = Q_B R_B$ (requiring effective held-out dimension
   $n_{\text{test}} - n_{\text{groups}} - p_{\text{QC}} \ge 2 k_{\max}$).
   Because the prefixes $Q_A[:, :k]$ and $Q_B[:, :k]$ span the exact rank-$k$
   projected subspaces, the canonical correlations at every candidate $k$ are
   simply the singular values of the leading $k \times k$ subblock:

   $$\rho_{k,1} \ge \dots \ge \rho_{k,k} = \sigma\!\left((Q_A^\top Q_B)_{:k,:k}\right)$$

6. **Matched permutation null (`n_permutations=20` default):** Permute rows of
   $Q_B$ (within library for `within_library` scope, globally for `pooled`),
   re-project orthogonal to $B_{\text{QC}}$ and re-orthonormalize when QC
   covariates are present (preserving exact effective dimension), and take the
   maximum leading null canonical correlation across permutations:

   $$\tau_k = \max_{1 \le p \le P}\; \sigma_1\!\left((Q_A^\top Q_B^{(p)})_{:k,:k}\right)$$

   Count reproducible directions $m(k) = \#\{j \le k : \rho_{k,j} > \tau_k\}$
   and average across folds to obtain $\bar{m}(k)$.
7. **Plateau rule:** Scan candidates in ascending order and stop at the first
   candidate $k_i$ whose forward gain drops below `plateau_gain` (default
   `1.0`): $\bar{m}(k_{i+1}) - \bar{m}(k_i) < \text{plateau\_gain}$ (warning
   if no plateau is reached up to $k_{\max}$). The selected rank is
   $r^* = \lfloor \bar{m}(k_i) \rfloor$ under `selection_scope`
   (`selected_rank`).

Tabulate with {func}`~programfinder.get.rank_scan_table` (unimodal) or
{func}`~programfinder.get.joint_rank_scan_table` /
{func}`~programfinder.get.joint_rank_spectra_table` (multi-modal), and plot
with {func}`~programfinder.pl.rank_scan` or
{func}`~programfinder.pl.joint_rank_scan`.

---

## 2. ICA-level rank screening (`tl.rank_screen`)

When you want to evaluate candidate ranks directly at the **ICA** level on a
single modality, {func}`~programfinder.tl.rank_screen` provides two
complementary criteria (`method="glm"`, `method="cross_split"`, or
`method="both"`), tabulated via {func}`~programfinder.get.rank_screen_table` /
{func}`~programfinder.get.screen_table` and plotted via
{func}`~programfinder.pl.rank_screen`.

```{raw} html
<figure class="pf-schematic">
<svg viewBox="0 0 820 310" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Side-by-side schematic of Binomial count-split GLM and cell-split cross-projection ICA rank screening">
  <defs>
    <marker id="arr-rs3" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>

  <!-- Left box: Binomial count-split GLM -->
  <rect x="8" y="8" width="396" height="294" rx="8" class="pf-s-card"/>
  <text x="206" y="30" text-anchor="middle" class="pf-s-tamber">A. Binomial Count-Split GLM (method="glm")</text>

  <rect x="136" y="44" width="140" height="32" rx="4" class="pf-s-card"/>
  <text x="206" y="64" text-anchor="middle" class="pf-s-label">Integer counts X</text>

  <!-- Fork to X_fit and X_test -->
  <line x1="170" y1="76" x2="108" y2="104" class="pf-s-line" marker-end="url(#arr-rs3)"/>
  <line x1="242" y1="76" x2="304" y2="104" class="pf-s-line" marker-end="url(#arr-rs3)"/>
  <text x="206" y="95" text-anchor="middle" class="pf-s-sub">Binomial(X, 0.5)</text>

  <rect x="24" y="108" width="168" height="44" rx="4" class="pf-s-blue"/>
  <text x="108" y="127" text-anchor="middle" class="pf-s-tblue">X_fit (50% counts)</text>
  <text x="108" y="142" text-anchor="middle" class="pf-s-sub">null → PCA → gICA(r)</text>

  <rect x="220" y="108" width="168" height="44" rx="4" class="pf-s-amber"/>
  <text x="304" y="127" text-anchor="middle" class="pf-s-tamber">X_test = X − X_fit</text>
  <text x="304" y="142" text-anchor="middle" class="pf-s-sub">fit MoM φ once</text>

  <line x1="108" y1="152" x2="108" y2="178" class="pf-s-line" marker-end="url(#arr-rs3)"/>
  <line x1="304" y1="152" x2="304" y2="178" class="pf-s-line" marker-end="url(#arr-rs3)"/>

  <rect x="24" y="182" width="364" height="48" rx="4" class="pf-s-amber"/>
  <text x="206" y="202" text-anchor="middle" class="pf-s-label">Joint NB Wald GLM via cuglm on X_test</text>
  <text x="206" y="218" text-anchor="middle" class="pf-s-sub">regress X_test genes on candidate IC activities from X_fit</text>

  <line x1="206" y1="230" x2="206" y2="248" class="pf-s-line" marker-end="url(#arr-rs3)"/>

  <rect x="24" y="252" width="364" height="36" rx="4" class="pf-s-green"/>
  <text x="206" y="274" text-anchor="middle" class="pf-s-tgreen">Count ICs with ≥ min_hits (FDR &lt; 0.05) → n_glm_pass plateau</text>

  <!-- Right box: Cell-split cross-projection ICA -->
  <rect x="416" y="8" width="396" height="294" rx="8" class="pf-s-card"/>
  <text x="614" y="30" text-anchor="middle" class="pf-s-tgreen">B. Cell-Split Cross-Projection (method="cross_split")</text>

  <rect x="534" y="44" width="160" height="32" rx="4" class="pf-s-card"/>
  <text x="614" y="64" text-anchor="middle" class="pf-s-label">Unimodal counts X</text>

  <line x1="578" y1="76" x2="516" y2="104" class="pf-s-line" marker-end="url(#arr-rs3)"/>
  <line x1="650" y1="76" x2="712" y2="104" class="pf-s-line" marker-end="url(#arr-rs3)"/>
  <text x="614" y="95" text-anchor="middle" class="pf-s-sub">50/50 cell split</text>

  <rect x="432" y="108" width="168" height="44" rx="4" class="pf-s-purple"/>
  <text x="516" y="127" text-anchor="middle" class="pf-s-tpurple">Cell half A</text>
  <text x="516" y="142" text-anchor="middle" class="pf-s-sub">null_A → PCA_A → gICA_A(r)</text>

  <rect x="628" y="108" width="168" height="44" rx="4" class="pf-s-green"/>
  <text x="712" y="127" text-anchor="middle" class="pf-s-tgreen">Cell half B</text>
  <text x="712" y="142" text-anchor="middle" class="pf-s-sub">null_B → PCA_B → gICA_B(r)</text>

  <!-- Cross arrows -->
  <line x1="555" y1="152" x2="668" y2="180" class="pf-s-line" marker-end="url(#arr-rs3)"/>
  <line x1="673" y1="152" x2="560" y2="180" class="pf-s-line" marker-end="url(#arr-rs3)"/>

  <rect x="432" y="182" width="364" height="48" rx="4" class="pf-s-blue"/>
  <text x="614" y="202" text-anchor="middle" class="pf-s-label">Matrix-free cross-projection + Hungarian match</text>
  <text x="614" y="218" text-anchor="middle" class="pf-s-sub">Â_{B←A} = Z_{c,B} F_A vs. A_B  &amp;  Â_{A←B} = Z_{c,A} F_B vs. A_A</text>

  <line x1="614" y1="230" x2="614" y2="248" class="pf-s-line" marker-end="url(#arr-rs3)"/>

  <rect x="432" y="252" width="364" height="36" rx="4" class="pf-s-green"/>
  <text x="614" y="274" text-anchor="middle" class="pf-s-tgreen">Count pairs with r_sym ≥ 0.30 → n_cross_split_pass plateau</text>
</svg>
<figcaption><strong>ICA-level rank screening (<code>tl.rank_screen</code>).</strong> Both methods sweep candidate ranks <em>r</em> and count how many extracted ICs survive an independent held-out check, producing a flat plateau once all true programs are captured.</figcaption>
</figure>
```

### Binomial count-split GLM-hit plateau (`method="glm"`)

For integer count models (`count_split="auto"` → `0.5`), each count entry is
thinned via

$$X^{\text{fit}}_{ij} \sim \operatorname{Binomial}(X_{ij},\, 0.5), \qquad X^{\text{test}}_{ij} = X_{ij} - X^{\text{fit}}_{ij}$$

Under a Poisson null, $X^{\text{fit}}$ and $X^{\text{test}}$ are strictly
independent (Neufeld et al. 2024). Under Negative Binomial overdispersion
$\phi > 0$, Binomial thinning leaves residual covariance
$p(1 - p)\phi \mu^2$ and acts as a fast empirical thinning heuristic at modest
overdispersion:

1. Fit the residual null, centred randomized PCA, and gICA **only on
   $X^{\text{fit}}$** across the candidate ranks.
2. Estimate feature-wise MoM dispersion once **strictly on $X^{\text{test}}$**.
3. Run a joint NB Wald GLM (`cuglm`) of every gene on the candidate IC
   activities **only on $X^{\text{test}}$**, counting genes with
   $\text{FDR} < \alpha$ (`0.05`).
4. Count ICs passing the held-out gate (`>= min_hits`, default `5`). Real
   programs generalize across the split; noise ICs drop to 0 hits, yielding a
   flat plateau in `n_glm_pass`.

For Bernoulli ATAC data, `cuglm` supports `family="binomial"` with the
`cloglog` link (`count_split=False`, in-sample — prefer `method="cross_split"`
or {func}`~programfinder.tl.rank_scan` for leak-free ATAC rank estimation); for
integer fragment counts it also supports `family="poisson"` with
count-splitting.

### Cell-split cross-projection ICA (`method="cross_split"`)

As a single-modality, dependency-free complement (working identically on NB RNA
and Bernoulli ATAC `AnnData` matrices without requiring `cuglm`),
`method="cross_split"` tests whether each IC's **entire pipeline** (residual
null → PCA → gICA) reproduces across disjoint 50/50 cell partitions:

1. Partition cells into disjoint halves $A$ and $B$ (`n_splits=3` repeats).
2. Fit independent residual nulls, centred randomized PCA (once at
   $\max(\text{ranks})$), and feature-space gICA on $A$ and $B$ separately.
3. Cross-project $B$'s residual operator through $A$'s exact matrix-free ICA
   readout filter $F_A = V_A M_A$ ($\hat{A}_{B \leftarrow A} = Z_{c,B} F_A$,
   via a single PCA cross-projection per half) and symmetrically $A$ through
   $F_B$.
4. Hungarian-match components on the symmetrized activity correlation

   $$r_{\text{sym}}(i, j) = \tfrac{1}{2}\Big(\big|\operatorname{corr}(\hat{A}_{B \leftarrow A, i},\, A_{B, j})\big| + \big|\operatorname{corr}(A_{A, i},\, \hat{A}_{A \leftarrow B, j})\big|\Big)$$

True programs reproduce cleanly ($r_{\text{sym}} \ge \text{min\_r}$, default
`0.30`), while noise and few-cell outlier bursts collapse to the null floor
($\sim 0.1$), yielding a matching `n_cross_split_pass` plateau. Pass
`method="both"` to run both criteria side by side.

:::{tip} Fit full-data gICA at `plateau_rank`
When using {func}`~programfinder.tl.rank_screen`,
`adata.uns["pf_rank_screen"]["plateau_rank"]` is the smallest rank at which the
passing count reaches its plateau. Refit full-data `tl.pca` + `tl.gica` at
`plateau_rank` (rather than truncating to `n_plateau_programs`): ICA needs
subspace slack to unmix all true factors cleanly, and held-out GLM hits or
marker loadings separate real programs from trailing noise ICs.
:::
