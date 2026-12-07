# Choosing the rank (PCA & ICA)

Choosing how many components to extract is a core challenge in single-cell
factorization: evaluating component significance or variance on the **same**
data used to fit PCA/ICA suffers from severe post-selection double-dipping
(even pure 0-program noise produces inflated in-sample scores and hundreds of
false-positive genes).

ProgramFinder eliminates double-dipping by holding out independent information
along **cells** and **features**, offering a fast **PCA-level** rank estimator
(recommended default) alongside two **ICA-level** rank screens.

## Which rank estimator should I use?

| Method | Level | What is split? | Modalities | Needs `cuglm`? | QC spline control? | When to use |
|---|---|---|---|---|---|---|
| {func}`~programfinder.tl.rank_scan` / {func}`~programfinder.tl.joint_rank_scan` | **PCA** *(recommended)* | **Cells** (CV folds) **& features** (disjoint 50/50 halves) | NB RNA, Bernoulli ATAC, joint RNA+ATAC | No | Yes (`qc_keys`) | Fast default for picking $r^*$ before full-cohort PCA + gICA |
| {func}`~programfinder.tl.rank_screen` (`method="glm"`) / {func}`~programfinder.tl.joint_rank_screen` | **ICA** | **Cells** (CV folds) **& features** (disjoint 50/50 halves) | NB RNA, Bernoulli ATAC, joint RNA+ATAC (100% depth) | Yes | Samples / covariates (`sample_key`, `covariates_key`) | Directly count how many ICs have held-out DE genes/peaks (`plateau_rank`) |
| {func}`~programfinder.tl.rank_screen` (`method="cross_split"`) | **ICA** | **Cells** (disjoint 50/50 halves) | Single-modality NB RNA or Bernoulli ATAC | No | No | Test whether the full residual model → PCA → gICA pipeline reproduces |

```{raw} html
<figure class="pf-schematic pf-sch-3">
<div class="pf-sch-panels" role="img" aria-label="Comparison of the three leak-free rank selection splitting strategies">
<svg viewBox="0 0 273 276" style="flex-grow: 273" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Panel 1: Prefix-CCA -->
  <rect x="8" y="8" width="256" height="260" rx="8" class="pf-s-card pf-s-card-pca"/>
  <rect x="50" y="17" width="172" height="18" rx="9" class="pf-s-pill-pca"/>
  <text x="136" y="29.5" text-anchor="middle" class="pf-s-pill-text">PCA RANK SWEEP · DEFAULT</text>
  <g transform="translate(0 26)">
    <text x="136" y="30" text-anchor="middle" class="pf-s-tblue">1. Prefix-CCA PCA Rank Scan</text>
    <text x="136" y="45" text-anchor="middle" class="pf-s-sub">tl.rank_scan / tl.joint_rank_scan</text>
    <text x="142" y="62" text-anchor="middle" class="pf-s-sub" style="font-size:9px">features (columns)</text>
    <line x1="56" y1="66" x2="228" y2="66" class="pf-s-dash"/>
    <text x="38" y="119" text-anchor="middle" class="pf-s-sub" style="font-size:9px" transform="rotate(-90 38 119)">cells (rows)</text>
    <line x1="48" y1="71" x2="48" y2="167" class="pf-s-dash"/>
    <rect x="56" y="71" width="172" height="44" rx="3" class="pf-s-blue"/>
    <text x="142" y="90" text-anchor="middle" class="pf-s-tblue" style="font-size:10.5px">Train cells (50%, all features)</text>
    <text x="142" y="106" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">residual model + 1 PCA</text>
    <rect x="56" y="121" width="84" height="46" rx="3" class="pf-s-amber"/>
    <text x="98" y="140" text-anchor="middle" class="pf-s-tamber" style="font-size:10px">Test · Feats A</text>
    <text x="98" y="156" text-anchor="middle" class="pf-s-sub" style="font-size:9px">→ scores A</text>
    <rect x="144" y="121" width="84" height="46" rx="3" class="pf-s-green"/>
    <text x="186" y="140" text-anchor="middle" class="pf-s-tgreen" style="font-size:10px">Test · Feats B</text>
    <text x="186" y="156" text-anchor="middle" class="pf-s-sub" style="font-size:9px">→ scores B</text>
    <text x="136" y="190" text-anchor="middle" class="pf-s-label">Do unseen cells agree across</text>
    <text x="136" y="205" text-anchor="middle" class="pf-s-label">disjoint feature halves?</text>
    <text x="136" y="227" text-anchor="middle" class="pf-s-sub">RNA • ATAC • Joint • No cuglm</text>
  </g>
</svg>
<svg class="pf-sch-row-start" viewBox="273 0 274 276" style="flex-grow: 274" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Panel 2: Feature-Split CV GLM -->
  <rect x="282" y="8" width="256" height="260" rx="8" class="pf-s-card pf-s-card-ica"/>
  <rect x="350" y="17" width="120" height="18" rx="9" class="pf-s-pill-ica"/>
  <text x="410" y="29.5" text-anchor="middle" class="pf-s-pill-text">ICA RANK SWEEP</text>
  <g transform="translate(0 26)">
    <text x="410" y="30" text-anchor="middle" class="pf-s-tamber">2. Feature-Split CV GLM Plateau</text>
    <text x="410" y="45" text-anchor="middle" class="pf-s-sub">tl.rank_screen / tl.joint_rank_screen</text>
    <text x="416" y="62" text-anchor="middle" class="pf-s-sub" style="font-size:9px">features (columns)</text>
    <line x1="330" y1="66" x2="502" y2="66" class="pf-s-dash"/>
    <text x="312" y="119" text-anchor="middle" class="pf-s-sub" style="font-size:9px" transform="rotate(-90 312 119)">cells (rows)</text>
    <line x1="322" y1="71" x2="322" y2="167" class="pf-s-dash"/>
    <rect x="330" y="71" width="172" height="44" rx="3" class="pf-s-blue"/>
    <text x="416" y="90" text-anchor="middle" class="pf-s-tblue" style="font-size:10.5px">Train cells (50%, all features)</text>
    <text x="416" y="106" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">1 PCA → JADE ICA(r)</text>
    <rect x="330" y="121" width="84" height="46" rx="3" class="pf-s-amber"/>
    <text x="372" y="140" text-anchor="middle" class="pf-s-tamber" style="font-size:10px">Test · Feats A</text>
    <text x="372" y="156" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px"><tspan class="pf-s-tamber" style="font-size:8.5px">counts_A</tspan> ~ <tspan class="pf-s-tgreen" style="font-size:8.5px">act_B</tspan></text>
    <rect x="418" y="121" width="84" height="46" rx="3" class="pf-s-green"/>
    <text x="460" y="140" text-anchor="middle" class="pf-s-tgreen" style="font-size:10px">Test · Feats B</text>
    <text x="460" y="156" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px"><tspan class="pf-s-tgreen" style="font-size:8.5px">counts_B</tspan> ~ <tspan class="pf-s-tamber" style="font-size:8.5px">act_A</tspan></text>
    <text x="410" y="190" text-anchor="middle" class="pf-s-label">How many ICs retain held-out</text>
    <text x="410" y="205" text-anchor="middle" class="pf-s-label">DE genes/peaks on unseen cells?</text>
    <text x="410" y="227" text-anchor="middle" class="pf-s-sub">RNA • ATAC • Joint • Needs cuglm</text>
  </g>
</svg>
<svg class="pf-sch-row-start" viewBox="547 0 273 276" style="flex-grow: 273" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Panel 3: Cell-Split Cross-Projection -->
  <rect x="556" y="8" width="256" height="260" rx="8" class="pf-s-card pf-s-card-ica"/>
  <rect x="624" y="17" width="120" height="18" rx="9" class="pf-s-pill-ica"/>
  <text x="684" y="29.5" text-anchor="middle" class="pf-s-pill-text">ICA RANK SWEEP</text>
  <g transform="translate(0 26)">
    <text x="684" y="30" text-anchor="middle" class="pf-s-tgreen">3. Cell-Split Cross-Proj. ICA</text>
    <text x="684" y="45" text-anchor="middle" class="pf-s-sub">tl.rank_screen(method="cross_split")</text>
    <text x="690" y="62" text-anchor="middle" class="pf-s-sub" style="font-size:9px">features (columns)</text>
    <line x1="604" y1="66" x2="776" y2="66" class="pf-s-dash"/>
    <text x="586" y="119" text-anchor="middle" class="pf-s-sub" style="font-size:9px" transform="rotate(-90 586 119)">cells (rows)</text>
    <line x1="596" y1="71" x2="596" y2="167" class="pf-s-dash"/>
    <rect x="604" y="71" width="172" height="44" rx="3" class="pf-s-purple"/>
    <text x="690" y="90" text-anchor="middle" class="pf-s-tpurple" style="font-size:10.5px">Cell half A (50%, all features)</text>
    <text x="690" y="106" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">residual → 1 PCA → ICA_A</text>
    <rect x="604" y="121" width="172" height="46" rx="3" class="pf-s-green"/>
    <text x="690" y="141" text-anchor="middle" class="pf-s-tgreen" style="font-size:10.5px">Cell half B (50%, all features)</text>
    <text x="690" y="157" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">residual → 1 PCA → ICA_B</text>
    <text x="684" y="190" text-anchor="middle" class="pf-s-label">Do independent half-A &amp; half-B</text>
    <text x="684" y="205" text-anchor="middle" class="pf-s-label">ICs match after cross-projection?</text>
    <text x="684" y="227" text-anchor="middle" class="pf-s-sub">Unimodal RNA / ATAC • No cuglm</text>
  </g>
</svg>
</div>
<figcaption><strong>Three ways ProgramFinder prevents rank-selection leakage.</strong> Prefix-CCA (<span style="color: var(--pf-sch-blue-text)"><strong>blue</strong></span>) sweeps the PCA rank; the two <code>rank_screen</code> methods (<span style="color: var(--pf-sch-purple-text)"><strong>purple</strong></span>) fit ICA at every candidate rank and sweep the ICA rank. Prefix-CCA is the recommended default: it splits both cells and features to estimate the reproducible PCA subspace dimension directly in a few seconds, without sweeping ICA or requiring <code>cuglm</code>.</figcaption>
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
<figure class="pf-schematic pf-sch-4">
<div class="pf-sch-panels" role="img" aria-label="Step-by-step schematic of cross-validated feature-half prefix-CCA PCA rank estimation">
<svg viewBox="0 0 213 332" style="flex-grow: 213; --pf-b: 49.40%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <marker id="arr-rs2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>
  <!-- Step 1: 2D Cell (row) & Feature (column) split + compute once -->
  <rect x="8" y="12" width="194" height="308" rx="7" class="pf-s-card"/>
  <text x="105" y="32" text-anchor="middle" class="pf-s-tblue">Step 1 · Split &amp; compute once</text>
  <!-- Explicit matrix axis annotations -->
  <text x="113" y="47" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">features (columns)</text>
  <line x1="34" y1="51" x2="192" y2="51" class="pf-s-dash"/>
  <text x="19" y="133" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px" transform="rotate(-90 19 133)">cells (rows)</text>
  <line x1="28" y1="56" x2="28" y2="210" class="pf-s-dash"/>
  <!-- Top half: Train cells (50%), all 100% of features -->
  <rect x="34" y="56" width="158" height="70" rx="4" class="pf-s-blue"/>
  <text x="113" y="76" text-anchor="middle" class="pf-s-tblue">Train cells (50%)</text>
  <text x="113" y="93" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">all 100% of features</text>
  <text x="113" y="110" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">residual model + 1 PCA (max k)</text>
  <!-- Bottom half: Test cells (other 50%), split into Features A & B -->
  <rect x="34" y="132" width="158" height="78" rx="4" class="pf-s-card"/>
  <text x="113" y="147" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">Test cells (other 50%)</text>
  <rect x="39" y="155" width="72" height="49" rx="3" class="pf-s-amber"/>
  <text x="75" y="171" text-anchor="middle" class="pf-s-tamber" style="font-size:10.5px">Features A</text>
  <text x="75" y="185" text-anchor="middle" class="pf-s-sub" style="font-size:9px">(50% cols)</text>
  <text x="75" y="198" text-anchor="middle" class="pf-s-sub" style="font-size:9px">→ Z_A</text>
  <rect x="115" y="155" width="72" height="49" rx="3" class="pf-s-green"/>
  <text x="151" y="171" text-anchor="middle" class="pf-s-tgreen" style="font-size:10.5px">Features B</text>
  <text x="151" y="185" text-anchor="middle" class="pf-s-sub" style="font-size:9px">(50% cols)</text>
  <text x="151" y="198" text-anchor="middle" class="pf-s-sub" style="font-size:9px">→ Z_B</text>
  <text x="105" y="232" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">projected via frozen train model &amp; PCs</text>
  <text x="105" y="252" text-anchor="middle" class="pf-s-sub">RNA: random 50/50 genes</text>
  <text x="105" y="268" text-anchor="middle" class="pf-s-sub">ATAC: 1 Mb alt. blocks</text>
  <text x="105" y="294" text-anchor="middle" class="pf-s-sub">Fold 2 swaps Train ↔ Test</text>
</svg>
<svg viewBox="213 0 218 332" style="flex-grow: 218; --pf-b: 50.57%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 2: Clean & Orthonormalize -->
  <rect x="224" y="12" width="196" height="308" rx="7" class="pf-s-card"/>
  <text x="322" y="32" text-anchor="middle" class="pf-s-tpurple">Step 2 · Orthonormalize</text>
  <text x="322" y="47" text-anchor="middle" class="pf-s-sub">strictly on unseen test cells</text>
  <!-- Narrow PC-space strips Z_A & Z_B -->
  <rect x="238" y="56" width="168" height="80" rx="4" class="pf-s-card"/>
  <text x="253" y="94" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px" transform="rotate(-90 253 94)">cells</text>
  <line x1="260" y1="71" x2="260" y2="115" class="pf-s-dash"/>
  <text x="296" y="67" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">max k</text>
  <rect x="279" y="71" width="34" height="44" rx="3" class="pf-s-amber"/>
  <text x="296" y="97" text-anchor="middle" class="pf-s-tamber" style="font-size:10px">Z_A</text>
  <text x="364" y="67" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">max k</text>
  <rect x="347" y="71" width="34" height="44" rx="3" class="pf-s-green"/>
  <text x="364" y="97" text-anchor="middle" class="pf-s-tgreen" style="font-size:10px">Z_B</text>
  <text x="322" y="129" text-anchor="middle" class="pf-s-sub" style="font-size:9px">center + remove QC splines</text>
  <line x1="322" y1="136" x2="322" y2="156" class="pf-s-line" marker-end="url(#arr-rs2)"/>
  <text x="328" y="150" class="pf-s-sub" style="font-size:8.5px">one QR per half</text>
  <rect x="238" y="160" width="168" height="72" rx="4" class="pf-s-purple"/>
  <text x="322" y="179" text-anchor="middle" class="pf-s-label">Orthonormal bases</text>
  <text x="322" y="197" text-anchor="middle" class="pf-s-label"><tspan class="pf-s-tamber">Q_A</tspan>  and  <tspan class="pf-s-tgreen">Q_B</tspan></text>
  <text x="322" y="213" text-anchor="middle" class="pf-s-sub">pooled or within library</text>
  <text x="322" y="226" text-anchor="middle" class="pf-s-sub">computed once for all k</text>
  <rect x="238" y="244" width="168" height="62" rx="4" class="pf-s-card"/>
  <text x="322" y="263" text-anchor="middle" class="pf-s-label">Prefix property</text>
  <text x="322" y="279" text-anchor="middle" class="pf-s-sub">first k columns span the</text>
  <text x="322" y="294" text-anchor="middle" class="pf-s-sub">exact rank-k subspace</text>
  <!-- Arrow Step 1 -> Step 2 (drawn after cards so arrowhead stays on top) -->
  <polyline points="192,172 218,172 218,96 235,96" fill="none" class="pf-s-link pf-s-line" marker-end="url(#arr-rs2)"/>
  <text x="210" y="134" text-anchor="middle" class="pf-s-link pf-s-sub" style="font-size:8.5px" transform="rotate(-90 210 134)">Z_A, Z_B</text>
</svg>
<div class="pf-sch-break" style="--pf-from: 74.7%; --pf-to: 28.8%; --pf-up: 2.78cqw; --pf-down: 3.08cqw"><span class="pf-sch-head"></span></div>
<svg class="pf-sch-row-start" viewBox="431 0 223 332" style="flex-grow: 223; --pf-b: 57.31%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 3: Prefix CCA & Shuffled-cell null -->
  <rect x="442" y="12" width="202" height="308" rx="7" class="pf-s-card"/>
  <text x="543" y="32" text-anchor="middle" class="pf-s-tamber">Step 3 · Prefix CCA &amp; null</text>
  <text x="543" y="47" text-anchor="middle" class="pf-s-sub">test every candidate rank k</text>
  <!-- Nested k x k subblock illustration -->
  <rect x="454" y="56" width="178" height="114" rx="4" class="pf-s-card"/>
  <text x="543" y="73" text-anchor="middle" class="pf-s-label">Cross-product <tspan class="pf-s-tamber">Q_Aᵀ</tspan><tspan class="pf-s-tgreen">Q_B</tspan></text>
  <rect x="466" y="83" width="54" height="54" rx="2" class="pf-s-blue" fill-opacity="0.35"/>
  <rect x="466" y="83" width="38" height="38" rx="2" class="pf-s-amber" fill-opacity="0.55"/>
  <rect x="466" y="83" width="22" height="22" rx="2" class="pf-s-green" fill-opacity="0.75"/>
  <text x="477" y="97" text-anchor="middle" class="pf-s-sub" style="font-size:9px">k₁</text>
  <text x="496" y="114" text-anchor="middle" class="pf-s-sub" style="font-size:9px">k₂</text>
  <text x="513" y="132" text-anchor="middle" class="pf-s-sub" style="font-size:9px">k₃</text>
  <text x="577" y="99" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">k × k SVD gives</text>
  <text x="577" y="115" text-anchor="middle" class="pf-s-label" style="font-size:10px">canonical r:</text>
  <text x="577" y="131" text-anchor="middle" class="pf-s-label" style="font-size:10px">ρ₁ ≥ … ≥ ρ_k</text>
  <text x="543" y="157" text-anchor="middle" class="pf-s-sub" style="font-size:9px">every rank k scored for free</text>
  <line x1="543" y1="170" x2="543" y2="192" class="pf-s-line" marker-end="url(#arr-rs2)"/>
  <text x="549" y="185" class="pf-s-sub" style="font-size:8.5px">compare to null</text>
  <rect x="454" y="196" width="178" height="110" rx="4" class="pf-s-red"/>
  <text x="543" y="215" text-anchor="middle" class="pf-s-tred">Permutation null (×20)</text>
  <text x="543" y="232" text-anchor="middle" class="pf-s-sub">shuffle rows of <tspan class="pf-s-tgreen">Q_B</tspan></text>
  <text x="543" y="247" text-anchor="middle" class="pf-s-sub">(keep QC splines removed)</text>
  <text x="543" y="264" text-anchor="middle" class="pf-s-sub">null ceiling τ_k = max null ρ₁</text>
  <text x="543" y="282" text-anchor="middle" class="pf-s-label">m(k) = #{ ρ_j &gt; τ_k }</text>
  <text x="543" y="298" text-anchor="middle" class="pf-s-sub" style="font-size:9px">single-gene spikes vanish</text>
  <!-- Arrow Step 2 -> Step 3 (drawn after cards) -->
  <line x1="420" y1="166" x2="438" y2="166" class="pf-s-link pf-s-line" marker-end="url(#arr-rs2)"/>
</svg>
<svg viewBox="654 0 166 332" style="flex-grow: 166; --pf-b: 42.66%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 4: Plateau -> r* -->
  <rect x="664" y="12" width="148" height="308" rx="7" class="pf-s-card"/>
  <text x="738" y="32" text-anchor="middle" class="pf-s-tgreen">Step 4 · Plateau</text>
  <text x="738" y="47" text-anchor="middle" class="pf-s-sub">mean m̄(k) across folds</text>
  <!-- Mini plateau plot -->
  <line x1="688" y1="188" x2="798" y2="188" class="pf-s-line"/>
  <line x1="688" y1="188" x2="688" y2="70" class="pf-s-line"/>
  <text x="743" y="205" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">candidate rank k</text>
  <text x="676" y="129" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px" transform="rotate(-90 676 129)">reproducible m̄(k)</text>
  <!-- Diagonal y=x dashed -->
  <line x1="688" y1="188" x2="764" y2="74" class="pf-s-dash"/>
  <text x="748" y="84" class="pf-s-sub" style="font-size:9px">m = k</text>
  <!-- Horizontal plateau line -->
  <line x1="688" y1="112" x2="796" y2="112" class="pf-s-dash"/>
  <!-- Curve points -->
  <polyline points="698,174 714,152 730,130 748,113 770,111 792,112" fill="none" stroke="var(--pf-sch-blue-stroke)" stroke-width="2.2"/>
  <circle cx="698" cy="174" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="714" cy="152" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="730" cy="130" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="748" cy="113" r="5" fill="var(--pf-sch-green-stroke)" stroke="var(--pf-sch-card)" stroke-width="1.4"/>
  <circle cx="770" cy="111" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="792" cy="112" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <line x1="748" y1="113" x2="748" y2="188" class="pf-s-dash"/>
  <text x="748" y="106" text-anchor="middle" class="pf-s-tgreen" style="font-size:9px">plateau</text>
  <rect x="675" y="220" width="126" height="86" rx="4" class="pf-s-green"/>
  <text x="738" y="239" text-anchor="middle" class="pf-s-tgreen">selected_rank (r*)</text>
  <text x="738" y="255" text-anchor="middle" class="pf-s-sub">stops at gain &lt; 1.0</text>
  <text x="738" y="270" text-anchor="middle" class="pf-s-label">r* = ⌊m̄(k_i)⌋</text>
  <text x="738" y="285" text-anchor="middle" class="pf-s-sub">fit full-cohort PCA</text>
  <text x="738" y="299" text-anchor="middle" class="pf-s-sub">+ gICA at r*</text>
  <!-- Arrow Step 3 -> Step 4 (drawn after cards) -->
  <line x1="644" y1="166" x2="660" y2="166" class="pf-s-link pf-s-line" marker-end="url(#arr-rs2)"/>
</svg>
</div>
<figcaption><strong>Prefix-CCA PCA rank estimation (<code>tl.rank_scan</code> / <code>tl.joint_rank_scan</code>).</strong> Each CV fold fits only one PCA at <code>max(candidates)</code> and one QR per feature half; nested <em>k</em> × <em>k</em> subblocks evaluate every candidate rank against a QC-preserving permutation null.</figcaption>
</figure>
```

### Algorithm details

Both {func}`~programfinder.tl.rank_scan` (unimodal) and
{func}`~programfinder.tl.joint_rank_scan` (paired RNA + ATAC) share the same
cross-validated prefix-CCA engine:

1. **Stratified cell cross-validation (`n_folds=2` default):** Partition cells
   into $F$ folds, stratified by `library_key` (or `sample_key`) when given.
2. **Training-fold fit:** Refit the residual model(s) from scratch on training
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

## 2. ICA-level rank screening (`tl.rank_screen` & `tl.joint_rank_screen`)

When you want to evaluate candidate ranks directly at the **ICA** level,
{func}`~programfinder.tl.rank_screen` provides two complementary criteria for
single modalities (`method="glm"`, `method="cross_split"`, or `method="both"`),
while {func}`~programfinder.tl.joint_rank_screen` extends the held-out CV
feature-split GLM screen to paired multi-modal cohorts (e.g. RNA + ATAC with
Modality-Balanced JADE). Tabulate with
{func}`~programfinder.get.rank_screen_table` /
{func}`~programfinder.get.screen_table` (or
{func}`~programfinder.get.joint_rank_screen_table` /
{func}`~programfinder.get.joint_screen_table`) and plot with
{func}`~programfinder.pl.rank_screen` /
{func}`~programfinder.pl.joint_rank_screen`.

### Feature-split CV GLM-hit plateau (`method="glm"`)

`method="glm"` uses the same strictly leak-free **held-out cell CV + disjoint
feature-half** engine as {func}`~programfinder.tl.feature_split_glm`. To stay
fast across many candidate ranks, the expensive PCA and held-out projection
steps are computed **only once** at the largest candidate rank and reused across
all smaller ranks—so it runs cleanly on **both NB RNA and Bernoulli ATAC** while
keeping **100% UMI / fragment depth**:

```{raw} html
<figure class="pf-schematic pf-sch-4">
<div class="pf-sch-panels" role="img" aria-label="Step-by-step schematic of held-out CV feature-split GLM rank screening">
<svg viewBox="0 0 213 332" style="flex-grow: 213; --pf-b: 48.50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <marker id="arr-fsrs" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>
  <!-- Step 1: 2D Cell (row) & Feature (column) split + precompute once -->
  <rect x="8" y="12" width="194" height="308" rx="7" class="pf-s-card"/>
  <text x="105" y="32" text-anchor="middle" class="pf-s-tblue">Step 1 · Split &amp; compute once</text>
  <!-- Explicit matrix axis annotations: features (columns) and cells (rows) -->
  <text x="113" y="47" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">features (columns)</text>
  <line x1="34" y1="51" x2="192" y2="51" class="pf-s-dash"/>
  <text x="19" y="133" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px" transform="rotate(-90 19 133)">cells (rows)</text>
  <line x1="28" y1="56" x2="28" y2="210" class="pf-s-dash"/>
  <!-- Top half of 2D matrix: Train cells (50%), ALL 100% of features -->
  <rect x="34" y="56" width="158" height="70" rx="4" class="pf-s-blue"/>
  <text x="113" y="76" text-anchor="middle" class="pf-s-tblue">Train cells (50%)</text>
  <text x="113" y="93" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">all 100% of features</text>
  <text x="113" y="110" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">residual model + 1 PCA (max r)</text>
  <!-- Bottom half of 2D matrix: Test cells (other 50%), split column-wise into Features A & B -->
  <rect x="34" y="132" width="158" height="78" rx="4" class="pf-s-card"/>
  <text x="113" y="147" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">Test cells (other 50%)</text>
  <rect x="39" y="155" width="72" height="49" rx="3" class="pf-s-amber"/>
  <text x="75" y="171" text-anchor="middle" class="pf-s-tamber" style="font-size:10.5px">Features A</text>
  <text x="75" y="185" text-anchor="middle" class="pf-s-sub" style="font-size:9px">(50% cols)</text>
  <text x="75" y="198" text-anchor="middle" class="pf-s-sub" style="font-size:9px">→ scores A</text>
  <rect x="115" y="155" width="72" height="49" rx="3" class="pf-s-green"/>
  <text x="151" y="171" text-anchor="middle" class="pf-s-tgreen" style="font-size:10.5px">Features B</text>
  <text x="151" y="185" text-anchor="middle" class="pf-s-sub" style="font-size:9px">(50% cols)</text>
  <text x="151" y="198" text-anchor="middle" class="pf-s-sub" style="font-size:9px">→ scores B</text>
  <text x="105" y="232" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">projected via frozen train model &amp; PCs</text>
  <text x="105" y="252" text-anchor="middle" class="pf-s-sub">RNA: random 50/50 genes</text>
  <text x="105" y="268" text-anchor="middle" class="pf-s-sub">ATAC: 1 Mb alt. blocks</text>
  <text x="105" y="294" text-anchor="middle" class="pf-s-sub">Fold 2 swaps Train ↔ Test</text>
</svg>
<svg viewBox="213 0 226 332" style="flex-grow: 226; --pf-b: 51.47%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 2: Per-rank gICA & projection onto held-out feature halves -->
  <rect x="224" y="12" width="204" height="308" rx="7" class="pf-s-card"/>
  <text x="326" y="32" text-anchor="middle" class="pf-s-tpurple">Step 2 · Sweep rank r</text>
  <text x="326" y="47" text-anchor="middle" class="pf-s-sub">for each r in ranks</text>
  <rect x="236" y="56" width="180" height="56" rx="4" class="pf-s-purple"/>
  <text x="326" y="74" text-anchor="middle" class="pf-s-label">JADE ICA on train PCs 1…r</text>
  <text x="326" y="89" text-anchor="middle" class="pf-s-sub">fitted on train cells only</text>
  <text x="326" y="103" text-anchor="middle" class="pf-s-sub">align IC order on train cells</text>
  <line x1="314" y1="112" x2="314" y2="133" class="pf-s-line" marker-end="url(#arr-fsrs)"/>
  <text x="319" y="126" class="pf-s-sub" style="font-size:8.5px">project via frozen ICA</text>
  <rect x="236" y="136" width="154" height="78" rx="4" class="pf-s-card"/>
  <text x="251" y="173" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px" transform="rotate(-90 251 173)">cells</text>
  <line x1="258" y1="151" x2="258" y2="195" class="pf-s-dash"/>
  <text x="287" y="147" text-anchor="middle" class="pf-s-sub" style="font-size:9px">r</text>
  <rect x="270" y="151" width="34" height="44" rx="3" class="pf-s-amber"/>
  <text x="287" y="177" text-anchor="middle" class="pf-s-tamber" style="font-size:9.5px">act_A</text>
  <text x="349" y="147" text-anchor="middle" class="pf-s-sub" style="font-size:9px">r</text>
  <rect x="332" y="151" width="34" height="44" rx="3" class="pf-s-green"/>
  <text x="349" y="177" text-anchor="middle" class="pf-s-tgreen" style="font-size:9.5px">act_B</text>
  <text x="313" y="208" text-anchor="middle" class="pf-s-sub" style="font-size:9px">half agreement: r_ab</text>
  <!-- Two explicit arrows Step 1 -> Step 2 (drawn after cards so arrowheads stay on top) -->
  <line x1="192" y1="84" x2="233" y2="84" class="pf-s-link pf-s-line" marker-end="url(#arr-fsrs)"/>
  <text x="213" y="78" text-anchor="middle" class="pf-s-link pf-s-sub" style="font-size:8.5px">train PCs</text>
  <line x1="192" y1="172" x2="233" y2="172" class="pf-s-link pf-s-line" marker-end="url(#arr-fsrs)"/>
  <text x="213" y="166" text-anchor="middle" class="pf-s-link pf-s-sub" style="font-size:8.5px">scores A,B</text>
  <!-- Straight vertical arrow from training JADE ICA down open right lane to Candidate target features -->
  <line x1="406" y1="112" x2="406" y2="227" class="pf-s-line" marker-end="url(#arr-fsrs)"/>
  <text x="414" y="172" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px" transform="rotate(-90 414 172)">train loadings</text>
  <rect x="236" y="230" width="180" height="76" rx="4" class="pf-s-card"/>
  <text x="326" y="249" text-anchor="middle" class="pf-s-label">Candidate target features</text>
  <text x="326" y="265" text-anchor="middle" class="pf-s-sub">top ±100 loaded per IC</text>
  <text x="326" y="280" text-anchor="middle" class="pf-s-sub">selected on train loadings only</text>
  <text x="326" y="295" text-anchor="middle" class="pf-s-sub">(or all features genome-wide)</text>
</svg>
<div class="pf-sch-break" style="--pf-from: 74.3%; --pf-to: 27.6%; --pf-up: 2.73cqw; --pf-down: 3.15cqw"><span class="pf-sch-head"></span></div>
<svg class="pf-sch-row-start" viewBox="439 0 210 332" style="flex-grow: 210; --pf-b: 55.10%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Arrow Step 2 -> Step 3 -->
  <line x1="428" y1="166" x2="446" y2="166" class="pf-s-link pf-s-line" marker-end="url(#arr-fsrs)"/>
  <!-- Step 3: Opposite-half joint GLM + combine folds -->
  <rect x="450" y="12" width="188" height="308" rx="7" class="pf-s-card"/>
  <text x="544" y="32" text-anchor="middle" class="pf-s-tamber">Step 3 · Held-out GLM</text>
  <text x="544" y="47" text-anchor="middle" class="pf-s-sub">strictly on unseen test cells</text>
  <!-- Narrow IC-space strips matching Step 2 (amber act_A, green act_B) -->
  <text x="500" y="57" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">r</text>
  <rect x="483" y="61" width="34" height="40" rx="3" class="pf-s-amber"/>
  <text x="500" y="85" text-anchor="middle" class="pf-s-tamber" style="font-size:9.5px">act_A</text>
  <text x="588" y="57" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">r</text>
  <rect x="571" y="61" width="34" height="40" rx="3" class="pf-s-green"/>
  <text x="588" y="85" text-anchor="middle" class="pf-s-tgreen" style="font-size:9.5px">act_B</text>
  <!-- Cross arrows -->
  <line x1="510" y1="101" x2="578" y2="128" class="pf-s-line" marker-end="url(#arr-fsrs)"/>
  <line x1="578" y1="101" x2="510" y2="128" class="pf-s-line" marker-end="url(#arr-fsrs)"/>
  <rect x="458" y="132" width="84" height="40" rx="4" class="pf-s-card"/>
  <text x="500" y="149" text-anchor="middle" class="pf-s-tamber" style="font-size:10px">Features A</text>
  <text x="500" y="164" text-anchor="middle" class="pf-s-sub" style="font-size:9px"><tspan class="pf-s-tamber" style="font-size:9px">counts_A</tspan> ~ <tspan class="pf-s-tgreen" style="font-size:9px">act_B</tspan></text>
  <rect x="546" y="132" width="84" height="40" rx="4" class="pf-s-card"/>
  <text x="588" y="149" text-anchor="middle" class="pf-s-tgreen" style="font-size:10px">Features B</text>
  <text x="588" y="164" text-anchor="middle" class="pf-s-sub" style="font-size:9px"><tspan class="pf-s-tgreen" style="font-size:9px">counts_B</tspan> ~ <tspan class="pf-s-tamber" style="font-size:9px">act_A</tspan></text>
  <text x="544" y="191" text-anchor="middle" class="pf-s-sub">RNA: Neg. Binomial GLM</text>
  <text x="544" y="206" text-anchor="middle" class="pf-s-sub">ATAC: Binomial (cloglog)</text>
  <line x1="544" y1="213" x2="544" y2="228" class="pf-s-line" marker-end="url(#arr-fsrs)"/>
  <rect x="462" y="232" width="164" height="74" rx="4" class="pf-s-red"/>
  <text x="544" y="250" text-anchor="middle" class="pf-s-tred">Combine CV folds + FDR</text>
  <text x="544" y="266" text-anchor="middle" class="pf-s-sub">merge fold β &amp; SE (all cells)</text>
  <text x="544" y="281" text-anchor="middle" class="pf-s-sub">adjust FDR across genome</text>
  <text x="544" y="296" text-anchor="middle" class="pf-s-sub">optional shuffled-IC control</text>
</svg>
<svg viewBox="649 0 171 332" style="flex-grow: 171; --pf-b: 44.87%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Arrow Step 3 -> Step 4 -->
  <line x1="638" y1="166" x2="656" y2="166" class="pf-s-link pf-s-line" marker-end="url(#arr-fsrs)"/>
  <!-- Step 4: Plateau curve -->
  <rect x="660" y="12" width="152" height="308" rx="7" class="pf-s-card"/>
  <text x="736" y="32" text-anchor="middle" class="pf-s-tgreen">Step 4 · Plateau</text>
  <text x="736" y="47" text-anchor="middle" class="pf-s-sub">ICs with ≥ min_hits</text>
  <!-- Mini plateau plot -->
  <line x1="684" y1="188" x2="798" y2="188" class="pf-s-line"/>
  <line x1="684" y1="188" x2="684" y2="70" class="pf-s-line"/>
  <text x="741" y="205" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">candidate rank r</text>
  <text x="673" y="129" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px" transform="rotate(-90 673 129)">passing ICs</text>
  <!-- y = r dashed -->
  <line x1="684" y1="188" x2="762" y2="74" class="pf-s-dash"/>
  <text x="746" y="84" class="pf-s-sub" style="font-size:9px">y = r</text>
  <!-- Plateau horizontal line -->
  <line x1="684" y1="106" x2="796" y2="106" class="pf-s-dash"/>
  <!-- Shuffled null floor -->
  <line x1="684" y1="181" x2="796" y2="181" stroke="var(--pf-sch-red-stroke)" stroke-width="1.2" stroke-dasharray="3 2"/>
  <text x="795" y="177" text-anchor="end" class="pf-s-tred" style="font-size:8.5px">shuffled</text>
  <!-- Curve points -->
  <polyline points="694,173 710,150 726,128 742,115 758,115 774,106 790,109" fill="none" stroke="var(--pf-sch-blue-stroke)" stroke-width="2.2"/>
  <circle cx="694" cy="173" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="710" cy="150" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="726" cy="128" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="742" cy="115" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="758" cy="115" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <circle cx="774" cy="106" r="5" fill="var(--pf-sch-green-stroke)" stroke="var(--pf-sch-card)" stroke-width="1.4"/>
  <circle cx="790" cy="109" r="3" fill="var(--pf-sch-blue-stroke)"/>
  <line x1="774" y1="106" x2="774" y2="188" class="pf-s-dash"/>
  <text x="774" y="100" text-anchor="middle" class="pf-s-tgreen" style="font-size:9.5px">peak</text>
  <rect x="671" y="220" width="130" height="86" rx="4" class="pf-s-green"/>
  <text x="736" y="239" text-anchor="middle" class="pf-s-tgreen">plateau_rank</text>
  <text x="736" y="255" text-anchor="middle" class="pf-s-sub">gives ICA unmixing</text>
  <text x="736" y="269" text-anchor="middle" class="pf-s-sub">slack; filter noise via</text>
  <text x="736" y="284" text-anchor="middle" class="pf-s-label">feature_split_glm</text>
  <text x="736" y="298" text-anchor="middle" class="pf-s-sub">on the final fit</text>
</svg>
</div>
<figcaption><strong>Held-out CV feature-split GLM rank screening (<code>tl.rank_screen(..., method="glm")</code> / <code>tl.joint_rank_screen</code>).</strong> Training PCAs and held-out feature-half projections are computed only once at the largest candidate rank and reused for every smaller rank <em>r</em>. Opposite-half <code>cuglm</code> Wald tests are combined across CV folds by precision-weighted (inverse-variance) meta-analysis so all <em>N</em> cells contribute without leakage.</figcaption>
</figure>
```

1. **Compute PCA & feature-half projections once (at $\max(\text{ranks})$):**
   Partition cells into `cv_folds` stratified folds (default `2`). On each
   training fold, fit an independent residual model (depth-adjusted NB or
   Bernoulli baseline via `pp.residual_null`) and centred Block Krylov PCA
   once up to $\max(\text{ranks})$, freeze the training residual model and PCA loadings,
   and project the held-out cells once through two disjoint feature halves
   (random 50/50 genes for NB RNA; 1 Mb alternating genomic blocks for
   Bernoulli ATAC). These cached held-out PC projections are reused across
   every candidate rank without re-touching the raw count matrix.
2. **Per-rank gICA & fast opposite-half activities:** At every candidate rank
   $r$, run feature-space JADE ICA on the first $r$ training PCs (aligned to
   the full-data IC order on training cells only, recording `glm_cv_train_r`).
   Because ICA is a linear rotation of the PCs, applying that $r \times r$
   rotation directly to the cached held-out PC projections recovers each IC's
   half-$A$ and half-$B$ activities instantaneously (also recording split
   reliability `glm_r_ab`).
3. **Held-out opposite-half GLM & fold combination:** On each held-out fold,
   test half-$B$ features against half-$A$ IC activities (and vice versa) using
   joint `cuglm` Wald GLMs (`nb` with `glmgampoi` dispersion for RNA;
   `binomial` with `cloglog` link for ATAC; `scope="top_union"` tests the top
   $\pm 100$ loaded candidate features per IC with conservative genome-wide BH).
   Combine per-fold effect sizes and standard errors across folds via
   precision-weighted (inverse-variance) meta-analysis so all $N$ cells
   contribute, and count how many ICs reach `>= min_hits` (default `5`)
   significant features (`alpha=0.05`). Pass `null=True` to include a matched
   within-sample shuffled-IC negative control (`null_max_glm_hits`) at every
   rank.

Real programs retain dozens to thousands of held-out genes/peaks across the
cell and feature splits, while noise ICs and 1-gene overdispersion spikes
collapse to 0 hits, producing a clean plateau in `n_glm_pass`.

### Cell-split cross-projection ICA (`method="cross_split"`)

As a single-modality, dependency-free complement (working identically on NB RNA
and Bernoulli ATAC `AnnData` matrices without requiring `cuglm`),
`method="cross_split"` tests whether each IC's **entire pipeline** (residual
model → PCA → gICA) reproduces across disjoint 50/50 cell partitions:

```{raw} html
<figure class="pf-schematic pf-sch-4">
<div class="pf-sch-panels" role="img" aria-label="Step-by-step schematic of cell-split cross-projection ICA rank screening">
<svg viewBox="0 0 213 332" style="flex-grow: 213; --pf-b: 48.50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <marker id="arr-csica" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>
  <!-- Step 1: 2D Cell (row) split + compute PCAs once -->
  <rect x="8" y="12" width="194" height="308" rx="7" class="pf-s-card"/>
  <text x="105" y="32" text-anchor="middle" class="pf-s-tpurple">Step 1 · Split &amp; compute once</text>
  <!-- Explicit matrix axis annotations -->
  <text x="113" y="47" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">features (columns)</text>
  <line x1="34" y1="51" x2="192" y2="51" class="pf-s-dash"/>
  <text x="19" y="133" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px" transform="rotate(-90 19 133)">cells (rows)</text>
  <line x1="28" y1="56" x2="28" y2="210" class="pf-s-dash"/>
  <!-- Top half: Cell half A (50%), all 100% of features -->
  <rect x="34" y="56" width="158" height="72" rx="4" class="pf-s-purple"/>
  <text x="113" y="76" text-anchor="middle" class="pf-s-tpurple">Cell half A (50%)</text>
  <text x="113" y="93" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">all 100% of features</text>
  <text x="113" y="111" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">residual model + 1 PCA (max r)</text>
  <!-- Bottom half: Cell half B (50%), all 100% of features -->
  <rect x="34" y="136" width="158" height="72" rx="4" class="pf-s-green"/>
  <text x="113" y="156" text-anchor="middle" class="pf-s-tgreen">Cell half B (50%)</text>
  <text x="113" y="173" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">all 100% of features</text>
  <text x="113" y="191" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">residual model + 1 PCA (max r)</text>
  <text x="105" y="232" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">zero info shared between A &amp; B</text>
  <text x="105" y="252" text-anchor="middle" class="pf-s-sub">cross-project PCs once (A ↔ B)</text>
  <text x="105" y="272" text-anchor="middle" class="pf-s-sub">RNA &amp; ATAC • no cuglm</text>
  <text x="105" y="294" text-anchor="middle" class="pf-s-sub">repeat n_splits random halves</text>
</svg>
<svg viewBox="213 0 226 332" style="flex-grow: 226; --pf-b: 51.47%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 2: Independent per-rank JADE ICA on A & B -->
  <rect x="224" y="12" width="204" height="308" rx="7" class="pf-s-card"/>
  <text x="326" y="32" text-anchor="middle" class="pf-s-tblue">Step 2 · Sweep rank r</text>
  <text x="326" y="47" text-anchor="middle" class="pf-s-sub">for each r in ranks</text>
  <rect x="236" y="56" width="180" height="72" rx="4" class="pf-s-purple"/>
  <text x="326" y="76" text-anchor="middle" class="pf-s-tpurple">JADE ICA on half-A PCs 1…r</text>
  <text x="326" y="93" text-anchor="middle" class="pf-s-sub">fitted on half-A cells only</text>
  <text x="326" y="110" text-anchor="middle" class="pf-s-label" style="font-size:10px">→ filters F_A, activities act_A</text>
  <rect x="236" y="136" width="180" height="72" rx="4" class="pf-s-green"/>
  <text x="326" y="156" text-anchor="middle" class="pf-s-tgreen">JADE ICA on half-B PCs 1…r</text>
  <text x="326" y="173" text-anchor="middle" class="pf-s-sub">fitted on half-B cells only</text>
  <text x="326" y="190" text-anchor="middle" class="pf-s-label" style="font-size:10px">→ filters F_B, activities act_B</text>
  <!-- Narrow vertical IC activity strips -->
  <rect x="236" y="222" width="180" height="84" rx="4" class="pf-s-card"/>
  <text x="251" y="261" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px" transform="rotate(-90 251 261)">cells</text>
  <line x1="258" y1="239" x2="258" y2="283" class="pf-s-dash"/>
  <text x="297" y="235" text-anchor="middle" class="pf-s-sub" style="font-size:9px">r</text>
  <rect x="280" y="239" width="34" height="44" rx="3" class="pf-s-purple"/>
  <text x="297" y="265" text-anchor="middle" class="pf-s-tpurple" style="font-size:9.5px">act_A</text>
  <text x="369" y="235" text-anchor="middle" class="pf-s-sub" style="font-size:9px">r</text>
  <rect x="352" y="239" width="34" height="44" rx="3" class="pf-s-green"/>
  <text x="369" y="265" text-anchor="middle" class="pf-s-tgreen" style="font-size:9.5px">act_B</text>
  <text x="326" y="297" text-anchor="middle" class="pf-s-sub" style="font-size:9px">independent r-IC spaces</text>
  <!-- Two explicit arrows Step 1 -> Step 2 (drawn after cards so arrowheads stay on top) -->
  <line x1="192" y1="92" x2="233" y2="92" class="pf-s-link pf-s-line" marker-end="url(#arr-csica)"/>
  <text x="213" y="86" text-anchor="middle" class="pf-s-link pf-s-sub" style="font-size:8.5px">PCs A</text>
  <line x1="192" y1="172" x2="233" y2="172" class="pf-s-link pf-s-line" marker-end="url(#arr-csica)"/>
  <text x="213" y="166" text-anchor="middle" class="pf-s-link pf-s-sub" style="font-size:8.5px">PCs B</text>
</svg>
<div class="pf-sch-break" style="--pf-from: 74.3%; --pf-to: 28.3%; --pf-up: 2.73cqw; --pf-down: 3.15cqw"><span class="pf-sch-head"></span></div>
<svg class="pf-sch-row-start" viewBox="439 0 215 332" style="flex-grow: 215; --pf-b: 56.42%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 3: Cross-project & Hungarian match -->
  <rect x="450" y="12" width="194" height="308" rx="7" class="pf-s-card"/>
  <text x="547" y="32" text-anchor="middle" class="pf-s-tamber">Step 3 · Cross-project</text>
  <text x="547" y="47" text-anchor="middle" class="pf-s-sub">score each half with opposite ICA</text>
  <!-- Narrow filter strips -->
  <text x="502" y="57" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">r</text>
  <rect x="485" y="61" width="34" height="40" rx="3" class="pf-s-purple"/>
  <text x="502" y="85" text-anchor="middle" class="pf-s-tpurple" style="font-size:10px">F_A</text>
  <text x="592" y="57" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">r</text>
  <rect x="575" y="61" width="34" height="40" rx="3" class="pf-s-green"/>
  <text x="592" y="85" text-anchor="middle" class="pf-s-tgreen" style="font-size:10px">F_B</text>
  <!-- Crossed arrows -->
  <line x1="512" y1="101" x2="582" y2="128" class="pf-s-line" marker-end="url(#arr-csica)"/>
  <line x1="582" y1="101" x2="512" y2="128" class="pf-s-line" marker-end="url(#arr-csica)"/>
  <rect x="458" y="132" width="86" height="44" rx="4" class="pf-s-card"/>
  <text x="501" y="149" text-anchor="middle" class="pf-s-tpurple" style="font-size:10px">Half-A cells</text>
  <text x="501" y="166" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px"><tspan class="pf-s-tgreen" style="font-size:8.5px">via F_B</tspan> vs <tspan class="pf-s-tpurple" style="font-size:8.5px">act_A</tspan></text>
  <rect x="550" y="132" width="86" height="44" rx="4" class="pf-s-card"/>
  <text x="593" y="149" text-anchor="middle" class="pf-s-tgreen" style="font-size:10px">Half-B cells</text>
  <text x="593" y="166" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px"><tspan class="pf-s-tpurple" style="font-size:8.5px">via F_A</tspan> vs <tspan class="pf-s-tgreen" style="font-size:8.5px">act_B</tspan></text>
  <text x="547" y="197" text-anchor="middle" class="pf-s-sub">correlate in both directions</text>
  <line x1="547" y1="204" x2="547" y2="224" class="pf-s-line" marker-end="url(#arr-csica)"/>
  <rect x="462" y="228" width="170" height="78" rx="4" class="pf-s-amber"/>
  <text x="547" y="247" text-anchor="middle" class="pf-s-tamber">1-to-1 Hungarian match</text>
  <text x="547" y="263" text-anchor="middle" class="pf-s-sub">pair A &amp; B ICs by average |r|:</text>
  <text x="547" y="279" text-anchor="middle" class="pf-s-label" style="font-size:10px">r_sym = ½(|r_A| + |r_B|)</text>
  <text x="547" y="296" text-anchor="middle" class="pf-s-sub" style="font-size:9px">true ≥ 0.30 • noise ≈ 0.10</text>
  <!-- Arrow Step 2 -> Step 3 (drawn after cards) -->
  <line x1="428" y1="166" x2="446" y2="166" class="pf-s-link pf-s-line" marker-end="url(#arr-csica)"/>
</svg>
<svg viewBox="654 0 166 332" style="flex-grow: 166; --pf-b: 43.55%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 4: Reproducibility plateau -->
  <rect x="664" y="12" width="148" height="308" rx="7" class="pf-s-card"/>
  <text x="738" y="32" text-anchor="middle" class="pf-s-tgreen">Step 4 · Plateau</text>
  <text x="738" y="47" text-anchor="middle" class="pf-s-sub">mean ± SD across splits</text>
  <line x1="688" y1="188" x2="798" y2="188" class="pf-s-line"/>
  <line x1="688" y1="188" x2="688" y2="70" class="pf-s-line"/>
  <text x="743" y="205" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">candidate rank r</text>
  <text x="676" y="129" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px" transform="rotate(-90 676 129)">matched ICs</text>
  <line x1="688" y1="188" x2="764" y2="74" class="pf-s-dash"/>
  <text x="748" y="84" class="pf-s-sub" style="font-size:9px">y = r</text>
  <line x1="688" y1="108" x2="796" y2="108" class="pf-s-dash"/>
  <!-- Shaded SD band -->
  <polygon points="698,176 716,154 734,132 752,118 774,113 792,113 792,103 774,103 752,108 734,122 716,144 698,168" fill="var(--pf-sch-green-fill)" opacity="0.8"/>
  <polyline points="698,172 716,149 734,127 752,113 774,108 792,108" fill="none" stroke="var(--pf-sch-green-stroke)" stroke-width="2.2"/>
  <circle cx="698" cy="172" r="3" fill="var(--pf-sch-green-stroke)"/>
  <circle cx="716" cy="149" r="3" fill="var(--pf-sch-green-stroke)"/>
  <circle cx="734" cy="127" r="3" fill="var(--pf-sch-green-stroke)"/>
  <circle cx="752" cy="113" r="3" fill="var(--pf-sch-green-stroke)"/>
  <circle cx="774" cy="108" r="5" fill="var(--pf-sch-green-stroke)" stroke="var(--pf-sch-card)" stroke-width="1.4"/>
  <circle cx="792" cy="108" r="3" fill="var(--pf-sch-green-stroke)"/>
  <line x1="774" y1="108" x2="774" y2="188" class="pf-s-dash"/>
  <text x="774" y="101" text-anchor="middle" class="pf-s-tgreen" style="font-size:9.5px">peak</text>
  <rect x="675" y="220" width="126" height="86" rx="4" class="pf-s-green"/>
  <text x="738" y="239" text-anchor="middle" class="pf-s-tgreen">plateau_rank</text>
  <text x="738" y="255" text-anchor="middle" class="pf-s-sub">reproducible pairs</text>
  <text x="738" y="270" text-anchor="middle" class="pf-s-label">r_sym ≥ min_r</text>
  <text x="738" y="285" text-anchor="middle" class="pf-s-sub">(default 0.30) across</text>
  <text x="738" y="299" text-anchor="middle" class="pf-s-sub">n_splits halves</text>
  <!-- Arrow Step 3 -> Step 4 (drawn after cards) -->
  <line x1="644" y1="166" x2="660" y2="166" class="pf-s-link pf-s-line" marker-end="url(#arr-csica)"/>
</svg>
</div>
<figcaption><strong>Cell-split cross-projection ICA rank screening (<code>tl.rank_screen(..., method="cross_split")</code>).</strong> Two completely independent pipelines are fitted on disjoint 50/50 cell halves (reusing one PCA per half across all candidate ranks), cross-projected onto the opposite half, and matched 1-to-1 by symmetrized correlation <em>r</em><sub>sym</sub>.</figcaption>
</figure>
```

1. Partition cells into disjoint halves $A$ and $B$ (`n_splits=3` repeats).
2. Fit independent residual models, centred randomized PCA (once at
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
