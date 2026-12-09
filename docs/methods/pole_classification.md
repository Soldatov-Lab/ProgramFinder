# Pole classification & orientation

ICA components are defined only up to sign, and even after
{func}`~programfinder.tl.feature_split_glm` confirms that a component carries
real held-out target genes or peaks, two practical questions remain:

1. **Which sign is the active pole?** (Needed to orient target exports without
   mutating stored embeddings.)
2. **What is the component's biological geometry?** Does it represent two
   opposing cell states (`two_tail_axis`), one active state that also represses
   an opposing module (`one_tail_repressed`), a pure single-tail activation
   module (`one_tail`), or an unsupported / donor-confounded axis
   (`unconfirmed` / `unassessable_sample`)?

{func}`~programfinder.tl.classify_poles` answers both questions strictly on CPU
without mutating `adata.obsm[f"X_{gica_key}"]` or
`adata.varm[f"{gica_key}_loadings"]`. It stores continuous cell-space and
feature-space statistics under `adata.uns[gica_key]["poles"]`, and
{func}`~programfinder.get.pole_table` converts them into view-time discrete
calls so thresholds can be tuned without refitting.

## Pipeline overview (`tl.classify_poles`)

```{raw} html
<figure class="pf-schematic pf-sch-4">
<div class="pf-sch-panels" role="img" aria-label="Four-step schematic of pole classification and orientation">
<svg viewBox="0 0 216 316" style="flex-grow: 216; --pf-b: 50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <marker id="arr-pc1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>
  <!-- Step 1: Cell-space tail reach & bootstrap orientation -->
  <rect x="11" y="12" width="194" height="292" rx="7" class="pf-s-card"/>
  <text x="108" y="32" text-anchor="middle" class="pf-s-tblue">Step 1 · Cell-space reach</text>
  <text x="108" y="47" text-anchor="middle" class="pf-s-sub">MAD-standardised activity z</text>
  <!-- Mini density schematic -->
  <rect x="23" y="56" width="170" height="104" rx="4" class="pf-s-card"/>
  <!-- Baseline & zero line -->
  <line x1="31" y1="142" x2="185" y2="142" class="pf-s-line"/>
  <line x1="87" y1="64" x2="87" y2="142" class="pf-s-dash"/>
  <!-- Dashed Gaussian N(0,1) reference -->
  <path d="M 49 142 Q 69 138 77 96 Q 87 62 97 96 Q 105 138 125 142" class="pf-s-dash"/>
  <!-- Skewed IC density with heavy + tail -->
  <path d="M 51 142 Q 70 136 78 94 Q 87 66 99 102 Q 115 126 147 134 Q 169 139 181 142 Z" class="pf-s-blue" style="opacity:0.55"/>
  <path d="M 51 142 Q 70 136 78 94 Q 87 66 99 102 Q 115 126 147 134 Q 169 139 181 142" style="fill:none;stroke:var(--pf-sch-blue-stroke);stroke-width:1.6"/>
  <!-- r_- and r_+ callout ticks -->
  <line x1="59" y1="138" x2="59" y2="148" style="stroke:var(--pf-sch-purple-stroke);stroke-width:1.6"/>
  <text x="59" y="156" text-anchor="middle" class="pf-s-tpurple" style="font-size:9px">r₋ (q₁)</text>
  <line x1="167" y1="138" x2="167" y2="148" style="stroke:var(--pf-sch-blue-stroke);stroke-width:1.6"/>
  <text x="167" y="156" text-anchor="middle" class="pf-s-tblue" style="font-size:9px">r₊ (q₉₉)</text>
  <text x="87" y="156" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">0</text>
  <text x="151" y="76" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">dashed: N(0,1)</text>
  <text x="151" y="88" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">(reach = 2.33)</text>
  <!-- Formulas -->
  <rect x="23" y="170" width="170" height="54" rx="4" class="pf-s-blue"/>
  <text x="108" y="187" text-anchor="middle" class="pf-s-tblue" style="font-size:10.5px">Symmetry ratio</text>
  <text x="108" y="203" text-anchor="middle" class="pf-s-label" style="font-size:10px">sym = min(r₊, r₋) / max(r₊, r₋)</text>
  <text x="108" y="217" text-anchor="middle" class="pf-s-sub" style="font-size:9px">bounded in [0, 1]</text>
  <rect x="23" y="234" width="170" height="58" rx="4" class="pf-s-card"/>
  <text x="108" y="251" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">Cell bootstrap (n = 200)</text>
  <text x="108" y="266" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">95% CI of (r₊ − r₋) vs 0</text>
  <text x="108" y="281" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">→ orientation ∈ {+1, 0, −1}</text>
</svg>
<svg viewBox="216 0 216 316" style="flex-grow: 216; --pf-b: 50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 2: Sample dominance & offset (optional) -->
  <rect x="227" y="12" width="194" height="292" rx="7" class="pf-s-card"/>
  <text x="324" y="32" text-anchor="middle" class="pf-s-tred">Step 2 · Sample dominance</text>
  <text x="324" y="47" text-anchor="middle" class="pf-s-sub">when sample_key has ≥ 2 donors</text>
  <!-- Shared vs donor-specific illustration -->
  <rect x="239" y="56" width="170" height="96" rx="4" class="pf-s-card"/>
  <text x="324" y="72" text-anchor="middle" class="pf-s-label" style="font-size:10px">Tail cells across donors</text>
  <!-- Row A: shared -->
  <text x="245" y="96" class="pf-s-tgreen" style="font-size:9px">Shared</text>
  <rect x="297" y="86" width="24" height="14" rx="2" class="pf-s-blue"/>
  <rect x="324" y="86" width="24" height="14" rx="2" class="pf-s-green"/>
  <rect x="351" y="86" width="24" height="14" rx="2" class="pf-s-amber"/>
  <rect x="378" y="86" width="24" height="14" rx="2" class="pf-s-purple"/>
  <text x="349" y="111" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">low bshare · shared tail</text>
  <!-- Row B: donor shift -->
  <text x="245" y="131" class="pf-s-tred" style="font-size:9px">1-donor</text>
  <rect x="297" y="121" width="105" height="14" rx="2" class="pf-s-red"/>
  <text x="349" y="146" text-anchor="middle" class="pf-s-sub" style="font-size:8.5px">high bshare (≥ 0.80)</text>
  <!-- Stored stats -->
  <rect x="239" y="164" width="170" height="58" rx="4" class="pf-s-red"/>
  <text x="324" y="181" text-anchor="middle" class="pf-s-tred" style="font-size:10px">between_sample_share (bₖ)</text>
  <text x="324" y="197" text-anchor="middle" class="pf-s-sub" style="font-size:9px">Var(donor means) / Var(total)</text>
  <text x="324" y="212" text-anchor="middle" class="pf-s-sub" style="font-size:9px">feeds FWL &amp; donor flag</text>
  <rect x="239" y="232" width="170" height="60" rx="4" class="pf-s-card"/>
  <text x="324" y="249" text-anchor="middle" class="pf-s-label" style="font-size:10px">top_sample_tail_share</text>
  <text x="324" y="264" text-anchor="middle" class="pf-s-sub" style="font-size:9px">top-1 donor share of tail cells</text>
  <text x="324" y="279" text-anchor="middle" class="pf-s-sub" style="font-size:9px">(o·z &gt; z_thresh, or |z| if o = 0)</text>
  <!-- Link arrow Step 1 -> Step 2 -->
  <line x1="205" y1="158" x2="224" y2="158" class="pf-s-link pf-s-line" marker-end="url(#arr-pc1)"/>
</svg>
<div class="pf-sch-break" style="--pf-from: 75%; --pf-to: 25%; --pf-up: 2.78cqw; --pf-down: 2.78cqw"><span class="pf-sch-head"></span></div>
<svg class="pf-sch-row-start" viewBox="432 0 216 316" style="flex-grow: 216; --pf-b: 50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 3: Per-pole within-sample GLM support -->
  <rect x="443" y="12" width="194" height="292" rx="7" class="pf-s-card"/>
  <text x="540" y="32" text-anchor="middle" class="pf-s-tpurple">Step 3 · GLM pole support</text>
  <text x="540" y="47" text-anchor="middle" class="pf-s-sub">unimodal or pooled RNA + ATAC</text>
  <!-- FWL rescaling box -->
  <rect x="455" y="56" width="170" height="58" rx="4" class="pf-s-purple"/>
  <text x="540" y="73" text-anchor="middle" class="pf-s-tpurple" style="font-size:10px">FWL within-sample rescale</text>
  <text x="540" y="90" text-anchor="middle" class="pf-s-label" style="font-size:10.5px">β_within = β · √(1 − bₖ)</text>
  <text x="540" y="105" text-anchor="middle" class="pf-s-sub" style="font-size:9px">1 within-sample SD scale</text>
  <line x1="540" y1="114" x2="540" y2="132" class="pf-s-line" marker-end="url(#arr-pc1)"/>
  <!-- Split + and - poles -->
  <rect x="455" y="136" width="81" height="80" rx="4" class="pf-s-green"/>
  <text x="495" y="153" text-anchor="middle" class="pf-s-tgreen" style="font-size:10px">+ pole</text>
  <text x="495" y="168" text-anchor="middle" class="pf-s-sub" style="font-size:8.8px">top m = 50</text>
  <text x="495" y="182" text-anchor="middle" class="pf-s-sub" style="font-size:8.8px">L &gt; 0 genes</text>
  <text x="495" y="198" text-anchor="middle" class="pf-s-label" style="font-size:8.8px">n_sig, β_w</text>
  <text x="495" y="210" text-anchor="middle" class="pf-s-label" style="font-size:8.8px">conf_top</text>
  <rect x="544" y="136" width="81" height="80" rx="4" class="pf-s-amber"/>
  <text x="584" y="153" text-anchor="middle" class="pf-s-tamber" style="font-size:10px">− pole</text>
  <text x="584" y="168" text-anchor="middle" class="pf-s-sub" style="font-size:8.8px">top m = 50</text>
  <text x="584" y="182" text-anchor="middle" class="pf-s-sub" style="font-size:8.8px">L &lt; 0 genes</text>
  <text x="584" y="198" text-anchor="middle" class="pf-s-label" style="font-size:8.8px">n_sig, β_w</text>
  <text x="584" y="210" text-anchor="middle" class="pf-s-label" style="font-size:8.8px">conf_top</text>
  <!-- Weighting & pooling note -->
  <rect x="455" y="226" width="170" height="66" rx="4" class="pf-s-card"/>
  <text x="540" y="243" text-anchor="middle" class="pf-s-label" style="font-size:10px">L²-weighted median β_w</text>
  <text x="540" y="258" text-anchor="middle" class="pf-s-sub" style="font-size:9px">ignores non-sig outliers &amp;</text>
  <text x="540" y="271" text-anchor="middle" class="pf-s-sub" style="font-size:9px">SINGULAR (NaN q) fits;</text>
  <text x="540" y="284" text-anchor="middle" class="pf-s-sub" style="font-size:9px">multimodal: OR across modes</text>
  <!-- Link arrow Step 2 -> Step 3 -->
  <line x1="421" y1="158" x2="440" y2="158" class="pf-s-link pf-s-line" marker-end="url(#arr-pc1)"/>
</svg>
<svg viewBox="648 0 216 316" style="flex-grow: 216; --pf-b: 50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <!-- Step 4: View-time calls & outputs -->
  <rect x="659" y="12" width="194" height="292" rx="7" class="pf-s-card"/>
  <text x="756" y="32" text-anchor="middle" class="pf-s-tgreen">Step 4 · View-time calls</text>
  <text x="756" y="47" text-anchor="middle" class="pf-s-sub">tunable without refitting</text>
  <rect x="671" y="56" width="170" height="72" rx="4" class="pf-s-green"/>
  <text x="756" y="73" text-anchor="middle" class="pf-s-tgreen" style="font-size:10.5px">get.pole_table</text>
  <text x="756" y="89" text-anchor="middle" class="pf-s-sub" style="font-size:9.2px">architecture &amp; primary_pole</text>
  <text x="756" y="103" text-anchor="middle" class="pf-s-sub" style="font-size:9.2px">tail reach, symmetry, bshare</text>
  <text x="756" y="117" text-anchor="middle" class="pf-s-sub" style="font-size:9.2px">per-pole n_sig, β_w, conf_top</text>
  <rect x="671" y="138" width="170" height="72" rx="4" class="pf-s-blue"/>
  <text x="756" y="155" text-anchor="middle" class="pf-s-tblue" style="font-size:10.5px">get.program_features</text>
  <text x="756" y="171" text-anchor="middle" class="pf-s-sub" style="font-size:9.2px">oriented primary / repressed</text>
  <text x="756" y="185" text-anchor="middle" class="pf-s-sub" style="font-size:9.2px">signed_beta_within targets</text>
  <text x="756" y="199" text-anchor="middle" class="pf-s-sub" style="font-size:9.2px">X_pf_gica never mutated</text>
  <rect x="671" y="220" width="170" height="72" rx="4" class="pf-s-amber"/>
  <text x="756" y="237" text-anchor="middle" class="pf-s-tamber" style="font-size:10.5px">Diagnostic plots</text>
  <text x="756" y="253" text-anchor="middle" class="pf-s-sub" style="font-size:9.2px">pl.pole_summary (2-panel)</text>
  <text x="756" y="267" text-anchor="middle" class="pf-s-sub" style="font-size:9.2px">pl.pole_diagnostics (per IC)</text>
  <text x="756" y="281" text-anchor="middle" class="pf-s-sub" style="font-size:9.2px">cell density + loading vs β_w</text>
  <!-- Link arrow Step 3 -> Step 4 -->
  <line x1="637" y1="158" x2="656" y2="158" class="pf-s-link pf-s-line" marker-end="url(#arr-pc1)"/>
</svg>
</div>
<figcaption><strong>End-to-end pole classification pipeline (<code>tl.classify_poles</code>).</strong> Continuous cell-space reach, sample concentration/offset, and per-pole FWL-rescaled GLM support are computed once on CPU and stored under <code>adata.uns[gica_key]["poles"]</code>; view-time thresholds in <code>get.pole_table</code>, <code>get.program_features</code>, and <code>pl.pole_*</code> can be adjusted without refitting.</figcaption>
</figure>
```

---

## Visual taxonomy of the four program geometries

Combining **cell-space symmetry** (`tail_symmetry`) with **per-pole within-sample
feature support** (`pos_supported`, `neg_supported`) separates four recurring
regimes without conflating a repressed gene module with a second cell population:

```{raw} html
<figure class="pf-schematic pf-sch-4">
<div class="pf-sch-panels" role="img" aria-label="Visual comparison of the four component architectures in cell space and feature space">
<!-- Card 1: two_tail_axis -->
<svg viewBox="0 0 212 286" style="flex-grow: 212; --pf-b: 50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="6" y="10" width="200" height="266" rx="7" class="pf-s-card"/>
  <rect x="13" y="20" width="186" height="24" rx="4" class="pf-s-blue"/>
  <text x="106" y="36" text-anchor="middle" class="pf-s-tblue" style="font-size:10.8px">two_tail_axis (pole +/−)</text>
  <!-- Top: Cell log-density -->
  <text x="106" y="59" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">Cell density (symmetric tails)</text>
  <rect x="18" y="65" width="176" height="72" rx="4" class="pf-s-card"/>
  <line x1="26" y1="128" x2="186" y2="128" class="pf-s-line"/>
  <line x1="106" y1="71" x2="106" y2="128" class="pf-s-dash"/>
  <path d="M 68 128 Q 84 122 95 92 Q 106 70 117 92 Q 128 122 144 128" class="pf-s-dash"/>
  <path d="M 32 128 Q 52 122 72 106 Q 90 78 106 76 Q 122 78 140 106 Q 160 122 180 128 Z" class="pf-s-blue" style="opacity:0.45"/>
  <path d="M 32 128 Q 52 122 72 106 Q 90 78 106 76 Q 122 78 140 106 Q 160 122 180 128" style="fill:none;stroke:var(--pf-sch-blue-stroke);stroke-width:1.6"/>
  <text x="45" y="84" class="pf-s-tpurple" style="font-size:8.5px">r₋ ≈ r₊</text>
  <text x="162" y="84" text-anchor="middle" class="pf-s-tblue" style="font-size:8.5px">sym ≥ 0.70</text>
  <!-- Bottom: Feature loading vs beta_within -->
  <text x="106" y="153" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">Loading SD vs β_within (both poles)</text>
  <rect x="18" y="159" width="176" height="74" rx="4" class="pf-s-card"/>
  <line x1="26" y1="196" x2="186" y2="196" class="pf-s-line"/>
  <line x1="106" y1="164" x2="106" y2="228" class="pf-s-line"/>
  <!-- Positive quadrant dots (blue) -->
  <circle cx="144" cy="180" r="3" style="fill:var(--pf-sch-blue-stroke)"/>
  <circle cx="154" cy="175" r="3" style="fill:var(--pf-sch-blue-stroke)"/>
  <circle cx="164" cy="171" r="3" style="fill:var(--pf-sch-blue-stroke)"/>
  <circle cx="174" cy="168" r="3" style="fill:var(--pf-sch-blue-stroke)"/>
  <!-- Negative quadrant dots (purple) -->
  <circle cx="68" cy="212" r="3" style="fill:var(--pf-sch-purple-stroke)"/>
  <circle cx="58" cy="217" r="3" style="fill:var(--pf-sch-purple-stroke)"/>
  <circle cx="48" cy="221" r="3" style="fill:var(--pf-sch-purple-stroke)"/>
  <circle cx="38" cy="224" r="3" style="fill:var(--pf-sch-purple-stroke)"/>
  <text x="106" y="251" text-anchor="middle" class="pf-s-label" style="font-size:9.5px">Opposing states / gradients</text>
  <text x="106" y="265" text-anchor="middle" class="pf-s-sub" style="font-size:9px">e.g. Mitochondrial, bipolar axes</text>
</svg>
<!-- Card 2: one_tail_repressed -->
<svg viewBox="212 0 212 286" style="flex-grow: 212; --pf-b: 50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="218" y="10" width="200" height="266" rx="7" class="pf-s-card"/>
  <rect x="225" y="20" width="186" height="24" rx="4" class="pf-s-green"/>
  <text x="318" y="36" text-anchor="middle" class="pf-s-tgreen" style="font-size:10.8px">one_tail_repressed (+ or −)</text>
  <!-- Top: Cell log-density -->
  <text x="318" y="59" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">Cell density (1 heavy tail)</text>
  <rect x="230" y="65" width="176" height="72" rx="4" class="pf-s-card"/>
  <line x1="238" y1="128" x2="398" y2="128" class="pf-s-line"/>
  <line x1="286" y1="71" x2="286" y2="128" class="pf-s-dash"/>
  <path d="M 254 128 Q 268 122 276 92 Q 286 70 296 92 Q 304 122 318 128" class="pf-s-dash"/>
  <path d="M 256 128 Q 269 122 277 90 Q 286 72 298 98 Q 316 116 352 121 Q 378 125 394 128 Z" class="pf-s-green" style="opacity:0.45"/>
  <path d="M 256 128 Q 269 122 277 90 Q 286 72 298 98 Q 316 116 352 121 Q 378 125 394 128" style="fill:none;stroke:var(--pf-sch-green-stroke);stroke-width:1.6"/>
  <text x="360" y="84" text-anchor="middle" class="pf-s-tgreen" style="font-size:8.5px">sym &lt; 0.70</text>
  <!-- Bottom: Feature loading vs beta_within -->
  <text x="318" y="153" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">Loading SD vs β_within (both poles)</text>
  <rect x="230" y="159" width="176" height="74" rx="4" class="pf-s-card"/>
  <line x1="238" y1="196" x2="398" y2="196" class="pf-s-line"/>
  <line x1="318" y1="164" x2="318" y2="228" class="pf-s-line"/>
  <!-- Active + dots (green) -->
  <circle cx="354" cy="179" r="3" style="fill:var(--pf-sch-green-stroke)"/>
  <circle cx="364" cy="174" r="3" style="fill:var(--pf-sch-green-stroke)"/>
  <circle cx="374" cy="170" r="3" style="fill:var(--pf-sch-green-stroke)"/>
  <circle cx="384" cy="167" r="3" style="fill:var(--pf-sch-green-stroke)"/>
  <!-- Repressed - dots (purple) -->
  <circle cx="282" cy="211" r="3" style="fill:var(--pf-sch-purple-stroke)"/>
  <circle cx="272" cy="216" r="3" style="fill:var(--pf-sch-purple-stroke)"/>
  <circle cx="262" cy="220" r="3" style="fill:var(--pf-sch-purple-stroke)"/>
  <circle cx="252" cy="223" r="3" style="fill:var(--pf-sch-purple-stroke)"/>
  <text x="318" y="251" text-anchor="middle" class="pf-s-label" style="font-size:9.5px">Active state + repressed genes</text>
  <text x="318" y="265" text-anchor="middle" class="pf-s-sub" style="font-size:9px">e.g. pDC, NK, Monocytes, B</text>
</svg>
<!-- Card 3: one_tail -->
<svg viewBox="424 0 212 286" style="flex-grow: 212; --pf-b: 50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="430" y="10" width="200" height="266" rx="7" class="pf-s-card"/>
  <rect x="437" y="20" width="186" height="24" rx="4" class="pf-s-amber"/>
  <text x="530" y="36" text-anchor="middle" class="pf-s-tamber" style="font-size:10.8px">one_tail (+ or −)</text>
  <!-- Top: Cell log-density -->
  <text x="530" y="59" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">Cell density (1 heavy tail)</text>
  <rect x="442" y="65" width="176" height="72" rx="4" class="pf-s-card"/>
  <line x1="450" y1="128" x2="610" y2="128" class="pf-s-line"/>
  <line x1="498" y1="71" x2="498" y2="128" class="pf-s-dash"/>
  <path d="M 466 128 Q 480 122 488 92 Q 498 70 508 92 Q 516 122 530 128" class="pf-s-dash"/>
  <path d="M 468 128 Q 481 122 489 90 Q 498 72 510 98 Q 528 117 564 122 Q 590 125 606 128 Z" class="pf-s-amber" style="opacity:0.45"/>
  <path d="M 468 128 Q 481 122 489 90 Q 498 72 510 98 Q 528 117 564 122 Q 590 125 606 128" style="fill:none;stroke:var(--pf-sch-amber-stroke);stroke-width:1.6"/>
  <text x="572" y="84" text-anchor="middle" class="pf-s-tamber" style="font-size:8.5px">1 pole only</text>
  <!-- Bottom: Feature loading vs beta_within -->
  <text x="530" y="153" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">Loading SD vs β_within (flat opp.)</text>
  <rect x="442" y="159" width="176" height="74" rx="4" class="pf-s-card"/>
  <line x1="450" y1="196" x2="610" y2="196" class="pf-s-line"/>
  <line x1="530" y1="164" x2="530" y2="228" class="pf-s-line"/>
  <!-- Active + dots (amber) -->
  <circle cx="566" cy="179" r="3" style="fill:var(--pf-sch-amber-stroke)"/>
  <circle cx="576" cy="174" r="3" style="fill:var(--pf-sch-amber-stroke)"/>
  <circle cx="586" cy="170" r="3" style="fill:var(--pf-sch-amber-stroke)"/>
  <circle cx="596" cy="167" r="3" style="fill:var(--pf-sch-amber-stroke)"/>
  <!-- Flat hollow - dots (non-significant) -->
  <circle cx="494" cy="197" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <circle cx="484" cy="195" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <circle cx="474" cy="198" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <circle cx="464" cy="196" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <text x="530" y="251" text-anchor="middle" class="pf-s-label" style="font-size:9.5px">Pure single-pole program</text>
  <text x="530" y="265" text-anchor="middle" class="pf-s-sub" style="font-size:9px">e.g. HSPC, Cell Cycle, IEG/AP-1</text>
</svg>
<!-- Card 4: unconfirmed / unassessable_sample -->
<svg viewBox="636 0 212 286" style="flex-grow: 212; --pf-b: 50%" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect x="642" y="10" width="200" height="266" rx="7" class="pf-s-card"/>
  <rect x="649" y="20" width="186" height="24" rx="4" class="pf-s-red"/>
  <text x="742" y="36" text-anchor="middle" class="pf-s-tred" style="font-size:10.8px">unconfirmed / sample</text>
  <!-- Top: Cell log-density -->
  <text x="742" y="59" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">Noise N(0,1) or donor shift</text>
  <rect x="654" y="65" width="176" height="72" rx="4" class="pf-s-card"/>
  <line x1="662" y1="128" x2="822" y2="128" class="pf-s-line"/>
  <line x1="742" y1="71" x2="742" y2="128" class="pf-s-dash"/>
  <!-- Gaussian match -->
  <path d="M 702 128 Q 718 122 730 92 Q 742 70 754 92 Q 766 122 782 128" class="pf-s-dash"/>
  <path d="M 704 128 Q 720 121 731 93 Q 742 73 753 93 Q 764 121 780 128" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.6"/>
  <!-- Small red donor bump hint -->
  <path d="M 776 128 Q 792 104 808 128 Z" class="pf-s-red" style="opacity:0.55"/>
  <text x="795" y="100" text-anchor="middle" class="pf-s-tred" style="font-size:8px">bshare ≥ 0.8</text>
  <!-- Bottom: Feature loading vs beta_within -->
  <text x="742" y="153" text-anchor="middle" class="pf-s-sub" style="font-size:9.5px">Loading SD vs β_within (flat)</text>
  <rect x="654" y="159" width="176" height="74" rx="4" class="pf-s-card"/>
  <line x1="662" y1="196" x2="822" y2="196" class="pf-s-line"/>
  <line x1="742" y1="164" x2="742" y2="228" class="pf-s-line"/>
  <!-- Flat hollow dots on both sides -->
  <circle cx="776" cy="195" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <circle cx="788" cy="198" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <circle cx="800" cy="194" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <circle cx="708" cy="197" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <circle cx="696" cy="195" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <circle cx="684" cy="198" r="2.8" style="fill:none;stroke:var(--pf-sch-arrow);stroke-width:1.1"/>
  <text x="742" y="251" text-anchor="middle" class="pf-s-label" style="font-size:9.5px">No within-sample pole</text>
  <text x="742" y="265" text-anchor="middle" class="pf-s-sub" style="font-size:9px">noise or donor-only shift</text>
</svg>
</div>
<figcaption><strong>Four biological geometries separated by cell-space symmetry and per-pole feature support.</strong> In <code>pl.pole_diagnostics</code>, each row plots the top cell-density panel alongside the bottom loading-vs-<code>beta_within</code> scatter so every call can be verified directly by eye.</figcaption>
</figure>
```

---

## Mathematical formulation

### 1. Cell-space tail reach & bootstrap orientation

For each component activity column $a \in \mathbb{R}^N$,
{func}`~programfinder.tl.classify_poles` standardises robustly around the bulk
median using the MAD:

$$z = \frac{a - \operatorname{med}(a)}{1.4826\,\operatorname{MAD}(a)}$$

(falling back to column SD if $\operatorname{MAD}(a) = 0$, e.g. sparse
components where over half of cells are zero). At quantile $q$ (default
`tail_q=0.01`), the one-sided positive and negative tail reaches and their
bounded symmetry ratio are:

$$r_+ = \max\!\big(Q_{1-q}(z),\, 0\big), \qquad r_- = \max\!\big(-Q_{q}(z),\, 0\big), \qquad \text{tail\_symmetry} = \frac{\min(r_+, r_-)}{\max(r_+, r_-)}$$

For a standard Gaussian $\mathcal{N}(0, 1)$ at $q = 0.01$, both reaches equal
$\Phi^{-1}(0.99) = 2.33$ and $\text{tail\_symmetry} = 1$.

:::{admonition} Why median + MAD rather than mean + SD?
:class: note

Rare active states (e.g. 1–5% of cells with high positive activity) distort
ordinary $z$-scores in two ways: the **mean** is dragged toward the active
tail—pushing the inactive bulk below zero, which shrinks $r_+$ and artificially
inflates $r_-$—while the **global SD** is inflated by squared tail deviations,
compressing the background bulk and understating how far the active tail sticks
out. Anchoring at the **median** and scaling by $1.4826\,\operatorname{MAD}$
measures tail reach directly in units of the **inactive bulk width** while
keeping pure $\mathcal{N}(0, 1)$ noise components calibrated to the exact
Gaussian reference ($1.4826 = 1 / \Phi^{-1}(0.75)$). By contrast,
`between_sample_share` and the FWL rescaling below still use ordinary
variance/SD because {func}`~programfinder.tl.feature_split_glm` standardises
its IC predictors by ordinary SD.
:::

To assign a canonical sign without mutating `X_pf_gica`, `n_boot=200` cell-level
bootstrap resamples compute the 95% interval $[L, U]$ of $r_+ - r_-$:

$$\text{orientation} = \begin{cases} +1 & L > 0, \\ -1 & U < 0, \\ 0 & L \le 0 \le U. \end{cases}$$

Resampling cells (rather than donors) keeps genuine single-donor programs
cleanly oriented while sample concentration is tracked separately. Setting
`n_boot=0` orients deterministically by $\operatorname{sign}(r_+ - r_-)$.

### 2. Sample concentration & FWL within-sample effect rescaling

When `sample_key` identifies $\ge 2$ biological samples, two single-fit sample
diagnostics are recorded (tracking sample offset and tail dominance within the
fitted basis, distinct from leave-one-sample-out refit recurrence):

- **`between_sample_share` ($b_k \in [0, 1]$):** fraction of total activity
  variance explained by sample means ($\text{Var}_{\text{between}} /
  \text{Var}_{\text{total}}$; `NaN` for single-sample cohorts).
- **`top_sample` & `top_sample_tail_share`:** the sample contributing the most
  tail cells and its fraction of those tail cells, where tail cells are defined
  as $\text{orientation}_k \cdot z_{ik} > z_{\text{thresh}}$ when
  $\text{orientation}_k \ne 0$ and $|z_{ik}| > z_{\text{thresh}}$ when
  $\text{orientation}_k = 0$ (default `z_thresh=3.0`).

In {func}`~programfinder.tl.feature_split_glm`, each IC predictor is
standardised globally before adding sample fixed effects $b_{\text{sample}(i)}$.
By Frisch–Waugh–Lovell (FWL), partialling out sample indicators shrinks a
predictor's residual standard deviation from $1$ to $\sqrt{1 - b_k}$, inflating
raw GLM coefficients on sample-collinear components by $1 / \sqrt{1 - b_k}$.
Multiplying raw coefficients by the single-factor unit conversion

$$\hat{\beta}_{\text{within}} = \hat{\beta}\sqrt{1 - b_k}$$

puts all components onto the same **1 within-sample SD** log-link scale
($\text{scale} = 1$ when no sample fixed effects were included; exact when
split halves or CV folds share the full-fit $b_k$).

### 3. Per-pole feature support

For each component $k$, modality (unimodal `feature_split_glm`, or each
`feature_split_glm_<modality>` in joint RNA+ATAC fits), and pole
$s \in \{+1, -1\}$:

1. **`n_sig`:** count of fitted features with finite $q < \alpha$ (default
   `0.05`) and sign-concordant effect $s\,\hat{\beta}_{jk} > 0$.
2. **Top-loaded candidate set:** take up to `m_top=50` fitted features with
   positive signed loading $s\,L_{jk} > 0$ and finite $\hat{\beta}$ and $q$
   (excluding unidentified `SINGULAR` fits with `NaN` $q$-value), ranked by
   descending $s\,L_{jk}$, with squared-loading weights $w_j = L_{jk}^2$.
3. **`beta_within`:** $w$-weighted median of signed within-sample effects
   $s\,\hat{\beta}_{\text{within}, jk}$ over the top-loaded set. Using the
   $L^2$-weighted median keeps tight ~15-gene programs well above threshold while
   ignoring a few non-significant low-count outliers.
4. **`conf_top`:** $w$-weighted fraction of those top-loaded features confirmed
   at $q < \alpha$ with concordant sign.

A pole passes feature support if **any** available modality satisfies all three
criteria simultaneously:

$$\text{beta\_within} \ge 0.055 \quad \land \quad \text{conf\_top} \ge 0.40 \quad \land \quad \text{n\_sig} \ge 10$$

(where $\hat{\beta}_{\text{within}} = 0.055$ corresponds to $\approx 1.06\times$
change per within-sample SD, or $\approx 1.3\text{–}1.5\times$ across a typical
$5\text{–}8$ SD cell tail).

---

## View-time decision rules (`get.pole_table`)

Because `tl.classify_poles` stores continuous statistics,
{func}`~programfinder.get.pole_table` applies these thresholds at query time:

| Mode | Condition | `architecture` | `primary_pole` |
|---|---|---|---|
| **GLM mode** | Both poles supported & `tail_symmetry >= 0.70` *(and optional `min_tail_reach`)* | `two_tail_axis` | `+/-` |
| **GLM mode** | Both poles supported & asymmetric (`tail_symmetry < 0.70`) | `one_tail_repressed` | oriented tail (`+` or `-`) |
| **GLM mode** | Exactly one pole supported | `one_tail` | supported pole (`+` or `-`) |
| **GLM mode** | Neither pole supported & `between_sample_share >= 0.80` | `unassessable_sample` | oriented tail (`+` or `-`) |
| **GLM mode** | Neither pole supported & total `n_sig_pos + n_sig_neg < min_n_sig` in every modality | `no_glm_support` | oriented tail (`+` or `-`) |
| **GLM mode** | Passes total `n_sig >= min_n_sig` in ≥1 modality, but neither pole clears `beta_within` / `conf_top` / per-pole `n_sig` | `unconfirmed` | oriented tail (`+` or `-`) |
| **Cell-only** | `tail_symmetry >= 0.70` & $\min(r_+, r_-) \ge r_{\text{cut}}$ (`2.50` at $q=0.01$) | `two_tail_axis` | `+/-` |
| **Cell-only** | `orientation != 0` & oriented tail reach $\ge r_{\text{cut}}$ | `one_tail` | oriented tail (`+` or `-`) |
| **Cell-only** | Otherwise (neither tail clears $r_{\text{cut}}$, or `orientation == 0` fails two-tail) | `symmetric` | `+/-` |

In GLM mode, feature support already filters out Gaussian noise, so continuous
symmetric gradients (such as Mitochondrial activity) qualify as `two_tail_axis`
by `tail_symmetry >= 0.70` without a hard reach floor unless `min_tail_reach` is
explicitly passed. In cell-only mode (right after `tl.gica`, before running
`tl.feature_split_glm`), `min_tail_reach` defaults to $\Phi^{-1}(1-q) + 0.174$
(`2.50` at $q = 0.01$) so pure Gaussian noise columns stay labelled `symmetric`.

---

## Diagnostics & oriented target extraction

- **{func}`~programfinder.pl.pole_summary`:** 2-panel cohort overview pairing
  primary- vs. opposite-pole cell reach (with the `min_tail_symmetry` cone and
  Gaussian crosshair) against primary- vs. opposite-pole `beta_within`.
- **{func}`~programfinder.pl.pole_diagnostics`:** per-component rows showing
  cell log10-density against $\mathcal{N}(0, 1)$ (with the top-1 donor shaded
  whenever multi-sample labels exist) beside the raw `Loading SD` vs.
  `beta_within` scatter.
- **{func}`~programfinder.get.program_features`:** extracts oriented target
  tables (`pole="primary"`, `"opposite"` / `"repressed"`, `"+"`, `"-"`, or
  `"both"`), forwarding view-time `**pole_kwargs` (such as `min_beta_within`)
  directly to `pole_table` and filtering individual features with
  `min_feature_beta`.

For a worked example on real single-cell data, see Section 6 of the
{doc}`PBMC 10k RNA tutorial <../tutorials/pbmc10k_rna>`.
