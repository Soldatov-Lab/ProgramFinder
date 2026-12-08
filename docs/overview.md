# Pipeline overview

ProgramFinder runs the same conceptual spine on **unimodal** (scRNA-seq or
scATAC-seq) and **paired multi-modal** (RNA + ATAC Multiome) count matrices:

1. **Core spine (solid arrows):** fit matrix-free residual nulls, choose the
   modality balance (multiome) and rank without double-dipping, run centred
   Block Krylov PCA and feature-space ICA (`tl.gica`), validate programs out of
   sample with 2-fold CV feature-split GLMs (`tl.feature_split_glm`), and
   classify pole orientation and biological geometry (`tl.classify_poles`)
   *before* exporting oriented target lists and annotating UMAPs.
2. **Optional diagnostic branches off `tl.gica` (dashed arrows):**
   - **Bootstrap stability & IC map** ({func}`~programfinder.tl.gica_stability`,
     {func}`~programfinder.pl.stability_map`): resample **features** (fast, fixed
     PCA span) or **cells** (full null → PCA → gICA refit), build the `|r|` IC
     kNN graph across runs, cluster with Leiden, embed with ForceAtlas2, and
     extract bridge connected components to verify whether each validated
     program is a standalone `axis` or part of a rotating multi-IC `group`.
   - **Genomic & dosage read-outs** ({func}`~programfinder.tl.genomic_autocorr`,
     {func}`~programfinder.tl.chromosome_effects`,
     {func}`~programfinder.tl.copy_number_routes`,
     {func}`~programfinder.tl.genome_profiles`): available whenever ATAC /
     genomic feature coordinates ({func}`~programfinder.pp.feature_coordinates`)
     are present.

---

## Unimodal workflow (RNA or ATAC)

```{raw} html
<figure class="pf-schematic">
<svg viewBox="0 0 860 488" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ProgramFinder unimodal analysis pipeline schematic">
  <defs>
    <marker id="pf-ov-arr1" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>

  <text x="14" y="15" class="pf-s-row-lbl">STAGE 1 · PREPROCESSING &amp; RANK SELECTION</text>

  <rect x="14" y="24" width="260" height="94" rx="7" class="pf-s-card"/>
  <text x="26" y="44" class="pf-s-title">1. Raw counts &amp; QC</text>
  <text x="26" y="62" class="pf-s-fn">AnnData (sparse UMI or peaks)</text>
  <text x="26" y="79" class="pf-s-sub">Filter cells &amp; features (no log-norm)</text>
  <text x="26" y="96" class="pf-s-note">If ATAC: pp.feature_coordinates(adata)</text>

  <line x1="274" y1="71" x2="298" y2="71" class="pf-s-line" marker-end="url(#pf-ov-arr1)"/>

  <rect x="300" y="24" width="260" height="94" rx="7" class="pf-s-blue"/>
  <text x="312" y="44" class="pf-s-tblue">2. Matrix-free residual null</text>
  <text x="312" y="62" class="pf-s-fn">pp.residual_null(adata, model=...)</text>
  <text x="312" y="79" class="pf-s-sub">NB + clip="auto" (RNA) or Bernoulli (ATAC)</text>
  <text x="312" y="96" class="pf-s-sub">Depth-binned; residual matrix never dense</text>

  <line x1="560" y1="71" x2="584" y2="71" class="pf-s-line" marker-end="url(#pf-ov-arr1)"/>

  <rect x="586" y="24" width="260" height="94" rx="7" class="pf-s-blue"/>
  <text x="598" y="44" class="pf-s-tblue">3. Leak-free rank selection</text>
  <text x="598" y="61" class="pf-s-fn">tl.rank_scan → r*</text>
  <text x="598" y="75" class="pf-s-sub">Fast 2-fold CV feature-half prefix-CCA</text>
  <text x="598" y="92" class="pf-s-fn">tl.rank_screen(method="glm") → plateau</text>
  <text x="598" y="106" class="pf-s-sub">IC-space held-out CV GLM (or cross_split)</text>

  <path d="M 716 118 L 716 138 L 111 138 L 111 196" class="pf-s-line" marker-end="url(#pf-ov-arr1)"/>

  <text x="122" y="156" class="pf-s-row-lbl">STAGE 2 · FACTORIZATION, VALIDATION &amp; INTERPRETATION</text>

  <path d="M 186 198 L 186 178 L 537 178 L 537 196" class="pf-s-dash-arrow" marker-end="url(#pf-ov-arr1)"/>
  <text x="362" y="173" text-anchor="middle" class="pf-s-note">cell-only mode (skip GLM)</text>

  <rect x="14" y="198" width="194" height="106" rx="7" class="pf-s-purple"/>
  <text x="26" y="218" class="pf-s-tpurple">4. PCA + gICA</text>
  <text x="26" y="236" class="pf-s-fn">tl.pca(n_comps=r)</text>
  <text x="26" y="252" class="pf-s-fn">tl.gica(contrast="jade")</text>
  <text x="26" y="270" class="pf-s-sub">Centred Block Krylov + Ritz</text>
  <text x="26" y="285" class="pf-s-sub">Feature-space ICA (or Picard)</text>

  <line x1="208" y1="251" x2="225" y2="251" class="pf-s-line" marker-end="url(#pf-ov-arr1)"/>

  <rect x="227" y="198" width="194" height="106" rx="7" class="pf-s-amber"/>
  <text x="239" y="218" class="pf-s-tamber">5. Held-out validation</text>
  <text x="239" y="236" class="pf-s-fn">tl.feature_split_glm</text>
  <text x="239" y="254" class="pf-s-sub">cv_folds=2, null=True</text>
  <text x="239" y="270" class="pf-s-sub">Out-of-sample β, q-values</text>
  <text x="239" y="285" class="pf-s-sub">Separates programs vs. noise</text>

  <line x1="421" y1="251" x2="438" y2="251" class="pf-s-line" marker-end="url(#pf-ov-arr1)"/>

  <rect x="440" y="198" width="194" height="106" rx="7" class="pf-s-green"/>
  <text x="452" y="218" class="pf-s-tgreen">6. Pole classification</text>
  <text x="452" y="236" class="pf-s-fn">tl.classify_poles</text>
  <text x="452" y="254" class="pf-s-sub">MAD-z reach &amp; orientation</text>
  <text x="452" y="270" class="pf-s-sub">one_tail / repressed / two_tail</text>
  <text x="452" y="285" class="pf-s-sub">FWL per-pole GLM support</text>

  <line x1="634" y1="251" x2="651" y2="251" class="pf-s-line" marker-end="url(#pf-ov-arr1)"/>

  <rect x="653" y="198" width="193" height="106" rx="7" class="pf-s-card"/>
  <text x="665" y="218" class="pf-s-title">7. Targets &amp; UMAP</text>
  <text x="665" y="236" class="pf-s-fn">get.pole_table</text>
  <text x="665" y="252" class="pf-s-fn">get.program_features</text>
  <text x="665" y="270" class="pf-s-sub">pl.pole_summary / diagnostics</text>
  <text x="665" y="285" class="pf-s-sub">UMAP on X_pf_pca + annotation</text>

  <path d="M 111 304 L 111 356" class="pf-s-dash-arrow" marker-end="url(#pf-ov-arr1)"/>
  <path d="M 111 328 L 548 328 L 548 356" class="pf-s-dash-arrow" marker-end="url(#pf-ov-arr1)"/>
  <text x="122" y="323" class="pf-s-row-lbl">OPTIONAL DIAGNOSTICS OFF tl.gica</text>

  <path d="M 750 358 L 750 306" class="pf-s-dash-arrow" marker-end="url(#pf-ov-arr1)"/>
  <text x="758" y="336" class="pf-s-note">axis vs. group</text>

  <rect x="14" y="358" width="376" height="116" rx="7" class="pf-s-opt"/>
  <rect x="26" y="368" width="224" height="18" rx="9" class="pf-s-pill-opt"/>
  <text x="138" y="380" text-anchor="middle" class="pf-s-pill-txt">OPTIONAL · IF ATAC / COORDINATES</text>
  <text x="26" y="405" class="pf-s-title">Genomic &amp; dosage read-outs</text>
  <text x="26" y="423" class="pf-s-fn-sm">tl.genomic_autocorr · tl.chromosome_effects</text>
  <text x="26" y="439" class="pf-s-fn-sm">tl.copy_number_routes · tl.genome_profiles</text>
  <text x="26" y="458" class="pf-s-sub">Chromosome-scale autocorrelation &amp; TV fits (needs coords)</text>

  <rect x="412" y="358" width="434" height="116" rx="7" class="pf-s-opt"/>
  <rect x="424" y="368" width="234" height="18" rx="9" class="pf-s-pill-opt"/>
  <text x="541" y="380" text-anchor="middle" class="pf-s-pill-txt">OPTIONAL · BOOTSTRAP STABILITY &amp; IC MAP</text>
  <text x="424" y="405" class="pf-s-title">Bootstrap refits → IC kNN / Leiden / FA2</text>
  <text x="424" y="423" class="pf-s-fn-sm">tl.gica_stability(bootstraps=B, bootstrap_axis="features"|"cells")</text>
  <text x="424" y="439" class="pf-s-fn-sm">pl.stability_map · get.stability_table · get.stability_groups</text>
  <text x="424" y="458" class="pf-s-sub">Connected components of bridged Leiden clusters flag axis vs. group</text>
</svg>
<figcaption><strong>Unimodal workflow (RNA or ATAC).</strong> Solid arrows trace the core discovery and validation spine through full-mode <code>tl.classify_poles</code> before exporting oriented target genes/peaks or plotting UMAPs. Dashed arrows mark independent optional diagnostics directly off <code>tl.gica</code>: bootstrap IC stability mapping (feature or cell resampling) and, when ATAC coordinates are available, chromosome-scale dosage read-outs.</figcaption>
</figure>
```

---

## Multi-modal workflow (paired RNA + ATAC)

```{raw} html
<figure class="pf-schematic">
<svg viewBox="0 0 860 488" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ProgramFinder multi-modal RNA plus ATAC analysis pipeline schematic">
  <defs>
    <marker id="pf-ov-arr2" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" class="pf-s-arrow-head"/>
    </marker>
  </defs>

  <text x="14" y="15" class="pf-s-row-lbl">STAGE 1 · PER-MODALITY NULLS, WEIGHTING &amp; JOINT RANK</text>

  <rect x="14" y="24" width="194" height="96" rx="7" class="pf-s-card"/>
  <text x="26" y="44" class="pf-s-title">1. Paired counts</text>
  <text x="26" y="62" class="pf-s-fn">rna, atac (aligned)</text>
  <text x="26" y="78" class="pf-s-fn">pp.feature_coordinates</text>
  <text x="26" y="96" class="pf-s-sub">Cell QC, expressed genes,</text>
  <text x="26" y="110" class="pf-s-sub">standard-chr ATAC peaks</text>

  <line x1="208" y1="72" x2="225" y2="72" class="pf-s-line" marker-end="url(#pf-ov-arr2)"/>

  <rect x="227" y="24" width="194" height="96" rx="7" class="pf-s-blue"/>
  <text x="239" y="44" class="pf-s-tblue">2. Modality nulls</text>
  <text x="239" y="62" class="pf-s-fn">pp.residual_null</text>
  <text x="239" y="79" class="pf-s-sub">RNA: NB, clip="auto"</text>
  <text x="239" y="95" class="pf-s-sub">ATAC: Bernoulli + depth</text>
  <text x="239" y="110" class="pf-s-sub">Matrix-free per modality</text>

  <line x1="421" y1="72" x2="438" y2="72" class="pf-s-line" marker-end="url(#pf-ov-arr2)"/>

  <rect x="440" y="24" width="194" height="96" rx="7" class="pf-s-amber"/>
  <text x="452" y="44" class="pf-s-tamber">3. MCV weight sweep</text>
  <text x="452" y="62" class="pf-s-fn">tl.mcv_weight_sweep</text>
  <text x="452" y="79" class="pf-s-sub">Hybrid RNA thin + 1 Mb ATAC</text>
  <text x="452" y="95" class="pf-s-sub">Zero-prior Pareto knee → w*</text>
  <text x="452" y="110" class="pf-s-sub">pl.mcv_weight_sweep</text>

  <line x1="634" y1="72" x2="651" y2="72" class="pf-s-line" marker-end="url(#pf-ov-arr2)"/>

  <rect x="653" y="24" width="193" height="96" rx="7" class="pf-s-blue"/>
  <text x="665" y="44" class="pf-s-tblue">4. Joint rank selection</text>
  <text x="665" y="62" class="pf-s-fn">tl.joint_rank_scan → r*</text>
  <text x="665" y="79" class="pf-s-sub">Prefix-CCA (1 Mb ATAC blocks)</text>
  <text x="665" y="95" class="pf-s-fn">tl.joint_rank_screen</text>
  <text x="665" y="110" class="pf-s-note">Balanced-JADE GLM → plateau</text>

  <path d="M 750 120 L 750 139 L 111 139 L 111 196" class="pf-s-line" marker-end="url(#pf-ov-arr2)"/>

  <text x="122" y="156" class="pf-s-row-lbl">STAGE 2 · JOINT FACTORIZATION, VALIDATION &amp; INTERPRETATION</text>

  <path d="M 186 198 L 186 178 L 537 178 L 537 196" class="pf-s-dash-arrow" marker-end="url(#pf-ov-arr2)"/>
  <text x="362" y="173" text-anchor="middle" class="pf-s-note">cell-only mode (skip GLM)</text>

  <rect x="14" y="198" width="194" height="106" rx="7" class="pf-s-purple"/>
  <text x="26" y="218" class="pf-s-tpurple">5. Joint PCA + gICA</text>
  <text x="26" y="236" class="pf-s-fn">tl.joint_pca(w=w*)</text>
  <text x="26" y="252" class="pf-s-fn">tl.gica(balanced)</text>
  <text x="26" y="270" class="pf-s-sub">Bulk-noise-weighted stack</text>
  <text x="26" y="285" class="pf-s-sub">Modality-balanced JADE</text>

  <line x1="208" y1="251" x2="225" y2="251" class="pf-s-line" marker-end="url(#pf-ov-arr2)"/>

  <rect x="227" y="198" width="194" height="106" rx="7" class="pf-s-amber"/>
  <text x="239" y="218" class="pf-s-tamber">6. Per-modality GLM</text>
  <text x="239" y="236" class="pf-s-fn">tl.feature_split_glm</text>
  <text x="239" y="254" class="pf-s-sub">RNA (NB, random halves)</text>
  <text x="239" y="270" class="pf-s-sub">ATAC (Binomial, 1 Mb blocks)</text>
  <text x="239" y="285" class="pf-s-sub">cv_folds=2, null=True</text>

  <line x1="421" y1="251" x2="438" y2="251" class="pf-s-line" marker-end="url(#pf-ov-arr2)"/>

  <rect x="440" y="198" width="194" height="106" rx="7" class="pf-s-green"/>
  <text x="452" y="218" class="pf-s-tgreen">7. Pole classification</text>
  <text x="452" y="236" class="pf-s-fn">tl.classify_poles</text>
  <text x="452" y="254" class="pf-s-sub">Pools RNA + ATAC GLMs</text>
  <text x="452" y="270" class="pf-s-sub">MAD-z reach &amp; orientation</text>
  <text x="452" y="285" class="pf-s-sub">one_tail / repressed / two_tail</text>

  <line x1="634" y1="251" x2="651" y2="251" class="pf-s-line" marker-end="url(#pf-ov-arr2)"/>

  <rect x="653" y="198" width="193" height="106" rx="7" class="pf-s-card"/>
  <text x="665" y="218" class="pf-s-title">8. Targets &amp; UMAP</text>
  <text x="665" y="236" class="pf-s-fn">get.pole_table</text>
  <text x="665" y="252" class="pf-s-fn">get.program_features</text>
  <text x="665" y="270" class="pf-s-sub">pl.pole_summary / diagnostics</text>
  <text x="665" y="285" class="pf-s-sub">Joint UMAP on X_pf_joint_pca</text>

  <path d="M 111 304 L 111 356" class="pf-s-dash-arrow" marker-end="url(#pf-ov-arr2)"/>
  <path d="M 111 328 L 548 328 L 548 356" class="pf-s-dash-arrow" marker-end="url(#pf-ov-arr2)"/>
  <text x="122" y="323" class="pf-s-row-lbl">OPTIONAL DIAGNOSTICS OFF JOINT tl.gica</text>

  <path d="M 750 358 L 750 306" class="pf-s-dash-arrow" marker-end="url(#pf-ov-arr2)"/>
  <text x="758" y="336" class="pf-s-note">axis vs. group</text>

  <rect x="14" y="358" width="376" height="116" rx="7" class="pf-s-opt"/>
  <rect x="26" y="368" width="206" height="18" rx="9" class="pf-s-pill-opt"/>
  <text x="129" y="380" text-anchor="middle" class="pf-s-pill-txt">OPTIONAL · GENOMIC / CNV (ATAC)</text>
  <text x="26" y="405" class="pf-s-title">Chromosome-scale dosage read-outs</text>
  <text x="26" y="423" class="pf-s-fn-sm">tl.genomic_autocorr · tl.chromosome_effects</text>
  <text x="26" y="439" class="pf-s-fn-sm">tl.copy_number_routes · tl.genome_profiles</text>
  <text x="26" y="458" class="pf-s-sub">Slice ATAC loadings &amp; attach pf_chrom / pf_mid from Step 1</text>

  <rect x="412" y="358" width="434" height="116" rx="7" class="pf-s-opt"/>
  <rect x="424" y="368" width="256" height="18" rx="9" class="pf-s-pill-opt"/>
  <text x="552" y="380" text-anchor="middle" class="pf-s-pill-txt">OPTIONAL · JOINT BOOTSTRAP &amp; IC MAP</text>
  <text x="424" y="405" class="pf-s-title">Stratified refits → IC kNN / Leiden / FA2</text>
  <text x="424" y="423" class="pf-s-fn-sm">tl.gica_stability(bootstraps=B, bootstrap_axis="features"|"cells")</text>
  <text x="424" y="439" class="pf-s-fn-sm">pl.stability_map · get.stability_table · get.stability_groups</text>
  <text x="424" y="458" class="pf-s-sub">Replays balanced modality weights; pass adatas= for cell bootstraps</text>
</svg>
<figcaption><strong>Multi-modal workflow (paired RNA + ATAC).</strong> Adds per-modality residual nulls, zero-prior MCV modality weighting (<code>w*</code>), 1 Mb alternating ATAC block splits across rank selection and validation, modality-balanced JADE, and pooled RNA + ATAC pole support. The optional stability branch replays balanced modality weights (stratifying feature bootstraps per modality, or resampling aligned nuclei when <code>bootstrap_axis="cells"</code>); for genomic dosage read-outs, slice the ATAC block of <code>joint</code> and attach its <code>pf_chrom</code> / <code>pf_mid</code> coordinates from Step 1.</figcaption>
</figure>
```

---

## Stage-by-stage guide

| Stage | Unimodal | Multi-modal (RNA + ATAC) | What it decides / produces | Deep dive |
|---|---|---|---|---|
| **Residual null** | {func}`~programfinder.pp.residual_null` | {func}`~programfinder.pp.residual_null` *(per modality)* | Matrix-free NB (`clip="auto"`) or Bernoulli residual operator | {doc}`methods/residuals_and_pca` |
| **Modality weighting** | — | {func}`~programfinder.tl.mcv_weight_sweep` | Zero-prior RNA/ATAC Pareto Utopia knee $w^*$ | {doc}`methods/multimodal` |
| **Rank selection** | {func}`~programfinder.tl.rank_scan`, {func}`~programfinder.tl.rank_screen` | {func}`~programfinder.tl.joint_rank_scan`, {func}`~programfinder.tl.joint_rank_screen` | Reproducible PCA rank $r^*$ and/or IC-space `plateau_rank` | {doc}`methods/rank_selection` |
| **PCA + gICA** | {func}`~programfinder.tl.pca` → {func}`~programfinder.tl.gica` | {func}`~programfinder.tl.joint_pca` → {func}`~programfinder.tl.gica` *(balanced)* | Centred Block Krylov PCA + unit-SD feature-space ICs | {doc}`methods/gica_and_stability` |
| **Held-out validation** | {func}`~programfinder.tl.feature_split_glm` | {func}`~programfinder.tl.feature_split_glm` *(RNA + ATAC)* | Out-of-sample CV effects ($\hat{\beta}$, $q$) separating programs from noise | {doc}`methods/validation_and_genomics` |
| **Pole classification** | {func}`~programfinder.tl.classify_poles` | {func}`~programfinder.tl.classify_poles` *(pooled)* | Orientation, `one_tail` / `one_tail_repressed` / `two_tail_axis` calls | {doc}`methods/pole_classification` |
| **Targets & UMAP** | {func}`~programfinder.get.pole_table`, {func}`~programfinder.get.program_features` | Same *(per modality)* + `sc.tl.umap` on `X_pf_joint_pca` | Oriented primary/repressed feature lists, pole plots, UMAP | {doc}`tutorials/index` |
| **Bootstrap IC map** *(opt.)* | {func}`~programfinder.tl.gica_stability`, {func}`~programfinder.pl.stability_map` | Same *(pass `adatas=` for cell bootstraps)* | Feature/cell refits → `|r|` kNN → Leiden → FA2 → `axis` vs. `group` | {doc}`methods/gica_and_stability` |
| **Genomic / CNV** *(opt., ATAC)* | {func}`~programfinder.tl.genomic_autocorr`, `copy_number_routes`, `genome_profiles` | Same *(on ATAC slice with `pf_chrom` / `pf_mid` attached)* | Chromosome/arm dosage routes and TV-segmented genome profiles | {doc}`methods/validation_and_genomics` |

---

## Minimal end-to-end recipes

::::{tab-set}

:::{tab-item} Unimodal RNA
```python
import programfinder as pf

# 1–2. Matrix-free NB residual null
pf.pp.residual_null(rna, model="nb", clip="auto")

# 3. Leak-free rank selection (fast PC prefix-CCA; optional GLM rank_screen)
scan = pf.tl.rank_scan(rna, candidates=[10, 15, 20, 25, 30, 35, 40, 50, 60])
r = scan["selected_rank"]

# 4. Full-cohort centred PCA + feature-space JADE ICA
pf.tl.pca(rna, n_comps=r, check_seed=1)
pf.tl.gica(rna, n_comps=r, contrast="jade")

# 5–6. Held-out validation & pole orientation / geometry
pf.tl.feature_split_glm(rna, cv_folds=2, null=True)
pf.tl.classify_poles(rna, n_boot=200)

# 7. Inspect poles and oriented target genes
poles = pf.get.pole_table(rna)
targets = pf.get.program_features(rna, 0, pole="primary")
pf.pl.pole_summary(rna)

# Optional: bootstrap stability & IC kNN / Leiden / ForceAtlas2 map
pf.tl.gica_stability(rna, bootstraps=20, bootstrap_axis="features")  # or "cells"
pf.pl.stability_map(rna)
pf.get.stability_groups(rna)
```
:::

:::{tab-item} Multiome (RNA + ATAC)
```python
import programfinder as pf

# 1–2. Coordinates + per-modality matrix-free residual nulls
pf.pp.feature_coordinates(atac, chrom_key="chrom", start_key="start", end_key="end")
pf.pp.residual_null(rna, model="nb", clip="auto")
pf.pp.residual_null(atac, model="bernoulli", depth_key="n_counts_atac")

# 3–4. Zero-prior MCV modality balance + joint rank selection
mcv = pf.tl.mcv_weight_sweep(rna, atac, eval_ks=(20, 30, 45, 60), mode="hybrid")
w_star = mcv["recommended_w"]
rscan = pf.tl.joint_rank_scan(rna, atac, candidates=[15, 25, 35, 50, 60, 75], w=w_star)
r = rscan["selected_rank"]

# 5. Weighted joint PCA + modality-balanced JADE
joint = pf.tl.joint_pca({"rna": rna, "atac": atac}, n_comps=r, w=w_star, check_seed=1)
pf.tl.gica(joint, use_key="pf_joint_pca", n_comps=r, modality_weights="balanced")

# 6–7. Per-modality held-out CV GLMs + pooled pole classification
pf.tl.feature_split_glm(joint, adatas={"rna": rna, "atac": atac}, modality="rna", cv_folds=2, null=True)
pf.tl.feature_split_glm(
    joint, adatas={"rna": rna, "atac": atac}, modality="atac",
    split_mode="alternating_blocks", peak_block_bp=1_000_000, cv_folds=2, null=True,
)
pf.tl.classify_poles(joint, n_boot=200)

# Optional: stratified bootstrap IC stability map (pass adatas= for bootstrap_axis="cells")
pf.tl.gica_stability(joint, bootstraps=20, bootstrap_axis="features")
pf.pl.stability_map(joint)
```
:::

::::

For full worked runs with real figures and interpretations, see the
{doc}`PBMC 10k RNA <tutorials/pbmc10k_rna>` and
{doc}`PBMC 10k Multiome <tutorials/pbmc10k_multiome>` tutorials.
