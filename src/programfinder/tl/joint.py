"""Weighted joint multi-modal PCA, zero-prior MCV weight sweep, and joint PCA rank scan.

Typical multi-modal workflow on aligned RNA + ATAC ``AnnData`` objects::

    pf.pp.residual_null(rna, model="nb", clip="auto")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="n_fragments")

    # 1. Select modality weight w in [0, 1] by zero-prior Molecular Cross-Validation
    mcv = pf.tl.mcv_weight_sweep(rna, atac, eval_ks=[25, 50, 75, 100], sample_key="sample")
    pf.pl.mcv_weight_sweep(mcv)
    w_star = mcv["recommended_w"]

    # 2. Select joint PCA rank by held-out feature-half prefix CCA vs permutation null
    scan = pf.tl.joint_rank_scan(
        rna, atac, candidates=[25, 50, 75, 100, 125, 150],
        w=w_star, library_key="library", qc_keys=["n_counts", "tss_enrichment"],
    )
    pf.pl.joint_rank_scan(scan)
    r_star = scan["selected_rank"]

    # 3. Fit full-cohort weighted joint PCA (plugs directly into tl.gica)
    joint = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=r_star, w=w_star, sample_key="sample"
    )
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from .. import _genome, _joint, _pca, _screen
from .._backend import _backend, resolve_device, to_host
from .._residual import BernoulliResidualOperator, NBResidualOperator
from .._stability import alternating_blocks
from ..pp import _counts, residual_operator

if TYPE_CHECKING:
    import anndata as ad
    import pandas as pd

__all__ = ["joint_pca", "mcv_weight_sweep", "joint_rank_scan", "rank_scan"]

DEFAULT_MCV_WEIGHTS = (
    0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.7744, 0.85, 0.90, 0.95, 0.98, 1.0,
)
MCV_MODES = ("hybrid", "feature_split")


def _free_gpu(device: str) -> None:
    if device == "gpu":
        xp, _ = _backend("gpu")
        xp.get_default_memory_pool().free_all_blocks()


def _validate_aligned_adatas(adatas: dict[str, ad.AnnData]) -> tuple[list[str], int]:
    if not isinstance(adatas, dict) or len(adatas) < 2:
        raise ValueError("adatas must be a mapping of at least two {modality: AnnData} entries")
    names = [str(k) for k in adatas]
    ref = adatas[names[0]]
    n_obs = int(ref.n_obs)
    ref_obs = np.asarray(ref.obs_names, dtype=str)
    for m in names[1:]:
        cur = adatas[m]
        cur_obs = np.asarray(cur.obs_names, dtype=str)
        if int(cur.n_obs) != n_obs or not np.array_equal(cur_obs, ref_obs):
            raise ValueError(
                f"modality {m!r} obs_names do not match {names[0]!r}; align cells first"
            )
    return names, n_obs


def _depth_from_counts(X_csr) -> np.ndarray:
    d = np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64)
    return np.maximum(d, 1.0)


def _resolve_modality_spec(
    adata: ad.AnnData,
    *,
    residual_key: str | None,
    layer: str | None,
    clip,
    depth_bins: int | None,
    block_size: int | None,
    default_model: str,
) -> dict:
    spec = adata.uns.get(residual_key) if residual_key is not None else None
    model = spec.get("model", default_model) if spec is not None else default_model
    residual = spec.get("residual", "pearson") if spec is not None else "pearson"
    use_layer = layer if layer is not None else (spec.get("layer") if spec is not None else None)
    use_clip = clip if clip is not None else (spec.get("clip") if spec is not None else None)
    use_bins = (
        depth_bins
        if depth_bins is not None
        else (spec.get("depth_bins", 256) if spec is not None else 256)
    )
    use_block = (
        int(block_size)
        if block_size is not None
        else int(spec.get("block_size", 512) if spec is not None else 512)
    )
    counts = _counts(adata, use_layer)
    counts_csr = (
        counts.tocsr().astype(np.float32)
        if sparse.issparse(counts)
        else sparse.csr_matrix(counts, dtype=np.float32)
    )

    depth_col = f"{residual_key}_depth" if residual_key is not None else None
    spec_depth_key = spec.get("depth_key") if spec is not None else None
    if model == "bernoulli":
        if depth_col is not None and depth_col in adata.obs:
            depth = np.asarray(adata.obs[depth_col], dtype=np.float64)
        elif spec_depth_key is not None and spec_depth_key in adata.obs:
            depth = np.asarray(adata.obs[spec_depth_key], dtype=np.float64)
        else:
            depth = _depth_from_counts(counts_csr)
    else:
        if spec_depth_key is not None and spec_depth_key in adata.obs:
            depth = np.maximum(np.asarray(adata.obs[spec_depth_key], dtype=np.float64), 1.0)
        else:
            depth = _depth_from_counts(counts_csr)

    disp_spec = None
    if model == "nb" and residual == "deviance" and spec is not None:
        disp_col = f"{residual_key}_dispersion"
        if disp_col in adata.var:
            arr = np.asarray(adata.var[disp_col], dtype=np.float64)
            disp_spec = float(arr[0]) if arr.size and np.ptp(arr) == 0.0 else "mom"

    return {
        "model": model,
        "residual": residual,
        "layer": use_layer,
        "clip": use_clip,
        "depth_bins": use_bins,
        "block_size": use_block,
        "dispersion": disp_spec,
        "counts": counts_csr,
        "depth": depth,
    }


def _fit_centred_operator(
    counts_csr,
    depth,
    *,
    model,
    residual,
    clip,
    depth_bins,
    block_size,
    dispersion,
    device,
):
    n_obs = counts_csr.shape[0]
    db = None if depth_bins is None else min(int(depth_bins), n_obs)
    if model == "nb":
        d = np.maximum(np.asarray(depth, dtype=np.float64), 1.0)
        mean_depth = float(d.mean())
        sf = d / mean_depth
        op = NBResidualOperator(
            counts_csr,
            size_factors=sf,
            depth_bins=db,
            block_size=block_size,
            device=device,
            clip=clip,
            residual=residual,
            dispersion=dispersion,
        )
        cop = _pca.CentredOperator(op)
        frozen = {
            "model": "nb",
            "baseline": op.baseline.copy(),
            "dispersion": op.dispersion.copy(),
            "mean_depth": mean_depth,
            "mean": np.asarray(to_host(cop.mean, cop._xp), dtype=np.float32).copy(),
            "clip": op.clip,
            "residual": op.residual,
            "depth_bins": db,
            "block_size": int(block_size),
        }
        return cop, frozen

    d = np.asarray(depth, dtype=np.float64)
    op = BernoulliResidualOperator(
        counts_csr,
        depths=d,
        depth_bins=db,
        block_size=block_size,
        device=device,
        clip=clip,
        residual=residual,
    )
    cop = _pca.CentredOperator(op)
    frozen = {
        "model": "bernoulli",
        "detection_rate": op.detection_rate.copy(),
        "mean": np.asarray(to_host(cop.mean, cop._xp), dtype=np.float32).copy(),
        "clip": op.clip,
        "residual": op.residual,
        "depth_bins": db,
        "block_size": int(block_size),
    }
    return cop, frozen


def _make_heldout_operator(counts_sub, depth_sub, frozen, *, device):
    n_obs = counts_sub.shape[0]
    db = None if frozen["depth_bins"] is None else min(int(frozen["depth_bins"]), n_obs)
    if frozen["model"] == "nb":
        sf = np.maximum(np.asarray(depth_sub, dtype=np.float64), 1.0) / frozen["mean_depth"]
        op = NBResidualOperator(
            counts_sub,
            size_factors=sf,
            baseline=frozen["baseline"],
            dispersion=frozen["dispersion"],
            depth_bins=db,
            block_size=frozen["block_size"],
            device=device,
            clip=frozen["clip"],
            residual=frozen["residual"],
        )
        return _pca.CentredOperator(op, mean=frozen["mean"])

    op = BernoulliResidualOperator(
        counts_sub,
        depths=np.asarray(depth_sub, dtype=np.float64),
        detection_rate=frozen["detection_rate"],
        depth_bins=db,
        block_size=frozen["block_size"],
        device=device,
        clip=frozen["clip"],
        residual=frozen["residual"],
    )
    return _pca.CentredOperator(op, mean=frozen["mean"])


def _estimate_modality_noise_energies(
    blocks: dict[str, _pca.CentredOperator],
    adatas: dict[str, ad.AnnData] | None = None,
    *,
    sample_labels=None,
    pca_key: str = "pf_pca",
    noise_n_comps: int = 100,
    n_noise: int = 64,
    oversample: int = 20,
    n_power: int = 7,
    seed: int = 0,
) -> tuple[dict[str, float], dict[str, float]]:
    """Estimate bulk noise energy per modality outside leading unimodal PCs + samples."""
    names = list(blocks)
    n_obs = blocks[names[0]].shape[0]
    xp = blocks[names[0]]._xp

    Z_sample = (
        _joint.sample_indicator_basis(sample_labels)
        if sample_labels is not None
        else np.zeros((n_obs, 0), dtype=np.float64)
    )
    # Leave room for bulk noise directions on small datasets
    max_per_mod = max(1, (n_obs - Z_sample.shape[1] - 4) // max(len(names), 1))
    avoid_parts = []
    for m in names:
        k_m = min(int(noise_n_comps), max_per_mod, blocks[m].shape[1] - 1)
        if k_m < 1:
            continue
        scores_key = f"X_{pca_key}"
        if (
            adatas is not None
            and scores_key in adatas[m].obsm
            and adatas[m].obsm[scores_key].shape[1] >= k_m
        ):
            U_m = _joint.orthonormal_basis(
                np.asarray(adatas[m].obsm[scores_key][:, :k_m], dtype=np.float64)
            )
        else:
            p = _pca.randomized_pca(
                blocks[m], k_m, oversample=oversample, n_power=n_power, seed=seed, xp=xp
            )
            sv = np.asarray(p["singular_values"], dtype=np.float64)
            U_m = np.asarray(p["scores"], dtype=np.float64) / np.maximum(sv, 1e-12)
        avoid_parts.append(U_m)
    if Z_sample.shape[1] > 0:
        avoid_parts.append(Z_sample)
    avoid = (
        _joint.orthonormal_basis(np.hstack(avoid_parts))
        if avoid_parts
        else np.zeros((n_obs, 0), dtype=np.float64)
    )

    noise_mean, noise_sd = {}, {}
    for m in names:
        mu, sd = _joint.estimate_noise_energy(blocks[m], avoid, n_noise=n_noise, seed=seed)
        noise_mean[m] = mu
        noise_sd[m] = sd
    return noise_mean, noise_sd


def _lookup_obs_column(col: str, *adatas: ad.AnnData) -> np.ndarray:
    for a in adatas:
        if col in a.obs:
            return a.obs[col].to_numpy()
    raise KeyError(f"obs column {col!r} not found in any provided AnnData")


# --------------------------------------------------------------------------
# Step 2a: Weighted concatenated joint PCA
# --------------------------------------------------------------------------

def joint_pca(
    adatas: dict[str, ad.AnnData],
    n_comps: int = 50,
    *,
    w: float | None = None,
    alpha: float | None = None,
    weights=None,
    noise_energy: dict[str, float] | None = None,
    residual_key: str | dict[str, str] = "pf_residual",
    pca_key: str = "pf_pca",
    sample_key: str | None = None,
    n_noise: int = 64,
    noise_n_comps: int | None = None,
    oversample: int = 20,
    n_power: int = 7,
    seed: int = 0,
    check_seed: int | None = None,
    device: str = "auto",
    key_added: str = "pf_joint_pca",
) -> ad.AnnData:
    """Weighted matrix-free concatenated randomized PCA over paired modalities.

    Stacks centred residual operators (e.g. clipped NB RNA and Bernoulli ATAC)
    as ``[w_1 * X_1, w_2 * X_2, ...]`` via :class:`programfinder.StackedOperator`
    and decomposes the stack with :func:`programfinder.randomized_pca`.

    Modality weighting supports two unified parameterizations (plus explicit
    per-block multipliers via ``weights``):

    - ``w in [0, 1]`` (2 modalities): standardizes each block to unit bulk
      noise energy ``X_tilde_m = X_m / sqrt(noise_m)`` and stacks
      ``[sqrt(1 - w) * X_tilde_0, sqrt(w) * X_tilde_1]``.
    - ``alpha``: power-law scaling ``noise_m ** (-alpha / 2)`` per block
      (``alpha = 0`` raw unscaled stacking, ``alpha = 1`` equal noise-unit
      variance, linked to ``w`` by ``w / (1 - w) = (noise_1 / noise_0) ** (1 - alpha)``).

    Returns a lightweight joint :class:`anndata.AnnData` (no dense ``.X``)
    whose ``obsm[f"X_{key_added}"]``, ``varm[f"{key_added}_components"]``,
    ``var["modality"]``, and ``uns[key_added]`` plug directly into
    :func:`programfinder.tl.gica` and downstream modality-balanced ICA.
    """
    names, n_obs = _validate_aligned_adatas(adatas)
    n_comps = int(n_comps)
    if n_comps < 1:
        raise ValueError(f"n_comps must be >= 1, got {n_comps}")
    started = time.time()
    dev = resolve_device(device)
    xp, _ = _backend(dev)

    blocks: dict[str, _pca.CentredOperator] = {}
    for m in names:
        rk = residual_key[m] if isinstance(residual_key, dict) else residual_key
        op = residual_operator(adatas[m], key=rk, device=dev)
        mean_col = f"{pca_key}_mean"
        mean_vec = (
            np.asarray(adatas[m].var[mean_col], dtype=np.float32)
            if mean_col in adatas[m].var
            else None
        )
        blocks[m] = _pca.CentredOperator(op, mean=mean_vec)

    total_features = sum(blocks[m].shape[1] for m in names)
    if n_comps > min(n_obs, total_features):
        raise ValueError(
            f"n_comps={n_comps} exceeds min(n_obs={n_obs}, n_features={total_features})"
        )

    sample_labels = (
        _lookup_obs_column(sample_key, *(adatas[m] for m in names))
        if sample_key is not None
        else None
    )
    if noise_energy is None:
        nc_noise = int(noise_n_comps) if noise_n_comps is not None else min(100, n_comps)
        noise_mean, noise_sd = _estimate_modality_noise_energies(
            blocks,
            adatas,
            sample_labels=sample_labels,
            pca_key=pca_key,
            noise_n_comps=nc_noise,
            n_noise=n_noise,
            oversample=oversample,
            n_power=n_power,
            seed=seed,
        )
    else:
        noise_mean = {m: float(noise_energy[m]) for m in names}
        noise_sd = {m: np.nan for m in names}

    resolved = _joint.resolve_joint_weights(noise_mean, w=w, alpha=alpha, weights=weights)
    block_weights = resolved["block_weights"]

    stacked = _joint.StackedOperator(
        [blocks[m] for m in names],
        [block_weights[m] for m in names],
        names=names,
    )
    fit = _pca.randomized_pca(
        stacked, n_comps, oversample=oversample, n_power=n_power, seed=seed, xp=xp
    )

    provenance = {}
    if check_seed is not None:
        other = _pca.randomized_pca(
            stacked, n_comps, oversample=oversample, n_power=n_power, seed=check_seed, xp=xp
        )
        provenance["independent_sketch_agreement"] = {
            "check_seed": int(check_seed),
            **_pca.subspace_agreement(fit["scores"], other["scores"]),
        }
        del other

    scores = np.asarray(fit["scores"], dtype=np.float64)
    sv = np.asarray(fit["singular_values"], dtype=np.float64)
    U = scores / np.maximum(sv[None, :], 1e-12)
    U_f32 = np.ascontiguousarray(U, dtype=np.float32)

    modality_var_nu = {}
    for m in names:
        proj_m = np.asarray(to_host(blocks[m].rmatmat(U_f32), xp), dtype=np.float64)
        modality_var_nu[m] = (proj_m ** 2).sum(axis=0) / noise_mean[m]

    # Build joint AnnData with concatenated feature metadata (no dense .X)
    import anndata as ad
    import pandas as pd

    var_parts = []
    for m in names:
        fnames = np.asarray(adatas[m].var_names, dtype=str)
        var_parts.append(
            pd.DataFrame(
                {"modality": m, "feature_name": fnames},
                index=pd.Index([f"{m}:{fn}" for fn in fnames]),
            )
        )
    var_df = pd.concat(var_parts, axis=0)
    var_df.index.name = None

    joint = ad.AnnData(obs=adatas[names[0]].obs.copy(), var=var_df)
    joint.obsm[f"X_{key_added}"] = np.ascontiguousarray(fit["scores"], dtype=np.float32)
    joint.varm[f"{key_added}_components"] = np.ascontiguousarray(
        fit["components"].T, dtype=np.float32
    )
    joint.uns[key_added] = {
        "modalities": names,
        "feature_offsets": {
            m: [int(stacked.slices[m].start), int(stacked.slices[m].stop)] for m in names
        },
        "n_features": {m: int(blocks[m].shape[1]) for m in names},
        "noise_energy": noise_mean,
        "noise_energy_sd": noise_sd,
        "weights": block_weights,
        "w": resolved["w"],
        "alpha": resolved["alpha"],
        "singular_values": sv,
        "explained_variance": np.asarray(fit["explained_variance"], dtype=np.float64),
        "modality_variance_nu": modality_var_nu,
        "provenance": provenance,
        "params": {
            "n_comps": n_comps,
            "oversample": int(oversample),
            "n_power": int(n_power),
            "seed": int(seed),
            "n_noise": int(n_noise),
            "sample_key": sample_key,
            "device": dev,
        },
        "runtime_s": round(time.time() - started, 2),
    }

    del blocks, stacked
    _free_gpu(dev)
    return joint


# --------------------------------------------------------------------------
# Step 2b: Zero-prior Molecular Cross-Validation (MCV) weight sweep
# --------------------------------------------------------------------------

def _make_mcv_splits(Y_rna, Y_atac, *, mode: str, seed: int):
    rng = np.random.default_rng(seed)
    n_genes = Y_rna.shape[1]
    n_peaks = Y_atac.shape[1]

    perm_p = rng.permutation(n_peaks)
    half_p = n_peaks // 2
    peaks_tr = np.sort(perm_p[:half_p])
    peaks_te = np.sort(perm_p[half_p:])
    X_atac_tr = Y_atac[:, peaks_tr].tocsr().astype(np.float32)
    X_atac_te = Y_atac[:, peaks_te].tocsr().astype(np.float32)

    if mode == "hybrid":
        X_rna_tr, X_rna_te = _screen.binomial_count_split(Y_rna, fit_fraction=0.5, seed=seed)
        X_rna_tr = X_rna_tr.tocsr().astype(np.float32)
        X_rna_te = X_rna_te.tocsr().astype(np.float32)
    elif mode == "feature_split":
        perm_g = rng.permutation(n_genes)
        half_g = n_genes // 2
        genes_tr = np.sort(perm_g[:half_g])
        genes_te = np.sort(perm_g[half_g:])
        X_rna_tr = Y_rna[:, genes_tr].tocsr().astype(np.float32)
        X_rna_te = Y_rna[:, genes_te].tocsr().astype(np.float32)
    else:
        raise ValueError(f"mode must be one of {MCV_MODES}, got {mode!r}")

    return X_rna_tr, X_rna_te, X_atac_tr, X_atac_te


def mcv_weight_sweep(
    rna: ad.AnnData,
    atac: ad.AnnData,
    *,
    weights=DEFAULT_MCV_WEIGHTS,
    eval_ks=(25, 50, 75, 100),
    primary_k: int | None = None,
    mode: str = "hybrid",
    sample_key: str | None = None,
    rna_residual_key: str | None = "pf_residual",
    atac_residual_key: str | None = "pf_residual",
    rna_layer: str | None = None,
    atac_layer: str | None = None,
    rna_clip=None,
    atac_clip=None,
    depth_bins: int | None = None,
    block_size: int | None = None,
    min_train_gene_cells: int = 5,
    min_test_gene_cells: int = 1,
    n_noise: int = 64,
    noise_n_comps: int = 100,
    oversample: int = 20,
    n_power: int = 7,
    seed: int = 42,
    pca_seed: int = 0,
    device: str = "auto",
    key_added: str = "pf_mcv_weight_sweep",
    target: ad.AnnData | None = None,
) -> dict:
    """Zero-prior Molecular Cross-Validation (MCV) modality weight sweep.

    Sweeps ATAC weight ``w in [0, 1]`` in the bulk-noise-standardized joint
    residual PCA ``[sqrt(1 - w) * X_tilde_rna, sqrt(w) * X_tilde_atac]`` with
    strictly zero-leakage train/test splits:

    - ``mode="hybrid"`` (default): 50/50 Binomial UMI thinning for integer RNA
      counts + 50/50 random peak split for binarized ATAC.
    - ``mode="feature_split"``: 50/50 random gene split + 50/50 random peak
      split (general fallback when counts are not Binomial-thinnable).

    Independent depth-adjusted residual nulls are refitted on ``train`` and
    ``test`` using each split's own sequencing depths. For each ``w``, the
    training cell basis ``Q_train(w)`` (top ``max(eval_ks)`` PCs) is evaluated
    on held-out excess variance explained

    .. math::

        \\Delta R^2_m(w) =
        \\frac{\\|Q^\\top X_m^{\\text{te}}\\|_F^2 - d \\cdot \\text{noise}_m^{\\text{te}}}
             {\\|P_\\perp X_m^{\\text{te}}\\|_F^2}

    expressed both directly and as ``%`` of each modality's unimodal endpoint
    (``w = 0`` for RNA, ``w = 1`` for ATAC). Selects ``recommended_w`` as the
    Pareto Utopia knee minimizing Euclidean distance to ``(100%, 100%)`` (also
    reporting geometric-mean and min-retention knees across all ``eval_ks``).
    """
    if mode not in MCV_MODES:
        raise ValueError(f"mode must be one of {MCV_MODES}, got {mode!r}")
    _, n_obs = _validate_aligned_adatas({"rna": rna, "atac": atac})

    w_grid = sorted({float(v) for v in weights})
    if len(w_grid) < 2 or w_grid[0] != 0.0 or w_grid[-1] != 1.0:
        raise ValueError(
            f"weights must span [0.0, 1.0] and include both endpoints 0.0 and 1.0, got {weights!r}"
        )
    if any(not np.isfinite(v) or v < 0.0 or v > 1.0 for v in w_grid):
        raise ValueError(f"all weights must lie in [0, 1], got {weights!r}")

    ks_list = sorted({int(k) for k in eval_ks})
    if not ks_list or ks_list[0] < 1:
        raise ValueError(f"eval_ks must be positive integers, got {eval_ks!r}")
    n_comps = ks_list[-1]
    pk = int(primary_k) if primary_k is not None else ks_list[-1]
    if pk not in ks_list:
        raise ValueError(f"primary_k={pk} must be in eval_ks={ks_list}")

    started = time.time()
    dev = resolve_device(device)
    xp, _ = _backend(dev)

    rna_spec = _resolve_modality_spec(
        rna,
        residual_key=rna_residual_key,
        layer=rna_layer,
        clip=rna_clip,
        depth_bins=depth_bins,
        block_size=block_size,
        default_model="nb",
    )
    atac_spec = _resolve_modality_spec(
        atac,
        residual_key=atac_residual_key,
        layer=atac_layer,
        clip=atac_clip,
        depth_bins=depth_bins,
        block_size=block_size,
        default_model="bernoulli",
    )

    sample_labels = _lookup_obs_column(sample_key, rna, atac) if sample_key is not None else None
    Z_sample = (
        _joint.sample_indicator_basis(sample_labels)
        if sample_labels is not None
        else np.zeros((n_obs, 0), dtype=np.float64)
    )

    X_rna_tr, X_rna_te, X_atac_tr, X_atac_te = _make_mcv_splits(
        rna_spec["counts"], atac_spec["counts"], mode=mode, seed=seed
    )
    d_rna_tr = _depth_from_counts(X_rna_tr)
    d_rna_te = _depth_from_counts(X_rna_te)
    d_atac_tr = _depth_from_counts(X_atac_tr)
    d_atac_te = _depth_from_counts(X_atac_te)

    # Filter unexpressed/ultra-rare features strictly within each split
    keep_rna_tr = np.diff(X_rna_tr.tocsc().indptr) >= int(min_train_gene_cells)
    keep_atac_tr = np.diff(X_atac_tr.tocsc().indptr) >= 1
    if int(keep_rna_tr.sum()) < n_comps or int(keep_atac_tr.sum()) < n_comps:
        raise ValueError(
            f"too few expressed training features for n_comps={n_comps} "
            f"(rna={int(keep_rna_tr.sum())}, atac={int(keep_atac_tr.sum())})"
        )

    rna_tr_op, _ = _fit_centred_operator(
        X_rna_tr[:, keep_rna_tr].tocsr(),
        d_rna_tr,
        model="nb",
        residual=rna_spec["residual"],
        clip=rna_spec["clip"],
        depth_bins=rna_spec["depth_bins"],
        block_size=rna_spec["block_size"],
        dispersion=rna_spec["dispersion"],
        device=dev,
    )
    atac_tr_op, _ = _fit_centred_operator(
        X_atac_tr[:, keep_atac_tr].tocsr(),
        d_atac_tr,
        model="bernoulli",
        residual=atac_spec["residual"],
        clip=atac_spec["clip"],
        depth_bins=atac_spec["depth_bins"],
        block_size=atac_spec["block_size"],
        dispersion=None,
        device=dev,
    )

    # 1. Fit unimodal endpoints w=0.0 and w=1.0 first
    bases: dict[str, np.ndarray] = {}
    for w_end, op_end in ((0.0, rna_tr_op), (1.0, atac_tr_op)):
        p = _pca.randomized_pca(
            op_end, n_comps, oversample=oversample, n_power=n_power, seed=pca_seed, xp=xp
        )
        sv = np.asarray(p["singular_values"], dtype=np.float64)
        Q = np.asarray(p["scores"], dtype=np.float64) / np.maximum(sv[None, :], 1e-12)
        bases[f"w_{w_end:.4f}"] = Q
        del p
        _free_gpu(dev)

    # Estimate TRAIN bulk noise energies orthogonal to both unimodal spans + sample indicators
    max_nc = max(1, (n_obs - Z_sample.shape[1] - 4) // 2)
    nc_avoid = min(int(noise_n_comps), n_comps, max_nc)
    avoid_parts = [bases["w_0.0000"][:, :nc_avoid], bases["w_1.0000"][:, :nc_avoid]]
    if Z_sample.shape[1] > 0:
        avoid_parts.append(Z_sample)
    avoid_tr = _joint.orthonormal_basis(np.hstack(avoid_parts))
    noise_rna_tr, noise_rna_tr_sd = _joint.estimate_noise_energy(
        rna_tr_op, avoid_tr, n_noise=n_noise, seed=pca_seed
    )
    noise_atac_tr, noise_atac_tr_sd = _joint.estimate_noise_energy(
        atac_tr_op, avoid_tr, n_noise=n_noise, seed=pca_seed
    )

    # 2. Fit interior weights w in (0, 1)
    for w_val in w_grid:
        if w_val in (0.0, 1.0):
            continue
        w_r = float(np.sqrt(1.0 - w_val) / np.sqrt(noise_rna_tr))
        w_a = float(np.sqrt(w_val) / np.sqrt(noise_atac_tr))
        stacked = _joint.StackedOperator([rna_tr_op, atac_tr_op], [w_r, w_a], names=("rna", "atac"))
        p = _pca.randomized_pca(
            stacked, n_comps, oversample=oversample, n_power=n_power, seed=pca_seed, xp=xp
        )
        sv = np.asarray(p["singular_values"], dtype=np.float64)
        bases[f"w_{w_val:.4f}"] = (
            np.asarray(p["scores"], dtype=np.float64) / np.maximum(sv[None, :], 1e-12)
        )
        del p, stacked
        _free_gpu(dev)

    # Train-side modality variance balance diagnostics before freeing train ops
    train_lams = {}
    for w_val in w_grid:
        key = f"w_{w_val:.4f}"
        Qf = np.ascontiguousarray(bases[key], dtype=np.float32)
        yr = np.asarray(to_host(rna_tr_op.rmatmat(Qf), xp), dtype=np.float64)
        ya = np.asarray(to_host(atac_tr_op.rmatmat(Qf), xp), dtype=np.float64)
        train_lams[key] = (
            (yr ** 2).sum(axis=0) / noise_rna_tr,
            (ya ** 2).sum(axis=0) / noise_atac_tr,
        )

    # Random orthonormal negative control basis (zero-leakage check)
    rng_ctrl = np.random.default_rng(int(pca_seed) + 9999)
    bases["rand"] = _joint.orthonormal_basis(rng_ctrl.standard_normal((n_obs, n_comps)))

    del rna_tr_op, atac_tr_op
    _free_gpu(dev)

    # 3. Build TEST operators strictly on held-out split
    keep_rna_te = np.diff(X_rna_te.tocsc().indptr) >= int(min_test_gene_cells)
    keep_atac_te = np.diff(X_atac_te.tocsc().indptr) >= 1
    rna_te_op, _ = _fit_centred_operator(
        X_rna_te[:, keep_rna_te].tocsr(),
        d_rna_te,
        model="nb",
        residual=rna_spec["residual"],
        clip=rna_spec["clip"],
        depth_bins=rna_spec["depth_bins"],
        block_size=rna_spec["block_size"],
        dispersion=rna_spec["dispersion"],
        device=dev,
    )
    atac_te_op, _ = _fit_centred_operator(
        X_atac_te[:, keep_atac_te].tocsr(),
        d_atac_te,
        model="bernoulli",
        residual=atac_spec["residual"],
        clip=atac_spec["clip"],
        depth_bins=atac_spec["depth_bins"],
        block_size=atac_spec["block_size"],
        dispersion=None,
        device=dev,
    )

    noise_rna_te, noise_rna_te_sd = _joint.estimate_noise_energy(
        rna_te_op, avoid_tr, n_noise=n_noise, seed=pca_seed + 1
    )
    noise_atac_te, noise_atac_te_sd = _joint.estimate_noise_energy(
        atac_te_op, avoid_tr, n_noise=n_noise, seed=pca_seed + 1
    )
    frob_rna_te = _joint.estimate_frobenius_sq(rna_te_op)
    frob_atac_te = _joint.estimate_frobenius_sq(atac_te_op)

    has_samples = Z_sample.shape[1] > 0
    if has_samples:
        Zf = np.ascontiguousarray(Z_sample, dtype=np.float32)
        sr = np.asarray(to_host(rna_te_op.rmatmat(Zf), xp), dtype=np.float64)
        sa = np.asarray(to_host(atac_te_op.rmatmat(Zf), xp), dtype=np.float64)
        e_sample_rna = float((sr ** 2).sum())
        e_sample_atac = float((sa ** 2).sum())
        frob_within_rna_te = max(frob_rna_te - e_sample_rna, 1e-12)
        frob_within_atac_te = max(frob_atac_te - e_sample_atac, 1e-12)
    else:
        frob_within_rna_te = np.nan
        frob_within_atac_te = np.nan

    # 4. Score every weight (and random control) across eval_ks
    rows = []
    all_keys = [(f"w_{wv:.4f}", wv) for wv in w_grid] + [("rand", np.nan)]
    for key, w_val in all_keys:
        Q_full = bases[key]
        Qf = np.ascontiguousarray(Q_full, dtype=np.float32)
        e_pool_rna = np.cumsum(
            (np.asarray(to_host(rna_te_op.rmatmat(Qf), xp), dtype=np.float64) ** 2).sum(axis=0)
        )
        e_pool_atac = np.cumsum(
            (np.asarray(to_host(atac_te_op.rmatmat(Qf), xp), dtype=np.float64) ** 2).sum(axis=0)
        )

        for k in ks_list:
            ep_r = float(e_pool_rna[k - 1])
            ep_a = float(e_pool_atac[k - 1])
            row = {
                "key": key,
                "w_atac": float(w_val) if np.isfinite(w_val) else np.nan,
                "equiv_alpha": (
                    _joint.weight_to_alpha(w_val, noise_rna_tr, noise_atac_tr)
                    if np.isfinite(w_val)
                    else np.nan
                ),
                "k": int(k),
                "rna_pool_energy": ep_r,
                "atac_pool_energy": ep_a,
                "rna_pool_excess_nu": ep_r / noise_rna_te - k,
                "atac_pool_excess_nu": ep_a / noise_atac_te - k,
                "rna_pool_r2": ep_r / max(frob_rna_te, 1e-12),
                "atac_pool_r2": ep_a / max(frob_atac_te, 1e-12),
                "rna_pool_excess_r2": (ep_r - k * noise_rna_te) / max(frob_rna_te, 1e-12),
                "atac_pool_excess_r2": (ep_a - k * noise_atac_te) / max(frob_atac_te, 1e-12),
            }
            if row["equiv_alpha"] is None:
                row["equiv_alpha"] = np.nan

            if has_samples:
                Q_wk = _joint.project_out_and_orth(Q_full[:, :k], Z_sample)
                d_w = int(Q_wk.shape[1])
                Qwf = np.ascontiguousarray(Q_wk, dtype=np.float32)
                yr_w = np.asarray(to_host(rna_te_op.rmatmat(Qwf), xp), dtype=np.float64)
                ya_w = np.asarray(to_host(atac_te_op.rmatmat(Qwf), xp), dtype=np.float64)
                ew_r = float((yr_w ** 2).sum())
                ew_a = float((ya_w ** 2).sum())
                row.update({
                    "d_within": d_w,
                    "rna_within_energy": ew_r,
                    "atac_within_energy": ew_a,
                    "rna_within_excess_nu": ew_r / noise_rna_te - d_w,
                    "atac_within_excess_nu": ew_a / noise_atac_te - d_w,
                    "rna_within_r2": ew_r / frob_within_rna_te,
                    "atac_within_r2": ew_a / frob_within_atac_te,
                    "rna_within_excess_r2": (ew_r - d_w * noise_rna_te) / frob_within_rna_te,
                    "atac_within_excess_r2": (ew_a - d_w * noise_atac_te) / frob_within_atac_te,
                })

            if key in train_lams:
                lr, la = train_lams[key]
                tr_r = float(lr[:k].sum())
                tr_a = float(la[:k].sum())
                row["train_rna_nu"] = tr_r
                row["train_atac_nu"] = tr_a
                row["train_rna_share"] = float(tr_r / max(tr_r + tr_a, 1e-12))
            else:
                row["train_rna_nu"] = np.nan
                row["train_atac_nu"] = np.nan
                row["train_rna_share"] = np.nan

            rows.append(row)

    del rna_te_op, atac_te_op
    _free_gpu(dev)

    import pandas as pd

    df = pd.DataFrame(rows)

    # Add % of unimodal max columns and compute Pareto knees per k
    knees_pooled: dict[str, dict] = {}
    knees_within: dict[str, dict] = {}
    for k in ks_list:
        mask_k = (df["k"] == k) & (df["key"] != "rand")
        sub = df.loc[mask_k].sort_values("w_atac")
        w_arr = sub["w_atac"].to_numpy(dtype=np.float64)

        r_pool = sub["rna_pool_excess_r2"].to_numpy(dtype=np.float64)
        a_pool = sub["atac_pool_excess_r2"].to_numpy(dtype=np.float64)
        knees_pooled[str(k)] = _joint.find_pareto_knee(w_arr, r_pool, a_pool)
        r_max_p = float(r_pool[0])
        a_max_p = float(a_pool[-1])
        df.loc[df["k"] == k, "rna_pool_pct"] = (
            100.0 * df.loc[df["k"] == k, "rna_pool_excess_r2"] / r_max_p
            if abs(r_max_p) > 1e-12
            else np.nan
        )
        df.loc[df["k"] == k, "atac_pool_pct"] = (
            100.0 * df.loc[df["k"] == k, "atac_pool_excess_r2"] / a_max_p
            if abs(a_max_p) > 1e-12
            else np.nan
        )

        if has_samples:
            r_in = sub["rna_within_excess_r2"].to_numpy(dtype=np.float64)
            a_in = sub["atac_within_excess_r2"].to_numpy(dtype=np.float64)
            knees_within[str(k)] = _joint.find_pareto_knee(w_arr, r_in, a_in)
            r_max_w = float(r_in[0])
            a_max_w = float(a_in[-1])
            df.loc[df["k"] == k, "rna_within_pct"] = (
                100.0 * df.loc[df["k"] == k, "rna_within_excess_r2"] / r_max_w
                if abs(r_max_w) > 1e-12
                else np.nan
            )
            df.loc[df["k"] == k, "atac_within_pct"] = (
                100.0 * df.loc[df["k"] == k, "atac_within_excess_r2"] / a_max_w
                if abs(a_max_w) > 1e-12
                else np.nan
            )

    primary_scope = "within_sample" if has_samples else "pooled"
    primary_knee = (knees_within if has_samples else knees_pooled)[str(pk)]
    rec_w = float(primary_knee["w_utopia"])
    rec_alpha = _joint.weight_to_alpha(rec_w, noise_rna_tr, noise_atac_tr)

    # Convert DataFrame columns to h5ad-safe arrays
    table_arrays = {}
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "string":
            table_arrays[col] = df[col].astype(str).to_numpy()
        else:
            table_arrays[col] = df[col].to_numpy()

    out = {
        "mode": mode,
        "weights": np.asarray(w_grid, dtype=np.float64),
        "eval_ks": np.asarray(ks_list, dtype=np.int64),
        "primary_k": int(pk),
        "primary_scope": primary_scope,
        "recommended_w": rec_w,
        "recommended_alpha": rec_alpha,
        "knees": {
            "pooled": knees_pooled,
            **({"within_sample": knees_within} if has_samples else {}),
        },
        "noise_energy_train": {"rna": noise_rna_tr, "atac": noise_atac_tr},
        "noise_energy_train_sd": {"rna": noise_rna_tr_sd, "atac": noise_atac_tr_sd},
        "noise_energy_test": {"rna": noise_rna_te, "atac": noise_atac_te},
        "noise_energy_test_sd": {"rna": noise_rna_te_sd, "atac": noise_atac_te_sd},
        "frobenius_sq_test": {
            "rna": frob_rna_te,
            "atac": frob_atac_te,
            "rna_within": frob_within_rna_te,
            "atac_within": frob_within_atac_te,
        },
        "table": table_arrays,
        "params": {
            "mode": mode,
            "sample_key": sample_key,
            "rna_clip": rna_spec["clip"],
            "atac_clip": atac_spec["clip"],
            "depth_bins": rna_spec["depth_bins"],
            "block_size": rna_spec["block_size"],
            "min_train_gene_cells": int(min_train_gene_cells),
            "min_test_gene_cells": int(min_test_gene_cells),
            "n_noise": int(n_noise),
            "noise_n_comps": int(nc_avoid),
            "oversample": int(oversample),
            "n_power": int(n_power),
            "seed": int(seed),
            "pca_seed": int(pca_seed),
            "device": dev,
        },
        "runtime_s": round(time.time() - started, 2),
    }
    if target is not None:
        target.uns[key_added] = out
    return out


# --------------------------------------------------------------------------
# Step 3: Joint PCA rank selection (feature-half prefix CCA vs permutation null)
# --------------------------------------------------------------------------

def _resolve_atac_feature_mask(
    atac: ad.AnnData, *, peak_block_bp: int, chrom_key: str, pos_key: str
):
    """Build alternating genomic-block ATAC mask if coordinates exist, else None."""
    chrom = None
    pos = None
    if chrom_key in atac.var and pos_key in atac.var:
        chrom = np.asarray(atac.var[chrom_key]).astype(str)
        pos = np.asarray(atac.var[pos_key], dtype=np.int64)
    elif chrom_key == "pf_chrom" and pos_key == "pf_mid":
        try:
            c, s, e = _genome.parse_feature_names(atac.var_names)
            chrom = np.asarray(c).astype(str)
            pos = (np.asarray(s, dtype=np.int64) + np.asarray(e, dtype=np.int64)) // 2
        except ValueError:
            return None

    if chrom is None or pos is None:
        return None
    mask = alternating_blocks(pos, int(peak_block_bp), group=chrom)
    # Every chromosome must be represented in both halves
    for ch in np.unique(chrom):
        ch_mask = mask[chrom == ch]
        if ch_mask.all() or (~ch_mask).all():
            raise ValueError("ATAC feature halves must each cover every chromosome")
    return mask


def joint_rank_scan(
    rna: ad.AnnData,
    atac: ad.AnnData,
    candidates,
    *,
    w: float | None = None,
    alpha: float | None = None,
    weights=None,
    noise_energy: dict[str, float] | None = None,
    n_folds: int = 2,
    library_key: str | None = None,
    sample_key: str | None = None,
    qc_keys: list[str] | tuple[str, ...] | None = None,
    spline_knots: int = 5,
    scopes: list[str] | tuple[str, ...] | None = None,
    selection_scope: str = "pooled",
    peak_block_bp: int = 1_000_000,
    chrom_key: str = "pf_chrom",
    pos_key: str = "pf_mid",
    n_permutations: int = 20,
    plateau_gain: float = 1.0,
    rna_residual_key: str | None = "pf_residual",
    atac_residual_key: str | None = "pf_residual",
    rna_layer: str | None = None,
    atac_layer: str | None = None,
    rna_clip=None,
    atac_clip=None,
    depth_bins: int | None = None,
    block_size: int | None = None,
    n_noise: int = 64,
    noise_n_comps: int = 100,
    oversample: int = 20,
    n_power: int = 7,
    seed: int = 0,
    pca_seed: int = 0,
    device: str = "auto",
    key_added: str = "pf_joint_rank_scan",
    target: ad.AnnData | None = None,
) -> dict:
    """Select joint PCA rank via held-out feature-half prefix CCA vs. permutation null.

    Uses library-stratified nuclei cross-validation (``n_folds=2`` by default):

    1. On each fold's training nuclei, refit independent NB (RNA) and Bernoulli
       (ATAC) residual nulls, stack them with fixed full-cohort modality
       weights, and run :func:`programfinder.randomized_pca` up to
       ``max(candidates)``.
    2. Partition features into disjoint halves — random 50/50 genes for RNA,
       and alternating genomic blocks (``peak_block_bp``) for ATAC when
       coordinates are available (falling back to random 50/50 peaks otherwise).
    3. Project held-out nuclei through each feature half using the frozen
       **training** nulls, means, weights, and loadings to obtain ``(Z_a, Z_b)``.
    4. Center per scope (``"pooled"`` and optionally ``"within_library"``),
       residualize spline-expanded QC covariates when ``qc_keys`` is provided,
       and compute a single reduced QR per half (``Q_a, Q_b``).
    5. At every candidate rank ``k``, count how many observed canonical
       correlations ``svdvals((Q_a.T @ Q_b)[:k, :k])`` exceed the maximum
       leading singular value over ``n_permutations`` row permutations of
       ``Q_b``.
    6. Select ``selected_rank`` as ``floor(mean_reproducible)`` at the first
       candidate whose gain to the next is ``< plateau_gain``.
    """
    _, n_obs = _validate_aligned_adatas({"rna": rna, "atac": atac})
    cand_list = sorted({int(k) for k in candidates})
    if not cand_list or cand_list[0] < 2:
        raise ValueError(f"candidates must be integers >= 2, got {candidates!r}")
    max_rank = cand_list[-1]
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if float(plateau_gain) <= 0.0:
        raise ValueError(f"plateau_gain must be > 0, got {plateau_gain!r}")

    group_key = library_key if library_key is not None else sample_key
    library = _lookup_obs_column(group_key, rna, atac) if group_key is not None else None

    if scopes is None:
        scopes_t = ("pooled", "within_library") if library is not None else ("pooled",)
    else:
        scopes_t = tuple(str(s) for s in scopes)
    for sc in scopes_t:
        if sc not in ("pooled", "within_library"):
            raise ValueError(f"scope must be 'pooled' or 'within_library', got {sc!r}")
    if "within_library" in scopes_t and library is None:
        raise ValueError("within_library scope requires library_key (or sample_key)")
    if selection_scope not in scopes_t:
        raise ValueError(
            f"selection_scope={selection_scope!r} must be included in scopes={scopes_t!r}"
        )

    started = time.time()
    dev = resolve_device(device)
    xp, _ = _backend(dev)

    rna_spec = _resolve_modality_spec(
        rna,
        residual_key=rna_residual_key,
        layer=rna_layer,
        clip=rna_clip,
        depth_bins=depth_bins,
        block_size=block_size,
        default_model="nb",
    )
    atac_spec = _resolve_modality_spec(
        atac,
        residual_key=atac_residual_key,
        layer=atac_layer,
        clip=atac_clip,
        depth_bins=depth_bins,
        block_size=block_size,
        default_model="bernoulli",
    )
    X_rna, d_rna = rna_spec["counts"], rna_spec["depth"]
    X_atac, d_atac = atac_spec["counts"], atac_spec["depth"]
    n_rna, n_atac = int(X_rna.shape[1]), int(X_atac.shape[1])

    # Validate folds have enough held-out nuclei for full-rank QR at max_rank
    splits = _joint.stratified_kfold_splits(
        library if library is not None else n_obs, n_folds, seed=seed
    )
    min_test = min(len(test) for _, test in splits)
    min_train = min(len(train) for train, _ in splits)
    if max_rank >= min_test or max_rank >= min_train:
        raise ValueError(
            f"max(candidates)={max_rank} must be smaller than both train ({min_train}) "
            f"and test ({min_test}) fold sizes"
        )

    # Full-cohort bulk noise energy for fixed modality weights across folds
    if noise_energy is None:
        rna_full_op, _ = _fit_centred_operator(
            X_rna, d_rna, model="nb", residual=rna_spec["residual"],
            clip=rna_spec["clip"], depth_bins=rna_spec["depth_bins"],
            block_size=rna_spec["block_size"], dispersion=rna_spec["dispersion"], device=dev,
        )
        atac_full_op, _ = _fit_centred_operator(
            X_atac, d_atac, model="bernoulli", residual=atac_spec["residual"],
            clip=atac_spec["clip"], depth_bins=atac_spec["depth_bins"],
            block_size=atac_spec["block_size"], dispersion=None, device=dev,
        )
        noise_mean, noise_sd = _estimate_modality_noise_energies(
            {"rna": rna_full_op, "atac": atac_full_op},
            {"rna": rna, "atac": atac},
            sample_labels=library,
            noise_n_comps=min(int(noise_n_comps), max_rank),
            n_noise=n_noise,
            oversample=oversample,
            n_power=n_power,
            seed=pca_seed,
        )
        del rna_full_op, atac_full_op
        _free_gpu(dev)
    else:
        noise_mean = {"rna": float(noise_energy["rna"]), "atac": float(noise_energy["atac"])}
        noise_sd = {"rna": np.nan, "atac": np.nan}

    resolved = _joint.resolve_joint_weights(noise_mean, w=w, alpha=alpha, weights=weights)
    w_rna = resolved["block_weights"]["rna"]
    w_atac = resolved["block_weights"]["atac"]

    # ATAC alternating genomic-block mask (or None -> random 50/50 per fold)
    atac_geo_mask = _resolve_atac_feature_mask(
        atac, peak_block_bp=peak_block_bp, chrom_key=chrom_key, pos_key=pos_key
    )
    atac_split_mode = "alternating_blocks" if atac_geo_mask is not None else "random"

    # Spline-expanded QC covariates (library-centered before splining, matching rank_scan.py)
    qc_expanded = None
    if qc_keys is not None and len(qc_keys) > 0:
        cols = []
        for col in qc_keys:
            vals = np.asarray(_lookup_obs_column(col, rna, atac), dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"QC covariate {col!r} contains non-finite values")
            cols.append(vals[:, None])
        qc_raw = np.hstack(cols)
        qc_centered = _joint.group_center(qc_raw, library)
        qc_expanded = _joint.spline_expand(qc_centered, n_knots=spline_knots)

    count_rows = []
    spectra_rows = []
    fold_singular_values = []

    for fold, (train, test) in enumerate(splits):
        # 1. Fit training residual nulls + weighted joint PCA
        rna_tr_op, rna_frozen = _fit_centred_operator(
            X_rna[train], d_rna[train], model="nb", residual=rna_spec["residual"],
            clip=rna_spec["clip"], depth_bins=rna_spec["depth_bins"],
            block_size=rna_spec["block_size"], dispersion=rna_spec["dispersion"], device=dev,
        )
        atac_tr_op, atac_frozen = _fit_centred_operator(
            X_atac[train], d_atac[train], model="bernoulli", residual=atac_spec["residual"],
            clip=atac_spec["clip"], depth_bins=atac_spec["depth_bins"],
            block_size=atac_spec["block_size"], dispersion=None, device=dev,
        )
        stacked = _joint.StackedOperator(
            [rna_tr_op, atac_tr_op], [w_rna, w_atac], names=("rna", "atac")
        )
        pca = _pca.randomized_pca(
            stacked, max_rank, oversample=oversample, n_power=n_power, seed=pca_seed, xp=xp
        )
        V = np.asarray(pca["components"], dtype=np.float64).T
        fold_singular_values.append(np.asarray(pca["singular_values"], dtype=np.float64))
        del rna_tr_op, atac_tr_op, stacked, pca
        _free_gpu(dev)

        # 2. Disjoint feature halves
        rng_f = np.random.default_rng(np.random.SeedSequence([int(seed), fold]))
        rna_mask = np.zeros(n_rna, dtype=bool)
        rna_mask[rng_f.permutation(n_rna)[: n_rna // 2]] = True
        if atac_geo_mask is not None:
            atac_mask = atac_geo_mask
        else:
            atac_mask = np.zeros(n_atac, dtype=bool)
            atac_mask[rng_f.permutation(n_atac)[: n_atac // 2]] = True

        # 3. Project held-out nuclei through each feature half using frozen training nulls/means
        half_scores = np.zeros((len(test), 2 * max_rank), dtype=np.float64)
        for _mod, mask, sl, frozen, X_m, d_m, wm in (
            ("rna", rna_mask, slice(0, n_rna), rna_frozen, X_rna, d_rna, w_rna),
            ("atac", atac_mask, slice(n_rna, n_rna + n_atac), atac_frozen, X_atac, d_atac, w_atac),
        ):
            vals = V[sl].astype(np.float32)
            halves = np.ascontiguousarray(
                np.hstack((vals * mask[:, None], vals * (~mask)[:, None])), dtype=np.float32
            )
            held_out = _make_heldout_operator(X_m[test], d_m[test], frozen, device=dev)
            half_scores += wm * np.asarray(to_host(held_out.matmat(halves), xp), dtype=np.float64)
            del held_out
            _free_gpu(dev)

        za, zb = np.split(half_scores, 2, axis=1)
        lib_test = library[test] if library is not None else None
        qc_test = qc_expanded[test] if qc_expanded is not None else None

        # 4. QC-adjust, QR once per scope, prefix CCA vs row-permutation null
        for scope_idx, scope in enumerate(scopes_t):
            qa, qb, group_idx = _joint.prepare_feature_half_qr(
                za, zb, qc=qc_test, library=lib_test, scope=scope
            )
            spec_list = _joint.prefix_cca_spectra(
                qa,
                qb,
                group_idx,
                cand_list,
                n_permutations=n_permutations,
                seed=np.random.SeedSequence([int(seed), fold, scope_idx]),
            )
            for item in spec_list:
                k = item["pca_rank"]
                count_rows.append({
                    "fold": int(fold),
                    "scope": scope,
                    "pca_rank": k,
                    "reproducible": item["reproducible"],
                    "null_max_r": item["null_max_r"],
                    "min_passing_r": item["min_passing_r"],
                })
                for j, (r_val, passed) in enumerate(
                    zip(item["canonical_r"], item["above_null"], strict=True), start=1
                ):
                    spectra_rows.append({
                        "fold": int(fold),
                        "scope": scope,
                        "pca_rank": k,
                        "direction": j,
                        "canonical_r": float(r_val),
                        "above_null": bool(passed),
                    })

    import pandas as pd

    counts_df = pd.DataFrame(count_rows)
    spectra_df = pd.DataFrame(spectra_rows)

    selections = {}
    for scope in scopes_t:
        sub = counts_df[counts_df["scope"] == scope]
        mean_by_k = sub.groupby("pca_rank")["reproducible"].mean().sort_index()
        selections[scope] = _joint.select_rank_plateau(
            mean_by_k.index.to_numpy(),
            mean_by_k.to_numpy(),
            plateau_gain=plateau_gain,
        )

    def _df_to_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        res = {}
        for col in frame.columns:
            if frame[col].dtype == object or str(frame[col].dtype) == "string":
                res[col] = frame[col].astype(str).to_numpy()
            else:
                res[col] = frame[col].to_numpy()
        return res

    out = {
        "candidates": np.asarray(cand_list, dtype=np.int64),
        "selection_scope": selection_scope,
        "selected_rank": int(selections[selection_scope]["inferred_rank"]),
        "scopes": selections,
        "counts": _df_to_arrays(counts_df),
        "spectra": _df_to_arrays(spectra_df),
        "fold_singular_values": np.asarray(fold_singular_values, dtype=np.float64),
        "noise_energy": noise_mean,
        "noise_energy_sd": noise_sd,
        "weights": resolved["block_weights"],
        "w": resolved["w"],
        "alpha": resolved["alpha"],
        "params": {
            "n_folds": n_folds,
            "library_key": group_key,
            "qc_keys": list(qc_keys) if qc_keys is not None else [],
            "spline_knots": int(spline_knots),
            "scopes": list(scopes_t),
            "selection_scope": selection_scope,
            "peak_block_bp": int(peak_block_bp),
            "atac_split_mode": atac_split_mode,
            "n_permutations": int(n_permutations),
            "plateau_gain": float(plateau_gain),
            "rna_clip": rna_spec["clip"],
            "atac_clip": atac_spec["clip"],
            "oversample": int(oversample),
            "n_power": int(n_power),
            "seed": int(seed),
            "pca_seed": int(pca_seed),
            "device": dev,
        },
        "runtime_s": round(time.time() - started, 2),
    }
    if target is not None:
        target.uns[key_added] = out
    return out


def rank_scan(
    adata: ad.AnnData,
    candidates,
    *,
    n_folds: int = 2,
    library_key: str | None = None,
    sample_key: str | None = None,
    qc_keys: list[str] | tuple[str, ...] | None = None,
    spline_knots: int = 5,
    scopes: list[str] | tuple[str, ...] | None = None,
    selection_scope: str = "pooled",
    split_mode: str = "auto",
    peak_block_bp: int = 1_000_000,
    chrom_key: str = "pf_chrom",
    pos_key: str = "pf_mid",
    n_permutations: int = 20,
    plateau_gain: float = 1.0,
    residual_key: str | None = "pf_residual",
    layer: str | None = None,
    clip=None,
    depth_bins: int | None = None,
    block_size: int | None = None,
    oversample: int = 20,
    n_power: int = 7,
    seed: int = 0,
    pca_seed: int = 0,
    device: str = "auto",
    key_added: str = "pf_rank_scan",
) -> dict:
    """Select unimodal PCA rank via held-out feature-half prefix CCA vs. permutation null.

    Unimodal counterpart to :func:`joint_rank_scan` that works on either NB
    count RNA or Bernoulli binarized ATAC:

    1. Splits cells into ``n_folds`` folds (stratified by ``library_key`` or
       ``sample_key`` if given).
    2. On each training fold, refits the residual null and runs centred
       randomized PCA up to ``max(candidates)``.
    3. Splits features into disjoint 50/50 halves (random genes for NB/RNA;
       alternating genomic blocks of ``peak_block_bp`` for Bernoulli/ATAC when
       coordinates are present) and projects held-out cells under the frozen
       training null, mean, and loadings.
    4. Residualizes spline-expanded QC covariates, runs a single reduced QR per
       half/scope, and counts prefix-CCA canonical correlations exceeding the
       row-permutation null ``null_max_r``, selecting ``floor(mean_reproducible)``
       at the first plateau (gain ``< plateau_gain``).

    Stores the result dictionary in ``adata.uns[key_added]`` and returns it.
    """
    n_obs, n_vars = int(adata.n_obs), int(adata.n_vars)
    cand_list = sorted({int(k) for k in candidates})
    if not cand_list or cand_list[0] < 2:
        raise ValueError(f"candidates must be integers >= 2, got {candidates!r}")
    max_rank = cand_list[-1]
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if float(plateau_gain) <= 0.0:
        raise ValueError(f"plateau_gain must be > 0, got {plateau_gain!r}")
    if split_mode not in ("auto", "random", "alternating_blocks"):
        raise ValueError(
            f"split_mode must be 'auto', 'random', or 'alternating_blocks', got {split_mode!r}"
        )

    group_key = library_key if library_key is not None else sample_key
    library = _lookup_obs_column(group_key, adata) if group_key is not None else None

    if scopes is None:
        scopes_t = ("pooled", "within_library") if library is not None else ("pooled",)
    else:
        scopes_t = tuple(str(s) for s in scopes)
    for sc in scopes_t:
        if sc not in ("pooled", "within_library"):
            raise ValueError(f"scope must be 'pooled' or 'within_library', got {sc!r}")
    if "within_library" in scopes_t and library is None:
        raise ValueError("within_library scope requires library_key (or sample_key)")
    if selection_scope not in scopes_t:
        raise ValueError(
            f"selection_scope={selection_scope!r} must be included in scopes={scopes_t!r}"
        )

    started = time.time()
    dev = resolve_device(device)
    xp, _ = _backend(dev)

    res_spec = adata.uns.get(residual_key) if residual_key is not None else None
    default_model = res_spec.get("model", "nb") if res_spec is not None else "nb"
    spec = _resolve_modality_spec(
        adata,
        residual_key=residual_key,
        layer=layer,
        clip=clip,
        depth_bins=depth_bins,
        block_size=block_size,
        default_model=default_model,
    )
    X_csr, depth = spec["counts"], spec["depth"]

    splits = _joint.stratified_kfold_splits(
        library if library is not None else n_obs, n_folds, seed=seed
    )
    min_test = min(len(test) for _, test in splits)
    min_train = min(len(train) for train, _ in splits)
    if max_rank >= min_test or max_rank >= min_train:
        raise ValueError(
            f"max(candidates)={max_rank} must be smaller than both train ({min_train}) "
            f"and test ({min_test}) fold sizes"
        )

    geo_mask = None
    if split_mode == "alternating_blocks" or (
        split_mode == "auto" and spec["model"] == "bernoulli"
    ):
        geo_mask = _resolve_atac_feature_mask(
            adata, peak_block_bp=peak_block_bp, chrom_key=chrom_key, pos_key=pos_key
        )
        if split_mode == "alternating_blocks" and geo_mask is None:
            raise ValueError(
                "split_mode='alternating_blocks' requires genomic coordinates "
                f"({chrom_key!r}, {pos_key!r}) with both halves on every chromosome"
            )
    used_split_mode = "alternating_blocks" if geo_mask is not None else "random"

    qc_expanded = None
    if qc_keys is not None and len(qc_keys) > 0:
        cols = []
        for col in qc_keys:
            vals = np.asarray(_lookup_obs_column(col, adata), dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"QC covariate {col!r} contains non-finite values")
            cols.append(vals[:, None])
        qc_raw = np.hstack(cols)
        qc_centered = _joint.group_center(qc_raw, library)
        qc_expanded = _joint.spline_expand(qc_centered, n_knots=spline_knots)

    count_rows = []
    spectra_rows = []
    fold_singular_values = []

    for fold, (train, test) in enumerate(splits):
        op_tr, frozen = _fit_centred_operator(
            X_csr[train],
            depth[train],
            model=spec["model"],
            residual=spec["residual"],
            clip=spec["clip"],
            depth_bins=spec["depth_bins"],
            block_size=spec["block_size"],
            dispersion=spec["dispersion"],
            device=dev,
        )
        pca = _pca.randomized_pca(
            op_tr, max_rank, oversample=oversample, n_power=n_power, seed=pca_seed, xp=xp
        )
        V = np.asarray(pca["components"], dtype=np.float64).T
        fold_singular_values.append(np.asarray(pca["singular_values"], dtype=np.float64))
        del op_tr, pca
        _free_gpu(dev)

        if geo_mask is not None:
            mask = geo_mask
        else:
            rng_f = np.random.default_rng(np.random.SeedSequence([int(seed), fold]))
            mask = np.zeros(n_vars, dtype=bool)
            mask[rng_f.permutation(n_vars)[: n_vars // 2]] = True

        X_te = X_csr[test]
        if frozen["model"] == "bernoulli":
            dead = np.asarray(frozen["detection_rate"], dtype=np.float64) <= 0.0
            if dead.any():
                csc = X_te.tocsc(copy=True)
                for j in np.flatnonzero(dead):
                    csc.data[csc.indptr[j] : csc.indptr[j + 1]] = 0.0
                csc.eliminate_zeros()
                X_te = csc.tocsr()

        vals = V.astype(np.float32)
        halves = np.ascontiguousarray(
            np.hstack((vals * mask[:, None], vals * (~mask)[:, None])), dtype=np.float32
        )
        held_out = _make_heldout_operator(X_te, depth[test], frozen, device=dev)
        half_scores = np.asarray(to_host(held_out.matmat(halves), xp), dtype=np.float64)
        del held_out
        _free_gpu(dev)

        za, zb = np.split(half_scores, 2, axis=1)
        lib_test = library[test] if library is not None else None
        qc_test = qc_expanded[test] if qc_expanded is not None else None

        for scope_idx, scope in enumerate(scopes_t):
            qa, qb, group_idx = _joint.prepare_feature_half_qr(
                za, zb, qc=qc_test, library=lib_test, scope=scope
            )
            spec_list = _joint.prefix_cca_spectra(
                qa,
                qb,
                group_idx,
                cand_list,
                n_permutations=n_permutations,
                seed=np.random.SeedSequence([int(seed), fold, scope_idx]),
            )
            for item in spec_list:
                k = item["pca_rank"]
                count_rows.append({
                    "fold": int(fold),
                    "scope": scope,
                    "pca_rank": k,
                    "reproducible": item["reproducible"],
                    "null_max_r": item["null_max_r"],
                    "min_passing_r": item["min_passing_r"],
                })
                for j, (r_val, passed) in enumerate(
                    zip(item["canonical_r"], item["above_null"], strict=True), start=1
                ):
                    spectra_rows.append({
                        "fold": int(fold),
                        "scope": scope,
                        "pca_rank": k,
                        "direction": j,
                        "canonical_r": float(r_val),
                        "above_null": bool(passed),
                    })

    import pandas as pd

    counts_df = pd.DataFrame(count_rows)
    spectra_df = pd.DataFrame(spectra_rows)

    selections = {}
    for scope in scopes_t:
        sub = counts_df[counts_df["scope"] == scope]
        mean_by_k = sub.groupby("pca_rank")["reproducible"].mean().sort_index()
        selections[scope] = _joint.select_rank_plateau(
            mean_by_k.index.to_numpy(),
            mean_by_k.to_numpy(),
            plateau_gain=plateau_gain,
        )

    def _df_to_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        res = {}
        for col in frame.columns:
            if frame[col].dtype == object or str(frame[col].dtype) == "string":
                res[col] = frame[col].astype(str).to_numpy()
            else:
                res[col] = frame[col].to_numpy()
        return res

    out = {
        "candidates": np.asarray(cand_list, dtype=np.int64),
        "selection_scope": selection_scope,
        "selected_rank": int(selections[selection_scope]["inferred_rank"]),
        "scopes": selections,
        "counts": _df_to_arrays(counts_df),
        "spectra": _df_to_arrays(spectra_df),
        "fold_singular_values": np.asarray(fold_singular_values, dtype=np.float64),
        "params": {
            "model": spec["model"],
            "n_folds": n_folds,
            "library_key": group_key,
            "qc_keys": list(qc_keys) if qc_keys is not None else [],
            "spline_knots": int(spline_knots),
            "scopes": list(scopes_t),
            "selection_scope": selection_scope,
            "peak_block_bp": int(peak_block_bp),
            "split_mode": used_split_mode,
            "n_permutations": int(n_permutations),
            "plateau_gain": float(plateau_gain),
            "clip": spec["clip"],
            "oversample": int(oversample),
            "n_power": int(n_power),
            "seed": int(seed),
            "pca_seed": int(pca_seed),
            "device": dev,
        },
        "runtime_s": round(time.time() - started, 2),
    }
    adata.uns[key_added] = out
    return out
