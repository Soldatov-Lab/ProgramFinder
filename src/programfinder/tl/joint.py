"""Weighted joint multi-modal PCA, zero-prior MCV weight sweep, and PCA rank scans.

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
import warnings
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
    0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98, 1.0,
)
MCV_MODES = ("hybrid", "feature_split")


def _free_gpu(device: str) -> None:
    if device == "gpu":
        xp, _ = _backend("gpu")
        xp.get_default_memory_pool().free_all_blocks()


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _df_to_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convert a DataFrame into a dict of h5ad-serializable 1-D NumPy arrays."""
    out = {}
    for col in frame.columns:
        if frame[col].dtype == object or str(frame[col].dtype) == "string":
            out[col] = frame[col].astype(str).to_numpy()
        else:
            out[col] = frame[col].to_numpy()
    return out


def _validate_aligned_adatas(adatas: dict[str, ad.AnnData]) -> tuple[list[str], int]:
    if not isinstance(adatas, dict) or len(adatas) < 2:
        raise ValueError("adatas must be a mapping of at least two {modality: AnnData} entries")
    names = [str(k) for k in adatas]
    ref = adatas[names[0]]
    n_obs = int(ref.n_obs)
    ref_obs = np.asarray(ref.obs_names, dtype=str)
    if len(set(ref_obs.tolist())) != n_obs:
        raise ValueError(f"modality {names[0]!r} has duplicate obs_names; make obs_names unique")
    for m in names[1:]:
        cur = adatas[m]
        cur_obs = np.asarray(cur.obs_names, dtype=str)
        if int(cur.n_obs) != n_obs or not np.array_equal(cur_obs, ref_obs):
            raise ValueError(
                f"modality {m!r} obs_names do not match {names[0]!r}; align cells first"
            )
    return names, n_obs


def _depth_from_counts(X_csr) -> np.ndarray:
    return np.maximum(np.asarray(X_csr.sum(axis=1)).ravel().astype(np.float64), 1.0)


def _lookup_obs_column(col: str, *adatas: ad.AnnData) -> np.ndarray:
    for a in adatas:
        if col in a.obs:
            return a.obs[col].to_numpy()
    raise KeyError(f"obs column {col!r} not found in any provided AnnData")


def _resolve_modality_spec(
    adata: ad.AnnData,
    *,
    residual_key: str = "pf_residual",
    layer: str | None = None,
    clip=None,
    depth_bins: int | None = None,
    block_size: int | None = None,
) -> dict:
    """Read recorded residual-null settings without silently fabricating missing nulls."""
    if residual_key not in adata.uns:
        raise KeyError(f"adata.uns[{residual_key!r}] not found; run pp.residual_null first")
    spec = adata.uns[residual_key]
    model = str(spec["model"])
    residual = str(spec.get("residual", "pearson"))
    use_layer = spec["layer"] if layer is None else layer
    use_clip = spec.get("clip") if clip is None else clip
    use_bins = spec.get("depth_bins", 256) if depth_bins is None else depth_bins
    use_block = int(spec.get("block_size", 512) if block_size is None else block_size)

    # Normalize to csr_matrix (supports csr_array inputs) while preserving exact count dtype
    counts = sparse.csr_matrix(_counts(adata, use_layer))

    depth_col = f"{residual_key}_depth"
    spec_depth_key = spec.get("depth_key")
    if model == "bernoulli":
        depth = np.asarray(adata.obs[depth_col], dtype=np.float64)
    elif spec_depth_key is not None and spec_depth_key in adata.obs:
        depth = np.maximum(np.asarray(adata.obs[spec_depth_key], dtype=np.float64), 1e-12)
    else:
        depth = _depth_from_counts(counts)

    disp_spec = None
    if model == "nb":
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
        "counts": counts,
        "depth": depth,
    }


def _fit_centred_operator(
    counts_csr,
    depth,
    *,
    model: str,
    residual: str,
    clip,
    depth_bins: int | None,
    block_size: int,
    dispersion,
    device: str,
    return_frozen: bool = False,
):
    counts_f32 = (
        counts_csr
        if counts_csr.dtype == np.float32
        else counts_csr.astype(np.float32)
    )
    n_obs = counts_f32.shape[0]
    db = None if depth_bins is None else min(int(depth_bins), n_obs)
    if model == "nb":
        d = np.maximum(np.asarray(depth, dtype=np.float64), 1e-12)
        mean_depth = float(d.mean())
        op = NBResidualOperator(
            counts_f32,
            size_factors=d / mean_depth,
            depth_bins=db,
            block_size=block_size,
            device=device,
            clip=clip,
            residual=residual,
            dispersion=dispersion,
        )
        cop = _pca.CentredOperator(op)
        if not return_frozen:
            return cop
        frozen = {
            "model": "nb",
            "alive": np.asarray(counts_f32.sum(axis=0)).ravel() > 0.0,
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

    op = BernoulliResidualOperator(
        counts_f32,
        depths=np.asarray(depth, dtype=np.float64),
        depth_bins=db,
        block_size=block_size,
        device=device,
        clip=clip,
        residual=residual,
    )
    cop = _pca.CentredOperator(op)
    if not return_frozen:
        return cop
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


def _build_heldout_operator(counts_te, depth_te, frozen: dict, *, device: str):
    """Build a held-out ``CentredOperator`` from frozen training null parameters and means.

    Drops features absent in the training fold (``detection_rate <= 0`` for
    Bernoulli; zero training counts for NB) so rare features first observed in
    held-out cells never abort ``BernoulliResidualOperator`` or trigger
    unclipped ``1e5`` NB spikes. Returns ``(operator_or_None, alive_mask)``.
    """
    counts_sub = counts_te
    mean_sub = frozen["mean"]

    if frozen["model"] == "bernoulli":
        rate = np.asarray(frozen["detection_rate"], dtype=np.float64)
        alive = rate > 0.0
        if not alive.any():
            return None, alive
        if not alive.all():
            counts_sub = counts_sub[:, alive].tocsr()
            rate = rate[alive]
            mean_sub = mean_sub[alive]
        counts_f32 = counts_sub if counts_sub.dtype == np.float32 else counts_sub.astype(np.float32)
        db = None if frozen["depth_bins"] is None else min(
            int(frozen["depth_bins"]), counts_f32.shape[0]
        )
        op = BernoulliResidualOperator(
            counts_f32,
            depths=np.asarray(depth_te, dtype=np.float64),
            detection_rate=rate,
            depth_bins=db,
            block_size=frozen["block_size"],
            device=device,
            clip=frozen["clip"],
            residual=frozen["residual"],
        )
    else:
        baseline = np.asarray(frozen["baseline"], dtype=np.float64)
        dispersion = np.asarray(frozen["dispersion"], dtype=np.float64)
        alive = (
            np.asarray(frozen["alive"], dtype=bool)
            if "alive" in frozen
            else np.ones(baseline.shape[0], dtype=bool)
        )
        if not alive.any():
            return None, alive
        if not alive.all():
            counts_sub = counts_sub[:, alive].tocsr()
            baseline = baseline[alive]
            dispersion = dispersion[alive]
            mean_sub = mean_sub[alive]
        counts_f32 = counts_sub if counts_sub.dtype == np.float32 else counts_sub.astype(np.float32)
        db = None if frozen["depth_bins"] is None else min(
            int(frozen["depth_bins"]), counts_f32.shape[0]
        )
        sf = np.maximum(np.asarray(depth_te, dtype=np.float64), 1e-12) / frozen["mean_depth"]
        op = NBResidualOperator(
            counts_f32,
            size_factors=sf,
            baseline=baseline,
            dispersion=dispersion,
            depth_bins=db,
            block_size=frozen["block_size"],
            device=device,
            clip=frozen["clip"],
            residual=frozen["residual"],
        )
    return _pca.CentredOperator(op, mean=mean_sub), alive


def _project_heldout_halves(
    counts_te,
    depth_te,
    V_mod: np.ndarray,
    mask: np.ndarray,
    frozen: dict,
    *,
    device: str,
    xp,
) -> np.ndarray:
    """Project held-out cells through disjoint feature halves using frozen training null/means."""
    held_out, alive = _build_heldout_operator(counts_te, depth_te, frozen, device=device)
    if held_out is None:
        return np.zeros((counts_te.shape[0], 2 * V_mod.shape[1]), dtype=np.float64)
    vals = V_mod[alive].astype(np.float32) if not alive.all() else V_mod.astype(np.float32)
    mask_sub = mask[alive] if not alive.all() else mask
    halves = np.ascontiguousarray(
        np.hstack((vals * mask_sub[:, None], vals * (~mask_sub)[:, None])), dtype=np.float32
    )
    out = np.asarray(to_host(held_out.matmat(halves), xp), dtype=np.float64)
    del held_out
    _free_gpu(device)
    return out


def _estimate_modality_noise_energies(
    blocks: dict[str, _pca.CentredOperator],
    *,
    sample_labels=None,
    noise_n_comps: int = 100,
    n_noise: int = 64,
    oversample: int = 20,
    n_power: int = 10,
    pca_method: str = "krylov",
    seed: int = 0,
) -> tuple[dict[str, float], dict[str, float]]:
    """Estimate bulk noise energy per modality outside leading active-operator PCs + samples."""
    names = list(blocks)
    n_obs = blocks[names[0]].shape[0]
    xp = blocks[names[0]]._xp

    Z_sample = (
        _joint.sample_indicator_basis(sample_labels)
        if sample_labels is not None
        else np.zeros((n_obs, 0), dtype=np.float64)
    )
    max_per_mod = max(1, (n_obs - Z_sample.shape[1] - 4) // max(len(names), 1))
    avoid_parts = []
    for m in names:
        k_m = min(int(noise_n_comps), max_per_mod, blocks[m].shape[1] - 1)
        if k_m < 1:
            continue
        p = _pca.randomized_pca(
            blocks[m], k_m, oversample=oversample, n_power=n_power,
            seed=seed, xp=xp, method=pca_method,
        )
        sv = np.asarray(p["singular_values"], dtype=np.float64)
        avoid_parts.append(np.asarray(p["scores"], dtype=np.float64) / np.maximum(sv, 1e-12))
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


def _resolve_feature_mask(
    adata: ad.AnnData, *, peak_block_bp: int, chrom_key: str, pos_key: str
) -> np.ndarray | None:
    """Build alternating genomic-block mask when coordinates exist, else ``None``.

    Single-block chromosomes (e.g. ``chrM`` or short contigs) are split by
    alternating peak index rather than aborting. Explicitly specified non-default
    ``chrom_key``/``pos_key`` columns that are missing raise ``KeyError``.
    """
    block_bp = int(peak_block_bp)
    if block_bp <= 0:
        raise ValueError(f"peak_block_bp must be > 0, got {peak_block_bp!r}")

    custom_keys = chrom_key != "pf_chrom" or pos_key != "pf_mid"
    chrom, pos = None, None
    if chrom_key in adata.var and pos_key in adata.var:
        chrom = np.asarray(adata.var[chrom_key]).astype(str)
        pos = np.asarray(adata.var[pos_key], dtype=np.int64)
    elif custom_keys:
        missing = [k for k in (chrom_key, pos_key) if k not in adata.var]
        raise KeyError(f"genomic coordinate columns {missing!r} not found in adata.var")
    else:
        try:
            c, s, e = _genome.parse_feature_names(adata.var_names)
            chrom = np.asarray(c).astype(str)
            pos = (np.asarray(s, dtype=np.int64) + np.asarray(e, dtype=np.int64)) // 2
        except ValueError:
            return None

    mask = alternating_blocks(pos, block_bp, group=chrom)
    for ch in np.unique(chrom):
        idx = np.flatnonzero(chrom == ch)
        if idx.size >= 2 and (mask[idx].all() or (~mask[idx]).all()):
            uniq_bins, inv = np.unique(pos[idx] // block_bp, return_inverse=True)
            if uniq_bins.size >= 2:
                mask[idx] = (inv % 2) == 0
            else:
                mask[idx] = (np.arange(idx.size) % 2) == 0
    if mask.all() or (~mask).all():
        return None
    return mask


# --------------------------------------------------------------------------
# 1. Weighted concatenated joint PCA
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
    sample_key: str | None = None,
    n_noise: int = 64,
    noise_n_comps: int | None = None,
    oversample: int = 20,
    n_power: int = 10,
    method: str = "krylov",
    ritz_warn_tol: float | None = 0.05,
    seed: int = 0,
    check_seed: int | None = None,
    device: str = "auto",
    key_added: str = "pf_joint_pca",
) -> ad.AnnData:
    """Weighted matrix-free concatenated randomized PCA over paired modalities.

    Stacks centred residual operators (e.g. clipped NB RNA and Bernoulli ATAC)
    as ``[w_1 * X_1, w_2 * X_2, ...]`` via :class:`programfinder.StackedOperator`
    and decomposes the stack with :func:`programfinder.randomized_pca` using
    Randomized Block Krylov (``method="krylov"``, default) or subspace power
    iteration (``method="power"``). Records per-PC Ritz residuals
    (``ritz_residual_per_pc``, ``ritz_residual_max``, and
    ``ritz_residual_tail_median`` over the trailing quarter of returned PCs) in
    ``uns[key_added]["provenance"]`` and emits a ``UserWarning`` when
    ``ritz_residual_max > ritz_warn_tol`` (set ``ritz_warn_tol=None`` to
    disable). Returns a lightweight joint :class:`anndata.AnnData` (no dense
    ``.X``) whose ``obsm[f"X_{key_added}"]``, ``varm[f"{key_added}_components"]``,
    ``var["modality"]``, and ``uns[key_added]`` plug directly into
    :func:`programfinder.tl.gica` (including ``modality_weights="balanced"``).
    """
    names, n_obs = _validate_aligned_adatas(adatas)
    if not _is_int(n_comps) or int(n_comps) < 1:
        raise ValueError(f"n_comps must be an integer >= 1, got {n_comps!r}")
    _pca.validate_method(method)
    _pca.validate_ritz_warn_tol(ritz_warn_tol)
    n_comps = int(n_comps)
    started = time.time()
    dev = resolve_device(device)
    xp, _ = _backend(dev)

    rk_map = {
        m: (residual_key[m] if isinstance(residual_key, dict) else residual_key) for m in names
    }
    blocks: dict[str, _pca.CentredOperator] = {}
    centring_residuals: dict[str, float] = {}
    for m in names:
        op = residual_operator(adatas[m], key=rk_map[m], device=dev)
        cop = _pca.CentredOperator(op)
        ones = xp.ones((n_obs, 1), dtype=xp.float32)
        centring_residuals[m] = float(
            xp.max(xp.abs(cop.rmatmat(ones))) / max(n_obs, 1)
        )
        blocks[m] = cop

    total_features = sum(blocks[m].shape[1] for m in names)
    if n_comps > min(n_obs - 1, total_features):
        raise ValueError(
            f"n_comps={n_comps} exceeds min(n_obs - 1={n_obs - 1}, n_features={total_features})"
        )

    sample_labels = (
        _lookup_obs_column(sample_key, *(adatas[m] for m in names))
        if sample_key is not None
        else None
    )
    nc_noise = int(noise_n_comps) if noise_n_comps is not None else min(100, n_comps)
    if noise_energy is None:
        noise_mean, noise_sd = _estimate_modality_noise_energies(
            blocks,
            sample_labels=sample_labels,
            noise_n_comps=nc_noise,
            n_noise=n_noise,
            oversample=oversample,
            n_power=n_power,
            pca_method=method,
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
        stacked, n_comps, oversample=oversample, n_power=n_power,
        seed=seed, xp=xp, method=method,
    )

    provenance: dict = {"centring_residual": centring_residuals}
    if check_seed is not None:
        other = _pca.randomized_pca(
            stacked, n_comps, oversample=oversample, n_power=n_power,
            seed=check_seed, xp=xp, method=fit["method"],
        )
        provenance["independent_sketch_agreement"] = {
            "check_seed": int(check_seed),
            "method": other["method"],
            **_pca.subspace_agreement(fit["scores"], other["scores"]),
        }
        del other
    ritz = _pca.score_invariant_metrics(stacked, fit["components"], fit["scores"], xp)
    provenance.update(ritz)
    _pca.warn_ritz_residuals(
        ritz, ritz_warn_tol, method=fit["method"], n_power=n_power, oversample=oversample
    )

    scores = np.asarray(fit["scores"], dtype=np.float64)
    sv = np.asarray(fit["singular_values"], dtype=np.float64)
    U_f32 = np.ascontiguousarray(scores / np.maximum(sv[None, :], 1e-12), dtype=np.float32)

    modality_var_nu = {}
    for m in names:
        proj_m = np.asarray(to_host(blocks[m].rmatmat(U_f32), xp), dtype=np.float64)
        modality_var_nu[m] = (proj_m ** 2).sum(axis=0) / noise_mean[m]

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
            "n_comps": int(scores.shape[1]),
            "weight_mode": (
                "weights" if weights is not None else (
                    "w" if w is not None else ("alpha" if alpha is not None else "default")
                )
            ),
            "residual_key": rk_map,
            "noise_n_comps": nc_noise,
            "check_seed": check_seed,
            "oversample": int(oversample),
            "sketch_rank": fit["sketch_rank"],
            "n_power": int(n_power),
            "pca_method": fit["method"],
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
# 2. Zero-prior Molecular Cross-Validation (MCV) weight sweep
# --------------------------------------------------------------------------

def _mcv_scope_metrics(
    e_r: float, e_a: float, dim: int, noise_r: float, noise_a: float,
    frob_r: float, frob_a: float, prefix: str,
) -> dict:
    fr, fa = max(frob_r, 1e-12), max(frob_a, 1e-12)
    return {
        f"rna_{prefix}_energy": e_r,
        f"atac_{prefix}_energy": e_a,
        f"rna_{prefix}_excess_nu": e_r / noise_r - dim,
        f"atac_{prefix}_excess_nu": e_a / noise_a - dim,
        f"rna_{prefix}_r2": e_r / fr,
        f"atac_{prefix}_r2": e_a / fa,
        f"rna_{prefix}_excess_r2": (e_r - dim * noise_r) / fr,
        f"atac_{prefix}_excess_r2": (e_a - dim * noise_a) / fa,
    }


def _make_mcv_splits(
    Y_rna, Y_atac, *, mode: str, seed: int, atac_mask: np.ndarray | None
):
    ss_atac, ss_rna = np.random.SeedSequence(int(seed)).spawn(2)
    if atac_mask is not None:
        peaks_tr = np.flatnonzero(atac_mask)
        peaks_te = np.flatnonzero(~atac_mask)
    else:
        rng_a = np.random.default_rng(ss_atac)
        perm_p = rng_a.permutation(Y_atac.shape[1])
        half_p = Y_atac.shape[1] // 2
        peaks_tr = np.sort(perm_p[:half_p])
        peaks_te = np.sort(perm_p[half_p:])
    X_atac_tr = Y_atac[:, peaks_tr].tocsr()
    X_atac_te = Y_atac[:, peaks_te].tocsr()

    if mode == "hybrid":
        X_rna_tr, X_rna_te = _screen.binomial_count_split(Y_rna, fit_fraction=0.5, seed=ss_rna)
    else:
        rng_r = np.random.default_rng(ss_rna)
        perm_g = rng_r.permutation(Y_rna.shape[1])
        half_g = Y_rna.shape[1] // 2
        X_rna_tr = Y_rna[:, np.sort(perm_g[:half_g])].tocsr()
        X_rna_te = Y_rna[:, np.sort(perm_g[half_g:])].tocsr()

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
    peak_block_bp: int = 1_000_000,
    chrom_key: str = "pf_chrom",
    pos_key: str = "pf_mid",
    rna_residual_key: str = "pf_residual",
    atac_residual_key: str = "pf_residual",
    min_train_gene_cells: int = 5,
    min_test_gene_cells: int = 1,
    n_noise: int = 64,
    noise_n_comps: int = 100,
    oversample: int = 20,
    n_power: int = 10,
    pca_method: str = "krylov",
    seed: int = 42,
    pca_seed: int = 0,
    device: str = "auto",
    key_added: str = "pf_mcv_weight_sweep",
    target: ad.AnnData | None = None,
) -> dict:
    """Zero-prior Molecular Cross-Validation (MCV) modality weight sweep.

    Sweeps ATAC weight ``w in [0, 1]`` in the bulk-noise-standardized joint
    residual PCA ``[sqrt(1 - w) * X_tilde_rna, sqrt(w) * X_tilde_atac]``:

    - ``mode="hybrid"`` (default): 50/50 Binomial UMI thinning for integer RNA
      counts (exact independence under Poisson; empirical thinning heuristic
      under NB overdispersion) + 50/50 disjoint ATAC peak split (alternating
      ``peak_block_bp`` genomic blocks when coordinates exist, else random).
    - ``mode="feature_split"``: 50/50 random gene split + 50/50 ATAC peak split.

    For each ``w``, evaluates held-out excess variance explained
    ``Delta R^2_m(w)`` relative to each modality's unimodal endpoint (``w=0``
    for RNA, ``w=1`` for ATAC) and selects ``recommended_w`` as the Pareto
    Utopia knee minimizing Euclidean distance to ``(100%, 100%)``.
    Uses ``pca_method`` (``"krylov"`` default or ``"power"``) for each PCA fit.
    """
    if mode not in MCV_MODES:
        raise ValueError(f"mode must be one of {MCV_MODES}, got {mode!r}")
    _pca.validate_method(pca_method, name="pca_method")
    _, n_obs = _validate_aligned_adatas({"rna": rna, "atac": atac})

    w_grid = sorted({float(v) for v in weights})
    if len(w_grid) < 2 or w_grid[0] != 0.0 or w_grid[-1] != 1.0:
        raise ValueError(
            f"weights must span [0.0, 1.0] and include both endpoints 0.0 and 1.0, got {weights!r}"
        )
    if any(not np.isfinite(v) or v < 0.0 or v > 1.0 for v in w_grid):
        raise ValueError(f"all weights must lie in [0, 1], got {weights!r}")

    ks_raw = list(eval_ks)
    if not ks_raw or not all(_is_int(k) for k in ks_raw):
        raise ValueError(f"eval_ks must be positive integers, got {eval_ks!r}")
    ks_list = sorted({int(k) for k in ks_raw})
    if ks_list[0] < 1:
        raise ValueError(f"eval_ks must be positive integers, got {eval_ks!r}")
    n_comps = ks_list[-1]
    if n_comps >= n_obs:
        raise ValueError(f"max(eval_ks)={n_comps} must be < n_obs={n_obs}")
    pk = int(primary_k) if primary_k is not None else ks_list[-1]
    if pk not in ks_list:
        raise ValueError(f"primary_k={pk} must be in eval_ks={ks_list}")

    started = time.time()
    dev = resolve_device(device)
    xp, _ = _backend(dev)

    rna_spec = _resolve_modality_spec(rna, residual_key=rna_residual_key)
    atac_spec = _resolve_modality_spec(atac, residual_key=atac_residual_key)

    sample_labels = _lookup_obs_column(sample_key, rna, atac) if sample_key is not None else None
    Z_sample = (
        _joint.sample_indicator_basis(sample_labels)
        if sample_labels is not None
        else np.zeros((n_obs, 0), dtype=np.float64)
    )
    atac_geo_mask = _resolve_feature_mask(
        atac, peak_block_bp=peak_block_bp, chrom_key=chrom_key, pos_key=pos_key
    )

    X_rna_tr, X_rna_te, X_atac_tr, X_atac_te = _make_mcv_splits(
        rna_spec["counts"], atac_spec["counts"], mode=mode, seed=seed, atac_mask=atac_geo_mask
    )
    d_rna_tr = _depth_from_counts(X_rna_tr) if mode == "hybrid" else rna_spec["depth"]
    d_rna_te = _depth_from_counts(X_rna_te) if mode == "hybrid" else rna_spec["depth"]
    # Whole-modality ATAC depth matches pp.residual_null and joint_rank_scan
    d_atac = atac_spec["depth"]

    keep_rna_tr = X_rna_tr.getnnz(axis=0) >= int(min_train_gene_cells)
    keep_atac_tr = X_atac_tr.getnnz(axis=0) >= 1
    if int(keep_rna_tr.sum()) < n_comps or int(keep_atac_tr.sum()) < n_comps:
        raise ValueError(
            f"too few expressed training features for n_comps={n_comps} "
            f"(rna={int(keep_rna_tr.sum())}, atac={int(keep_atac_tr.sum())})"
        )

    rna_tr_op = _fit_centred_operator(
        X_rna_tr[:, keep_rna_tr].tocsr(), d_rna_tr,
        model=rna_spec["model"], residual=rna_spec["residual"], clip=rna_spec["clip"],
        depth_bins=rna_spec["depth_bins"], block_size=rna_spec["block_size"],
        dispersion=rna_spec["dispersion"], device=dev,
    )
    atac_tr_op = _fit_centred_operator(
        X_atac_tr[:, keep_atac_tr].tocsr(), d_atac,
        model=atac_spec["model"], residual=atac_spec["residual"], clip=atac_spec["clip"],
        depth_bins=atac_spec["depth_bins"], block_size=atac_spec["block_size"],
        dispersion=atac_spec["dispersion"], device=dev,
    )
    del X_rna_tr, X_atac_tr

    # 1. Fit unimodal endpoints first (indexed numerically by grid position to avoid key collisions)
    bases: dict[int | str, np.ndarray] = {}
    weight_pca_methods: list[str] = [""] * len(w_grid)
    for idx_end, op_end in ((0, rna_tr_op), (len(w_grid) - 1, atac_tr_op)):
        p = _pca.randomized_pca(
            op_end, n_comps, oversample=oversample, n_power=n_power,
            seed=pca_seed, xp=xp, method=pca_method,
        )
        _pca.require_rank(
            p["scores"].shape[1], n_comps, f"mcv_weight_sweep weight={w_grid[idx_end]}"
        )
        weight_pca_methods[idx_end] = p["method"]
        sv = np.asarray(p["singular_values"], dtype=np.float64)
        Q = np.asarray(p["scores"], dtype=np.float64) / np.maximum(sv[None, :], 1e-12)
        bases[idx_end] = np.ascontiguousarray(Q, dtype=np.float32)
        del p
        _free_gpu(dev)

    max_nc = max(1, (n_obs - Z_sample.shape[1] - 4) // 2)
    nc_avoid = min(int(noise_n_comps), n_comps, max_nc)
    avoid_parts = [
        bases[0][:, :nc_avoid].astype(np.float64),
        bases[len(w_grid) - 1][:, :nc_avoid].astype(np.float64),
    ]
    if Z_sample.shape[1] > 0:
        avoid_parts.append(Z_sample)
    avoid_tr = _joint.orthonormal_basis(np.hstack(avoid_parts))
    noise_rna_tr, noise_rna_tr_sd = _joint.estimate_noise_energy(
        rna_tr_op, avoid_tr, n_noise=n_noise, seed=pca_seed
    )
    noise_atac_tr, noise_atac_tr_sd = _joint.estimate_noise_energy(
        atac_tr_op, avoid_tr, n_noise=n_noise, seed=pca_seed
    )

    # 2. Fit interior weights
    for idx, w_val in enumerate(w_grid):
        if idx in (0, len(w_grid) - 1):
            continue
        w_r = float(np.sqrt(1.0 - w_val) / np.sqrt(noise_rna_tr))
        w_a = float(np.sqrt(w_val) / np.sqrt(noise_atac_tr))
        stacked = _joint.StackedOperator([rna_tr_op, atac_tr_op], [w_r, w_a], names=("rna", "atac"))
        p = _pca.randomized_pca(
            stacked, n_comps, oversample=oversample, n_power=n_power,
            seed=pca_seed, xp=xp, method=pca_method,
        )
        _pca.require_rank(p["scores"].shape[1], n_comps, f"mcv_weight_sweep weight={w_val}")
        weight_pca_methods[idx] = p["method"]
        sv = np.asarray(p["singular_values"], dtype=np.float64)
        Q = np.asarray(p["scores"], dtype=np.float64) / np.maximum(sv[None, :], 1e-12)
        bases[idx] = np.ascontiguousarray(Q, dtype=np.float32)
        del p, stacked
        _free_gpu(dev)

    train_lams: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for idx in range(len(w_grid)):
        Qf = bases[idx]
        yr = np.asarray(to_host(rna_tr_op.rmatmat(Qf), xp), dtype=np.float64)
        ya = np.asarray(to_host(atac_tr_op.rmatmat(Qf), xp), dtype=np.float64)
        train_lams[idx] = (
            (yr ** 2).sum(axis=0) / noise_rna_tr,
            (ya ** 2).sum(axis=0) / noise_atac_tr,
        )

    rng_ctrl = np.random.default_rng(int(pca_seed) + 9999)
    bases["rand"] = np.ascontiguousarray(
        _joint.orthonormal_basis(rng_ctrl.standard_normal((n_obs, n_comps))), dtype=np.float32
    )

    del rna_tr_op, atac_tr_op
    _free_gpu(dev)

    # 3. Build TEST operators strictly on held-out split
    keep_rna_te = X_rna_te.getnnz(axis=0) >= int(min_test_gene_cells)
    keep_atac_te = X_atac_te.getnnz(axis=0) >= 1
    if not keep_rna_te.any() or not keep_atac_te.any():
        raise ValueError(
            f"no expressed held-out test features remain "
            f"(rna={int(keep_rna_te.sum())}, atac={int(keep_atac_te.sum())})"
        )
    rna_te_op = _fit_centred_operator(
        X_rna_te[:, keep_rna_te].tocsr(), d_rna_te,
        model=rna_spec["model"], residual=rna_spec["residual"], clip=rna_spec["clip"],
        depth_bins=rna_spec["depth_bins"], block_size=rna_spec["block_size"],
        dispersion=rna_spec["dispersion"], device=dev,
    )
    atac_te_op = _fit_centred_operator(
        X_atac_te[:, keep_atac_te].tocsr(), d_atac,
        model=atac_spec["model"], residual=atac_spec["residual"], clip=atac_spec["clip"],
        depth_bins=atac_spec["depth_bins"], block_size=atac_spec["block_size"],
        dispersion=atac_spec["dispersion"], device=dev,
    )
    del X_rna_te, X_atac_te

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
        frob_within_rna_te = max(frob_rna_te - float((sr ** 2).sum()), 1e-12)
        frob_within_atac_te = max(frob_atac_te - float((sa ** 2).sum()), 1e-12)
    else:
        frob_within_rna_te = np.nan
        frob_within_atac_te = np.nan

    # 4. Score every weight (and random control) via 1 pooled + 1 nested within-sample pass
    rows = []
    entries: list[tuple[int | str, str, float]] = [
        (idx, f"w_{wv:g}", wv) for idx, wv in enumerate(w_grid)
    ] + [("rand", "rand", np.nan)]
    for bkey, label, w_val in entries:
        Qf = bases[bkey]
        e_pool_rna = np.cumsum(
            (np.asarray(to_host(rna_te_op.rmatmat(Qf), xp), dtype=np.float64) ** 2).sum(axis=0)
        )
        e_pool_atac = np.cumsum(
            (np.asarray(to_host(atac_te_op.rmatmat(Qf), xp), dtype=np.float64) ** 2).sum(axis=0)
        )

        if has_samples:
            Q_w, prefix_dims = _joint.nested_project_out_qr(Qf, Z_sample)
            if Q_w.shape[1] > 0:
                Qwf = np.ascontiguousarray(Q_w, dtype=np.float32)
                e_win_rna = np.cumsum(
                    (np.asarray(to_host(rna_te_op.rmatmat(Qwf), xp), dtype=np.float64) ** 2).sum(
                        axis=0
                    )
                )
                e_win_atac = np.cumsum(
                    (np.asarray(to_host(atac_te_op.rmatmat(Qwf), xp), dtype=np.float64) ** 2).sum(
                        axis=0
                    )
                )
            else:
                e_win_rna = np.zeros(0, dtype=np.float64)
                e_win_atac = np.zeros(0, dtype=np.float64)

        alpha_val = (
            _joint.weight_to_alpha(w_val, noise_rna_tr, noise_atac_tr)
            if np.isfinite(w_val)
            else None
        )
        for k in ks_list:
            row = {
                "key": label,
                "w_atac": float(w_val) if np.isfinite(w_val) else np.nan,
                "equiv_alpha": np.nan if alpha_val is None else float(alpha_val),
                "k": int(k),
                **_mcv_scope_metrics(
                    float(e_pool_rna[k - 1]), float(e_pool_atac[k - 1]), int(k),
                    noise_rna_te, noise_atac_te, frob_rna_te, frob_atac_te, "pool",
                ),
            }
            if has_samples:
                d_w = int(prefix_dims[k - 1])
                ew_r = float(e_win_rna[d_w - 1]) if d_w > 0 else 0.0
                ew_a = float(e_win_atac[d_w - 1]) if d_w > 0 else 0.0
                row["d_within"] = d_w
                row.update(_mcv_scope_metrics(
                    ew_r, ew_a, d_w,
                    noise_rna_te, noise_atac_te, frob_within_rna_te, frob_within_atac_te, "within",
                ))
            if isinstance(bkey, int):
                lr, la = train_lams[bkey]
                tr_r, tr_a = float(lr[:k].sum()), float(la[:k].sum())
                row["train_rna_nu"] = tr_r
                row["train_atac_nu"] = tr_a
                row["train_rna_share"] = float(tr_r / max(tr_r + tr_a, 1e-12))
            else:
                row["train_rna_nu"] = np.nan
                row["train_atac_nu"] = np.nan
                row["train_rna_share"] = np.nan
            rows.append(row)

    del rna_te_op, atac_te_op, bases
    _free_gpu(dev)

    import pandas as pd

    df = pd.DataFrame(rows)
    knees: dict[str, dict[str, dict]] = {"pooled": {}}
    if has_samples:
        knees["within_sample"] = {}

    scope_cols = [("pooled", "rna_pool", "atac_pool")]
    if has_samples:
        scope_cols.append(("within_sample", "rna_within", "atac_within"))

    for k in ks_list:
        mask_k = (df["k"] == k) & (df["key"] != "rand")
        sub = df.loc[mask_k].sort_values("w_atac")
        w_arr = sub["w_atac"].to_numpy(dtype=np.float64)
        for sc_name, r_pfx, a_pfx in scope_cols:
            r_vals = sub[f"{r_pfx}_excess_r2"].to_numpy(dtype=np.float64)
            a_vals = sub[f"{a_pfx}_excess_r2"].to_numpy(dtype=np.float64)
            knees[sc_name][str(k)] = _joint.find_pareto_knee(w_arr, r_vals, a_vals)
            r_max, a_max = float(r_vals[0]), float(a_vals[-1])
            df.loc[df["k"] == k, f"{r_pfx}_pct"] = (
                100.0 * df.loc[df["k"] == k, f"{r_pfx}_excess_r2"] / r_max
                if r_max > 1e-12
                else np.nan
            )
            df.loc[df["k"] == k, f"{a_pfx}_pct"] = (
                100.0 * df.loc[df["k"] == k, f"{a_pfx}_excess_r2"] / a_max
                if a_max > 1e-12
                else np.nan
            )

    primary_scope = "within_sample" if has_samples else "pooled"
    primary_knee = knees[primary_scope][str(pk)]
    if primary_knee.get("used_minmax_fallback"):
        warnings.warn(
            f"non-positive unimodal excess variance at primary_k={pk} ({primary_scope}); "
            "recommended_w fell back to min-max Utopia scaling and retention percentages are NaN.",
            UserWarning,
            stacklevel=2,
        )
    rec_w = float(primary_knee["w_utopia"])
    rec_alpha = _joint.weight_to_alpha(rec_w, noise_rna_tr, noise_atac_tr)

    out = {
        "mode": mode,
        "weights": np.asarray(w_grid, dtype=np.float64),
        "eval_ks": np.asarray(ks_list, dtype=np.int64),
        "primary_k": int(pk),
        "primary_scope": primary_scope,
        "recommended_w": rec_w,
        "recommended_alpha": rec_alpha,
        "knees": knees,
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
        "table": _df_to_arrays(df),
        "params": {
            "mode": mode,
            "sample_key": sample_key,
            "atac_split_mode": "alternating_blocks" if atac_geo_mask is not None else "random",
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
            "pca_method": (
                weight_pca_methods[0] if len(set(weight_pca_methods)) == 1 else "mixed"
            ),
            "pca_method_requested": pca_method,
            "pca_methods_by_weight": weight_pca_methods,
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
# 3. Shared PCA rank-scan engine (unimodal rank_scan + multi-modal joint_rank_scan)
# --------------------------------------------------------------------------

def _validate_rank_candidates(candidates) -> list[int]:
    cand_raw = list(candidates)
    if not cand_raw or not all(_is_int(k) for k in cand_raw):
        raise ValueError(f"candidates must be integers >= 2, got {candidates!r}")
    cand_list = sorted({int(k) for k in cand_raw})
    if cand_list[0] < 2:
        raise ValueError(f"candidates must be integers >= 2, got {candidates!r}")
    return cand_list


def _run_rank_scan(
    modalities: list[dict],
    candidates,
    *,
    n_obs: int,
    n_folds: int,
    library,
    qc_raw: np.ndarray | None,
    spline_knots: int,
    scopes,
    selection_scope: str,
    n_permutations: int,
    plateau_gain: float,
    oversample: int,
    n_power: int,
    pca_method: str,
    seed: int,
    pca_seed: int,
    device: str,
) -> dict:
    """Shared cross-validated feature-half prefix-CCA rank-scan engine.

    Each entry in ``modalities`` is a dict with keys ``name``, ``spec``,
    ``weight``, and ``geo_mask`` (either a boolean array or ``None`` for a
    per-fold random 50/50 split).
    """
    cand_list = _validate_rank_candidates(candidates)
    max_rank = cand_list[-1]

    if not _is_int(n_folds) or int(n_folds) < 2:
        raise ValueError(f"n_folds must be an integer >= 2, got {n_folds!r}")
    n_folds = int(n_folds)
    if float(plateau_gain) <= 0.0:
        raise ValueError(f"plateau_gain must be > 0, got {plateau_gain!r}")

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
    _pca.validate_method(pca_method, name="pca_method")

    dev = resolve_device(device)
    xp, _ = _backend(dev)

    splits = _joint.stratified_kfold_splits(
        library if library is not None else n_obs, n_folds, seed=seed
    )
    min_test = min(len(test) for _, test in splits)
    min_train = min(len(train) for train, _ in splits)
    if max_rank >= min_train or 2 * max_rank > min_test:
        raise ValueError(
            f"max(candidates)={max_rank} requires train size > {max_rank} (got {min_train}) "
            f"and test size >= {2 * max_rank} (got {min_test})"
        )

    qc_expanded = None
    if qc_raw is not None:
        qc_centered = _joint.group_center(qc_raw, library)
        qc_expanded = _joint.spline_expand(qc_centered, n_knots=spline_knots)

    edges = np.cumsum([0] + [int(m["spec"]["counts"].shape[1]) for m in modalities], dtype=np.int64)
    mod_slices = [slice(int(lo), int(hi)) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]

    count_rows = []
    spectra_rows = []
    fold_singular_values = []
    fold_pca_methods = []

    for fold, (train, test) in enumerate(splits):
        tr_ops = []
        frozens = []
        for m in modalities:
            sp = m["spec"]
            op_tr, frozen = _fit_centred_operator(
                sp["counts"][train], sp["depth"][train],
                model=sp["model"], residual=sp["residual"], clip=sp["clip"],
                depth_bins=sp["depth_bins"], block_size=sp["block_size"],
                dispersion=sp["dispersion"], device=dev, return_frozen=True,
            )
            tr_ops.append(op_tr)
            frozens.append(frozen)

        pca_op = (
            tr_ops[0]
            if len(tr_ops) == 1
            else _joint.StackedOperator(
                tr_ops, [m["weight"] for m in modalities], names=[m["name"] for m in modalities]
            )
        )
        pca = _pca.randomized_pca(
            pca_op, max_rank, oversample=oversample, n_power=n_power,
            seed=pca_seed, xp=xp, method=pca_method,
        )
        V = np.asarray(pca["components"], dtype=np.float64).T
        _pca.require_rank(V.shape[1], max_rank, f"rank_scan fold {fold}")
        fold_pca_methods.append(pca["method"])
        fold_singular_values.append(np.asarray(pca["singular_values"], dtype=np.float64))
        del tr_ops, pca_op, pca
        _free_gpu(dev)

        rng_f = np.random.default_rng(np.random.SeedSequence([int(seed), fold]))
        half_scores = np.zeros((len(test), 2 * max_rank), dtype=np.float64)
        for m, sl, frozen in zip(modalities, mod_slices, frozens, strict=True):
            sp = m["spec"]
            n_feat = int(sp["counts"].shape[1])
            if m["geo_mask"] is not None:
                mask = m["geo_mask"]
            else:
                mask = np.zeros(n_feat, dtype=bool)
                mask[rng_f.permutation(n_feat)[: n_feat // 2]] = True
            proj = _project_heldout_halves(
                sp["counts"][test], sp["depth"][test], V[sl], mask, frozen, device=dev, xp=xp
            )
            half_scores += m["weight"] * proj

        za, zb = np.split(half_scores, 2, axis=1)
        lib_test = library[test] if library is not None else None
        qc_test = qc_expanded[test] if qc_expanded is not None else None

        for scope_idx, scope in enumerate(scopes_t):
            qa, qb, group_idx, nuis = _joint.prepare_feature_half_qr(
                za, zb, qc=qc_test, library=lib_test, scope=scope
            )
            spec_list = _joint.prefix_cca_spectra(
                qa,
                qb,
                group_idx,
                cand_list,
                n_permutations=n_permutations,
                seed=np.random.SeedSequence([int(seed), fold, scope_idx]),
                nuisance_basis=nuis,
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
            mean_by_k.index.to_numpy(), mean_by_k.to_numpy(), plateau_gain=plateau_gain
        )

    sel = selections[selection_scope]
    selected_rank = int(sel["inferred_rank"])
    if not sel["plateau_found"]:
        warnings.warn(
            f"no rank plateau detected up to max(candidates)={max_rank} "
            f"(gain stayed >= {plateau_gain}); consider scanning higher candidates.",
            UserWarning,
            stacklevel=3,
        )
    if selected_rank == 0:
        warnings.warn(
            f"selected_rank is 0 under scope={selection_scope!r} (no reproducible directions "
            "exceeded the permutation null cutoff).",
            UserWarning,
            stacklevel=3,
        )

    return {
        "candidates": np.asarray(cand_list, dtype=np.int64),
        "selection_scope": selection_scope,
        "selected_rank": selected_rank,
        "scopes": selections,
        "counts": _df_to_arrays(counts_df),
        "spectra": _df_to_arrays(spectra_df),
        "fold_singular_values": np.asarray(fold_singular_values, dtype=np.float64),
        "params": {
            "n_folds": n_folds,
            "spline_knots": int(spline_knots),
            "scopes": list(scopes_t),
            "selection_scope": selection_scope,
            "n_permutations": int(n_permutations),
            "plateau_gain": float(plateau_gain),
            "oversample": int(oversample),
            "n_power": int(n_power),
            "pca_method": (
                fold_pca_methods[0] if len(set(fold_pca_methods)) == 1 else "mixed"
            ),
            "pca_method_requested": pca_method,
            "pca_methods_by_fold": fold_pca_methods,
            "seed": int(seed),
            "pca_seed": int(pca_seed),
            "device": dev,
        },
    }


def _extract_qc_matrix(qc_keys, *adatas: ad.AnnData) -> np.ndarray | None:
    if qc_keys is None or len(qc_keys) == 0:
        return None
    cols = []
    for col in qc_keys:
        vals = np.asarray(_lookup_obs_column(col, *adatas), dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"QC covariate {col!r} contains non-finite values")
        cols.append(vals[:, None])
    return np.hstack(cols)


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
    rna_residual_key: str = "pf_residual",
    atac_residual_key: str = "pf_residual",
    n_noise: int = 64,
    noise_n_comps: int = 100,
    oversample: int = 20,
    n_power: int = 10,
    pca_method: str = "krylov",
    seed: int = 0,
    pca_seed: int = 0,
    device: str = "auto",
    key_added: str = "pf_joint_rank_scan",
    target: ad.AnnData | None = None,
) -> dict:
    """Select joint PCA rank via held-out feature-half prefix CCA vs. permutation null.

    Uses ``pca_method`` (``"krylov"`` default or ``"power"``) for noise-energy
    and per-fold PCA fits. When ``noise_energy`` is omitted, fixed modality
    weights are estimated once on the full cohort before fold cross-validation.
    """
    _pca.validate_method(pca_method, name="pca_method")
    _, n_obs = _validate_aligned_adatas({"rna": rna, "atac": atac})
    started = time.time()
    dev = resolve_device(device)

    group_key = library_key if library_key is not None else sample_key
    library = _lookup_obs_column(group_key, rna, atac) if group_key is not None else None
    qc_raw = _extract_qc_matrix(qc_keys, rna, atac)

    rna_spec = _resolve_modality_spec(rna, residual_key=rna_residual_key)
    atac_spec = _resolve_modality_spec(atac, residual_key=atac_residual_key)
    cand_list = _validate_rank_candidates(candidates)
    atac_geo_mask = _resolve_feature_mask(
        atac, peak_block_bp=peak_block_bp, chrom_key=chrom_key, pos_key=pos_key
    )
    atac_split_mode = "alternating_blocks" if atac_geo_mask is not None else "random"
    max_cand = cand_list[-1]

    if noise_energy is None:
        rna_full = _pca.CentredOperator(residual_operator(rna, key=rna_residual_key, device=dev))
        atac_full = _pca.CentredOperator(residual_operator(atac, key=atac_residual_key, device=dev))
        noise_mean, noise_sd = _estimate_modality_noise_energies(
            {"rna": rna_full, "atac": atac_full},
            sample_labels=library,
            noise_n_comps=min(int(noise_n_comps), max_cand),
            n_noise=n_noise,
            oversample=oversample,
            n_power=n_power,
            pca_method=pca_method,
            seed=pca_seed,
        )
        del rna_full, atac_full
        _free_gpu(dev)
    else:
        noise_mean = {"rna": float(noise_energy["rna"]), "atac": float(noise_energy["atac"])}
        noise_sd = {"rna": np.nan, "atac": np.nan}

    resolved = _joint.resolve_joint_weights(noise_mean, w=w, alpha=alpha, weights=weights)

    core = _run_rank_scan(
        [
            {
                "name": "rna", "spec": rna_spec,
                "weight": resolved["block_weights"]["rna"], "geo_mask": None,
            },
            {
                "name": "atac", "spec": atac_spec,
                "weight": resolved["block_weights"]["atac"], "geo_mask": atac_geo_mask,
            },
        ],
        cand_list,
        n_obs=n_obs,
        n_folds=n_folds,
        library=library,
        qc_raw=qc_raw,
        spline_knots=spline_knots,
        scopes=scopes,
        selection_scope=selection_scope,
        n_permutations=n_permutations,
        plateau_gain=plateau_gain,
        oversample=oversample,
        n_power=n_power,
        pca_method=pca_method,
        seed=seed,
        pca_seed=pca_seed,
        device=dev,
    )

    out = {
        **core,
        "noise_energy": noise_mean,
        "noise_energy_sd": noise_sd,
        "weights": resolved["block_weights"],
        "w": resolved["w"],
        "alpha": resolved["alpha"],
        "params": {
            **core["params"],
            "library_key": group_key,
            "qc_keys": list(qc_keys) if qc_keys is not None else [],
            "peak_block_bp": int(peak_block_bp),
            "atac_split_mode": atac_split_mode,
            "rna_clip": rna_spec["clip"],
            "atac_clip": atac_spec["clip"],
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
    residual_key: str = "pf_residual",
    oversample: int = 20,
    n_power: int = 10,
    pca_method: str = "krylov",
    seed: int = 0,
    pca_seed: int = 0,
    device: str = "auto",
    key_added: str = "pf_rank_scan",
) -> dict:
    """Select unimodal PCA rank via held-out feature-half prefix CCA vs. permutation null.

    Uses ``pca_method`` (``"krylov"`` default or ``"power"``) for per-fold PCA fits.
    Stores the result dictionary in ``adata.uns[key_added]`` and returns it.
    """
    if split_mode not in ("auto", "random", "alternating_blocks"):
        raise ValueError(
            f"split_mode must be 'auto', 'random', or 'alternating_blocks', got {split_mode!r}"
        )
    started = time.time()
    group_key = library_key if library_key is not None else sample_key
    library = _lookup_obs_column(group_key, adata) if group_key is not None else None
    qc_raw = _extract_qc_matrix(qc_keys, adata)
    spec = _resolve_modality_spec(adata, residual_key=residual_key)

    geo_mask = None
    want_geo = split_mode == "alternating_blocks" or (
        split_mode == "auto" and spec["model"] == "bernoulli"
    )
    if want_geo:
        geo_mask = _resolve_feature_mask(
            adata, peak_block_bp=peak_block_bp, chrom_key=chrom_key, pos_key=pos_key
        )
        if split_mode == "alternating_blocks" and geo_mask is None:
            raise ValueError(
                "split_mode='alternating_blocks' requires genomic coordinates "
                f"({chrom_key!r}, {pos_key!r})"
            )
    used_split_mode = "alternating_blocks" if geo_mask is not None else "random"

    core = _run_rank_scan(
        [{"name": "mod0", "spec": spec, "weight": 1.0, "geo_mask": geo_mask}],
        candidates,
        n_obs=int(adata.n_obs),
        n_folds=n_folds,
        library=library,
        qc_raw=qc_raw,
        spline_knots=spline_knots,
        scopes=scopes,
        selection_scope=selection_scope,
        n_permutations=n_permutations,
        plateau_gain=plateau_gain,
        oversample=oversample,
        n_power=n_power,
        pca_method=pca_method,
        seed=seed,
        pca_seed=pca_seed,
        device=device,
    )

    out = {
        **core,
        "params": {
            **core["params"],
            "model": spec["model"],
            "residual": spec["residual"],
            "library_key": group_key,
            "qc_keys": list(qc_keys) if qc_keys is not None else [],
            "peak_block_bp": int(peak_block_bp),
            "split_mode": used_split_mode,
            "clip": spec["clip"],
        },
        "runtime_s": round(time.time() - started, 2),
    }
    adata.uns[key_added] = out
    return out
