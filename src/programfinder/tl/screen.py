"""Rank screening for feature-space ICA on AnnData.

    pf.pp.residual_null(adata, model="nb", clip="auto")
    pf.tl.rank_screen(adata, ranks=[10, 20, 30, 50, 75])
    pf.get.rank_screen_table(adata)                             # one row per rank
    pf.get.screen_table(adata, rank=50)                         # one row per IC
    pf.pl.rank_screen(adata)
"""

from __future__ import annotations

import numbers
import time
import warnings
from functools import partial

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from .. import _feature_split, _joint, _pca, _screen, _stability
from .._backend import _backend, resolve_device, to_host
from .._basis import CONTRASTS, feature_ica
from .._residual import BernoulliResidualOperator, NBResidualOperator
from ..pp import _counts, residual_operator
from . import joint as tl_joint
from .decomposition import _span

__all__ = ["RANK_SCREEN_METHODS", "feature_split_glm", "joint_rank_screen", "rank_screen"]

RANK_SCREEN_METHODS = ("glm", "cross_split", "both")


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _per_modality_option(val, mod_names: list[str], name: str) -> dict:
    """Resolve a scalar or per-modality dict option across ``mod_names``."""
    if isinstance(val, dict):
        missing = [m for m in mod_names if m not in val]
        if missing:
            raise KeyError(f"{name} dict is missing modalities {missing!r}")
        return {m: val[m] for m in mod_names}
    return {m: val for m in mod_names}


def _sample_shared_null_feats(
    cand_f: np.ndarray,
    mask_a: np.ndarray,
    null_max_features: int,
    shared_null_feats: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Select a shared feature subset across CV folds capped at ``null_max_features``."""
    was_capped = False
    if shared_null_feats is None:
        cap = int(null_max_features)
        c_a = cand_f[~mask_a[cand_f]]
        c_b = cand_f[mask_a[cand_f]]
        cap_a, cap_b = (cap + 1) // 2, cap // 2
        if cap_a < c_a.size or cap_b < c_b.size:
            was_capped = True
            pa = (
                rng.choice(c_a, size=min(cap_a, c_a.size), replace=False)
                if cap_a > 0 and c_a.size > 0
                else np.zeros(0, dtype=np.int64)
            )
            pb = (
                rng.choice(c_b, size=min(cap_b, c_b.size), replace=False)
                if cap_b > 0 and c_b.size > 0
                else np.zeros(0, dtype=np.int64)
            )
            shared_null_feats = np.sort(np.concatenate([pa, pb])).astype(np.int64)
    if shared_null_feats is not None:
        null_idx = np.intersect1d(cand_f, shared_null_feats)
        if null_idx.size < cand_f.size:
            was_capped = True
        return null_idx, shared_null_feats, was_capped
    return cand_f, shared_null_feats, was_capped


def _encode_covariates(adata, covariates_key, *, extra_adatas=()):
    """Build a numeric ``(n_obs, p_cov)`` covariate matrix from ``adata.obs``."""
    if covariates_key is None:
        return None
    import pandas as pd

    sources = (adata, *extra_adatas)
    keys = [covariates_key] if isinstance(covariates_key, str) else list(covariates_key)
    blocks = []
    for col in keys:
        series = None
        for src in sources:
            if col in src.obs:
                series = src.obs[col]
                break
        if series is None:
            raise KeyError(f"covariate {col!r} not found in adata.obs")
        if series.isna().any():
            raise ValueError(f"covariate {col!r} contains missing values")
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            vals = series.to_numpy(dtype=np.float64)[:, None]
            if not np.isfinite(vals).all():
                raise ValueError(f"covariate {col!r} contains non-finite values")
            blocks.append(vals)
        else:
            if isinstance(series.dtype, pd.CategoricalDtype):
                series = series.cat.remove_unused_categories()
            dummies = pd.get_dummies(series, drop_first=True, dtype=np.float64)
            if dummies.shape[1] > 0:
                blocks.append(dummies.to_numpy(dtype=np.float64))
    return np.hstack(blocks) if blocks else None


def _require_residual_spec(adata, residual_key):
    if residual_key not in adata.uns:
        raise KeyError(f"adata.uns[{residual_key!r}] not found; run pp.residual_null first")
    return adata.uns[residual_key]


def _pca_sketch_params_from_dict(pca_params):
    if not pca_params:
        return 20, 10, "krylov"
    # Legacy fits written before Block Krylov have params (e.g. n_power) without pca_method.
    method = str(pca_params.get("pca_method", "power"))
    default_power = 10 if method == "krylov" else 7
    return (
        int(pca_params.get("oversample", 20)),
        int(pca_params.get("n_power", default_power)),
        method,
    )


def _pca_sketch_params(adata, use_key):
    pca_params = (
        adata.uns[use_key].get("params", {})
        if use_key in adata.uns and isinstance(adata.uns[use_key], dict)
        else {}
    )
    return _pca_sketch_params_from_dict(pca_params)


def _build_part_residual_operator(adata, counts_part, *, residual_key, res_spec, device, rows=None):
    """Build an independent residual operator on a cell-split partition.

    Inherits the recorded residual settings (model, residual type, depth bins,
    block size, clip, and fixed-vs-MoM dispersion) while re-estimating feature
    null parameters strictly on ``counts_part`` so partitions share no
    information.
    """
    model = res_spec["model"]
    res_type = res_spec.get("residual", "pearson")
    depth_bins = res_spec.get("depth_bins", 256)
    depth_bins = None if depth_bins is None else int(depth_bins)
    block_size = int(res_spec.get("block_size", 512))
    clip = res_spec.get("clip")
    depth_col = f"{residual_key}_depth"

    if model == "bernoulli":
        depths = np.asarray(adata.obs[depth_col], dtype=np.float64)
        if rows is not None:
            depths = depths[rows]
        return BernoulliResidualOperator(
            counts_part,
            depths=depths,
            depth_bins=depth_bins,
            block_size=block_size,
            device=device,
            clip=clip,
            residual=res_type,
        )

    if rows is not None and res_spec.get("depth_key") is not None and depth_col in adata.obs:
        d = np.asarray(adata.obs[depth_col], dtype=np.float64)[rows]
        sf = d / d.mean()
    else:
        depth = np.maximum(np.asarray(counts_part.sum(axis=1)).ravel().astype(np.float64), 1.0)
        sf = depth / depth.mean()

    disp_spec = None
    if model == "nb":
        disp_col = f"{residual_key}_dispersion"
        if disp_col in adata.var:
            arr = np.asarray(adata.var[disp_col], dtype=np.float64)
            disp_spec = float(arr[0]) if arr.size and np.ptp(arr) == 0.0 else "mom"

    return NBResidualOperator(
        counts_part,
        size_factors=sf,
        depth_bins=depth_bins,
        block_size=block_size,
        device=device,
        clip=clip,
        residual=res_type,
        dispersion=disp_spec,
    )


def _run_cross_split_screen(
    adata,
    ranks_list,
    *,
    residual_key,
    res_spec,
    use_key,
    layer,
    contrast,
    n_splits,
    min_r,
    seed,
    device,
    max_sweeps,
    threshold,
    schedule_seed,
    max_iter,
    tol,
):
    """Run Cell-Split Cross-Projection ICA across ``ranks_list``."""
    n_obs = int(adata.n_obs)
    n_half = n_obs // 2
    max_r = ranks_list[-1]

    use_layer = res_spec["layer"] if layer is None else layer
    counts_csr = _counts(adata, use_layer).tocsr()
    oversample, n_power, pca_method = _pca_sketch_params(adata, use_key)
    xp, _ = _backend(device)
    ica_kw = {
        "contrast": contrast,
        "use_gpu": device == "gpu",
        "max_sweeps": max_sweeps,
        "threshold": threshold,
        "schedule_seed": schedule_seed,
        "max_iter": max_iter,
        "tol": tol,
    }

    def _fit_half(rows, half_seed):
        op = _pca.CentredOperator(
            _build_part_residual_operator(
                adata,
                counts_csr[rows],
                residual_key=residual_key,
                res_spec=res_spec,
                device=device,
                rows=rows,
            )
        )
        pca = _pca.randomized_pca(
            op, max_r, oversample=oversample, n_power=n_power,
            seed=half_seed, xp=xp, method=pca_method,
        )
        _pca.require_rank(pca["singular_values"], max_r, "rank_screen cross-split half")
        return (
            op,
            np.asarray(pca["scores"], dtype=np.float64),
            np.asarray(pca["components"], dtype=np.float64),
        )

    r_sym_by_rank = {r: np.empty((n_splits, r), dtype=np.float64) for r in ranks_list}
    r_min_by_rank = {r: np.empty((n_splits, r), dtype=np.float64) for r in ranks_list}

    rng = np.random.default_rng(seed)
    for s in range(n_splits):
        perm = rng.permutation(n_obs)
        seed_a, seed_b = int(seed) + 2 * s, int(seed) + 2 * s + 1
        op_a, scores_a, comps_a = _fit_half(perm[:n_half], seed_a)
        op_b, scores_b, comps_b = _fit_half(perm[n_half:], seed_b)

        # Project each half onto the opposite PCA basis once at max_r (2 matmats/split).
        proj_pca_ba = _screen.cross_project_pca(op_b, comps_a)
        proj_pca_ab = _screen.cross_project_pca(op_a, comps_b)
        del op_a, op_b

        for r in ranks_list:
            fit_a = feature_ica(scores_a[:, :r], comps_a[:r], seed=seed_a, **ica_kw)
            fit_b = feature_ica(scores_b[:, :r], comps_b[:r], seed=seed_b, **ica_kw)
            proj_ba = proj_pca_ba[:, :r] @ fit_a["score_to_activity"]
            proj_ab = proj_pca_ab[:, :r] @ fit_b["score_to_activity"]
            matched = _screen.cross_split_match(
                fit_a["activities"], fit_b["activities"], proj_ba, proj_ab
            )
            r_sym_by_rank[r][s] = matched["r_sym"]
            r_min_by_rank[r][s] = matched["r_min"]

    per_rank_cs = {}
    summaries_cs = []
    for r in ranks_list:
        r_sym = r_sym_by_rank[r]
        r_min = r_min_by_rank[r]
        mean_r_sym = r_sym.mean(axis=0)
        n_pass_splits = (r_sym >= min_r).sum(axis=1).astype(np.float64)
        summary_r = {
            "rank": int(r),
            "n_cross_split_pass": float(n_pass_splits.mean()),
            "n_cross_split_pass_std": float(n_pass_splits.std()),
            "frac_cross_split_pass": float(n_pass_splits.mean() / r),
            "median_cross_split_r": float(np.median(r_sym)),
            "min_cross_split_r": float(mean_r_sym.min()),
        }
        per_rank_cs[str(r)] = {
            "cross_split_r_sym": r_sym,
            "cross_split_r_min": r_min,
            "cross_split_mean_r_sym": mean_r_sym,
            "cross_split_std_r_sym": r_sym.std(axis=0),
            "cross_split_mean_r_min": r_min.mean(axis=0),
            "cross_split_pass": mean_r_sym >= min_r,
            "summary": summary_r,
        }
        summaries_cs.append(summary_r)

    summary_arrays = {
        col: np.asarray([s[col] for s in summaries_cs]) for col in summaries_cs[0]
    }
    n_pass_arr = np.asarray(summary_arrays["n_cross_split_pass"], dtype=np.float64)
    n_plateau = float(n_pass_arr.max())
    plateau_rank = int(ranks_list[int(np.argmax(n_pass_arr == n_plateau))])
    return per_rank_cs, summary_arrays, plateau_rank, n_plateau


def _run_feature_split_rank_screen(
    adata,
    ranks_list,
    *,
    residual_key,
    res_spec,
    use_key,
    layer,
    contrast,
    family,
    link,
    dispersion,
    size_factors_key,
    depth_key,
    sample_key,
    covariates_key,
    cv_folds,
    scope,
    split_mode,
    half_a,
    peak_block_bp,
    chrom_key,
    pos_key,
    min_feature_nuclei,
    m_union,
    chunk_features,
    alpha,
    min_abs_coef,
    min_hits,
    null,
    null_max_features,
    seed,
    dev,
    max_sweeps,
    threshold,
    schedule_seed,
    max_iter,
    tol,
    glm_tol,
    glm_max_iter,
):
    """Hoisted held-out CV feature-split joint GLM rank screen across ``ranks_list``."""
    if not _is_int(cv_folds) or int(cv_folds) < 2:
        raise ValueError(f"cv_folds must be an integer >= 2 for feature_split, got {cv_folds!r}")
    cv_folds = int(cv_folds)
    if scope not in ("top_union", "all"):
        raise ValueError(f"scope must be 'top_union' or 'all', got {scope!r}")
    if null and null_max_features is not None and int(null_max_features) < 1:
        raise ValueError(f"null_max_features must be >= 1, got {null_max_features!r}")

    n_obs, n_vars = int(adata.n_obs), int(adata.n_vars)
    max_r = ranks_list[-1]
    use_gpu = dev == "gpu"

    model = str(res_spec["model"])
    fam = ("binomial" if model == "bernoulli" else "nb") if family == "auto" else family
    if link is not None and fam != "binomial":
        raise ValueError(f"link only applies to family='binomial', got family={fam!r}")
    lnk = ("cloglog" if fam == "binomial" else None) if link is None else link

    is_auto_disp = isinstance(dispersion, str) and dispersion == "auto"
    if fam != "nb":
        disp = None
    elif is_auto_disp:
        disp = "glmgampoi"
    else:
        disp = dispersion

    samples = None
    if sample_key is not None:
        if sample_key not in adata.obs:
            raise KeyError(f"sample_key {sample_key!r} not found in adata.obs")
        samples = adata.obs[sample_key].astype(str).to_numpy()
    covariates = _encode_covariates(adata, covariates_key)

    folds = _joint.stratified_kfold_splits(
        samples if samples is not None else n_obs, cv_folds, seed=seed
    )
    min_tr = min(tr.size for tr, _ in folds)
    max_cv_rank = min(min_tr - 1, n_vars - 1)
    if max_r > max_cv_rank:
        raise ValueError(
            f"feature_split CV requires max(ranks) <= min(min_train_obs - 1, n_vars - 1) "
            f"({max_cv_rank}), got max(ranks)={max_r} for shape {adata.shape}"
        )

    mask_a, used_split_mode = _resolve_split_mask(
        adata,
        model=model,
        split_mode=split_mode,
        half_a=half_a,
        peak_block_bp=peak_block_bp,
        chrom_key=chrom_key,
        pos_key=pos_key,
        seed=seed,
    )

    use_layer = res_spec["layer"] if layer is None else layer
    raw_u = _counts(adata, use_layer)
    Y_csr = (
        raw_u
        if (sparse.isspmatrix_csr(raw_u) and raw_u.dtype == np.float32)
        else sparse.csr_matrix(raw_u, dtype=np.float32)
    )

    min_nuc = (
        (min(100, max(1, n_obs // 20)) if fam == "nb" else 0)
        if min_feature_nuclei is None
        else int(min_feature_nuclei)
    )

    spec_depth_key = res_spec.get("depth_key")
    if depth_key is not None:
        depth = np.asarray(adata.obs[depth_key], dtype=np.float64)
    elif size_factors_key is not None:
        depth = np.asarray(adata.obs[size_factors_key], dtype=np.float64)
    elif spec_depth_key is not None and spec_depth_key in adata.obs:
        depth = np.asarray(adata.obs[spec_depth_key], dtype=np.float64)
    elif f"{residual_key}_depth" in adata.obs:
        depth = np.asarray(adata.obs[f"{residual_key}_depth"], dtype=np.float64)
    else:
        depth = np.maximum(np.asarray(Y_csr.sum(axis=1)).ravel().astype(np.float64), 1.0)

    u_spec = tl_joint._resolve_modality_spec(adata, residual_key=residual_key)
    if layer is not None:
        u_spec = dict(u_spec)
        u_spec["counts"] = _counts(adata, use_layer).tocsr()
        if res_spec.get("depth_key") is None:
            u_spec["depth"] = np.maximum(
                np.asarray(u_spec["counts"].sum(axis=1)).ravel().astype(np.float64), 1.0
            )
    oversample, n_power, pca_method = _pca_sketch_params(adata, use_key)

    # 1. Full-data PCA up to max_r (reuse stored use_key when compatible, else fit once)
    comp_key = f"{use_key}_components"
    can_reuse = (
        layer is None
        and use_key in adata.uns
        and f"X_{use_key}" in adata.obsm
        and comp_key in adata.varm
        and adata.varm[comp_key].shape[1] >= max_r
        and adata.uns[use_key].get("params", {}).get("residual_key", residual_key) == residual_key
    )
    if can_reuse:
        scores_full, comps_full = _span(adata, use_key, max_r)
    else:
        op_full = (
            _pca.CentredOperator(residual_operator(adata, key=residual_key, device=dev))
            if layer is None
            else tl_joint._fit_centred_operator(
                u_spec["counts"], u_spec["depth"],
                model=u_spec["model"], residual=u_spec["residual"], clip=u_spec["clip"],
                depth_bins=u_spec["depth_bins"], block_size=u_spec["block_size"],
                dispersion=u_spec["dispersion"], device=dev, return_frozen=False,
            )
        )
        pca_full = _pca.randomized_pca(
            op_full, max_r, oversample=oversample, n_power=n_power,
            seed=int(seed), xp=op_full._xp, method=pca_method,
        )
        scores_full = np.asarray(pca_full["scores"], dtype=np.float64)
        comps_full = np.asarray(pca_full["components"], dtype=np.float64)
        _pca.require_rank(pca_full["singular_values"], max_r, "rank_screen feature-split full PCA")
        del op_full, pca_full
        tl_joint._free_gpu(dev)

    # 2. Hoist per-fold training PCA and held-out feature-half projections once at max_r
    fold_cache = []
    tested_union = np.zeros(n_vars, dtype=bool)
    for f_idx, (tr_idx, te_idx) in enumerate(folds):
        op_tr, fr_u = tl_joint._fit_centred_operator(
            u_spec["counts"][tr_idx], u_spec["depth"][tr_idx],
            model=u_spec["model"], residual=u_spec["residual"], clip=u_spec["clip"],
            depth_bins=u_spec["depth_bins"], block_size=u_spec["block_size"],
            dispersion=u_spec["dispersion"], device=dev, return_frozen=True,
        )
        pca_tr = _pca.randomized_pca(
            op_tr, max_r, oversample=oversample, n_power=n_power,
            seed=int(seed) + f_idx, xp=op_tr._xp, method=pca_method,
        )
        P_tr = np.asarray(pca_tr["components"], dtype=np.float64)
        Z_tr = np.asarray(pca_tr["scores"], dtype=np.float64)
        _pca.require_rank(pca_tr["singular_values"], max_r, f"rank_screen CV fold {f_idx}")
        del op_tr, pca_tr
        tl_joint._free_gpu(dev)

        op_te, alive_u = tl_joint._build_heldout_operator(
            u_spec["counts"][te_idx], u_spec["depth"][te_idx], fr_u, device=dev
        )
        if op_te is None:
            raise ValueError(f"CV fold {f_idx}: no training-alive features remain")
        Q_a, Q_b = _feature_split.project_feature_halves(op_te, P_tr[:, alive_u], mask_a[alive_u])
        del op_te
        tl_joint._free_gpu(dev)

        Y_te, det_te = _slice_fold_counts(
            Y_csr, te_idx, keep_csr=(scope == "top_union"), is_binomial=(fam == "binomial")
        )
        min_nuc_f = (
            0 if min_nuc == 0 else max(1, round(min_nuc * (te_idx.size / float(n_obs))))
        )
        tested_f = det_te >= min_nuc_f
        tested_idx_f = np.flatnonzero(tested_f)
        if tested_idx_f.size == 0:
            raise ValueError(
                f"CV fold {f_idx}: no features pass scaled min_feature_nuclei={min_nuc_f}"
            )
        tested_union |= tested_f
        fold_cache.append({
            "tr_idx": tr_idx,
            "te_idx": te_idx,
            "Z_tr": Z_tr,
            "P_tr": P_tr,
            "Q_a": Q_a,
            "Q_b": Q_b,
            "Y_te": Y_te,
            "tested_f": tested_f,
            "tested_idx_f": tested_idx_f,
            "depth_te": depth[te_idx],
            "samp_te": samples[te_idx] if samples is not None else None,
            "cov_te": covariates[te_idx] if covariates is not None else None,
        })

    n_genome_union = int(tested_union.sum())
    fit_fn = partial(
        _feature_split.fit_feature_split_glm,
        family=fam,
        link=lnk,
        dispersion=disp,
        chunk_features=chunk_features,
        max_iter=glm_max_iter,
        tol=glm_tol,
        device=dev,
    )
    ica_kw = {
        "contrast": contrast,
        "use_gpu": use_gpu,
        "max_sweeps": max_sweeps,
        "threshold": threshold,
        "schedule_seed": schedule_seed,
        "seed": seed,
        "max_iter": max_iter,
        "tol": tol,
    }

    # 3. Sweep candidate ranks: JADE + millisecond hoisted readout + held-out cuglm
    per_rank = {}
    summaries = []
    prev_activities = None
    for r_pos, r in enumerate(ranks_list):
        fit_full = feature_ica(scores_full[:, :r], comps_full[:r], **ica_kw)
        act_full = np.asarray(fit_full["activities"], dtype=np.float64)

        fold_glms, fold_null_glms = [], []
        fold_r_ab, fold_train_r = [], []
        null_seeds = np.random.SeedSequence([int(seed), 1, r_pos]).spawn(cv_folds)
        rng_null_cap = np.random.default_rng(np.random.SeedSequence([int(seed), 2, r_pos]))
        shared_null_feats = None
        null_was_capped = False

        for f_idx, fc in enumerate(fold_cache):
            ica_tr = feature_ica(fc["Z_tr"][:, :r], fc["P_tr"][:r], **ica_kw)
            M_tr = np.asarray(ica_tr["score_to_activity"], dtype=np.float64)
            L_tr = np.asarray(ica_tr["loadings"], dtype=np.float64).T
            act_tr = np.asarray(ica_tr["activities"], dtype=np.float64)

            cj, signs, tr_r = _align_fold_ics(act_full[fc["tr_idx"]], act_tr)
            M_al = M_tr[:, cj] * signs[None, :]
            L_al = L_tr[:, cj] * signs[None, :]
            act_a = fc["Q_a"][:, :r] @ M_al
            act_b = fc["Q_b"][:, :r] @ M_al

            f_idx_arr = (
                _select_top_union(L_al, fc["tested_idx_f"], m_union)
                if scope == "top_union"
                else None
            )
            fg = fit_fn(
                fc["Y_te"], mask_a, act_a, act_b,
                depth=fc["depth_te"], tested_mask=fc["tested_f"],
                samples=fc["samp_te"], covariates=fc["cov_te"],
                feature_indices=f_idx_arr, n_tested_genome=int(fc["tested_f"].sum()),
                null=False,
            )
            fold_glms.append(fg)
            fold_r_ab.append(_feature_split.col_corr(act_a, act_b))
            fold_train_r.append(tr_r)

            if null:
                null_idx = f_idx_arr
                if null_max_features is not None:
                    cand_f = f_idx_arr if f_idx_arr is not None else fc["tested_idx_f"]
                    null_idx, shared_null_feats, capped_f = _sample_shared_null_feats(
                        cand_f, mask_a, int(null_max_features), shared_null_feats, rng_null_cap
                    )
                    null_was_capped = null_was_capped or capped_f
                ng = fit_fn(
                    fc["Y_te"], mask_a, act_a, act_b,
                    depth=fc["depth_te"], tested_mask=fc["tested_f"],
                    samples=fc["samp_te"], covariates=fc["cov_te"],
                    feature_indices=null_idx, n_tested_genome=int(fc["tested_f"].sum()),
                    null=True, null_seed=int(null_seeds[f_idx].generate_state(1)[0]),
                    null_max_features=None,
                )
                fold_null_glms.append(ng)

        meta_glm = _meta_combine_fold_glms(
            fold_glms, K=r, scope=scope, n_genome=n_genome_union, mask_a=mask_a
        )
        n_sig, n_sig_fc, _ = _summarize_glm(
            meta_glm, alpha=float(alpha), min_abs_coef=float(min_abs_coef)
        )
        hits = n_sig_fc if float(min_abs_coef) > 0.0 else n_sig
        r_ab_mean = np.nanmean(np.vstack(fold_r_ab), axis=0)
        cv_r_mean = np.mean(np.vstack(fold_train_r), axis=0)

        res_r = {
            "glm_n_hits": hits,
            "glm_pass": hits >= int(min_hits),
            "glm_n_tested": np.full(r, n_genome_union, dtype=np.int64),
            "glm_r_ab": r_ab_mean,
            "glm_cv_train_r": cv_r_mean,
        }
        if null:
            meta_null = _meta_combine_fold_glms(
                fold_null_glms, K=r, scope=scope, n_genome=n_genome_union,
                mask_a=mask_a, force_conservative=null_was_capped,
            )
            ns_n, ns_fc_n, _ = _summarize_glm(
                meta_null, alpha=float(alpha), min_abs_coef=float(min_abs_coef)
            )
            res_r["glm_null_n_hits"] = ns_fc_n if float(min_abs_coef) > 0.0 else ns_n

        if prev_activities is None:
            res_r.update({
                "is_new": np.ones(r, dtype=bool),
                "prev_match": np.full(r, -1, dtype=np.int64),
                "prev_match_r": np.full(r, np.nan, dtype=np.float64),
                "prev_max_abs_r": np.full(r, np.nan, dtype=np.float64),
            })
        else:
            res_r.update(_screen.match_previous_rank(prev_activities, act_full))

        step_sum = _screen.summarize_rank_step(res_r)
        step_sum["median_glm_r_ab"] = float(np.nanmedian(r_ab_mean))
        step_sum["median_glm_cv_train_r"] = float(np.nanmedian(cv_r_mean))
        if null:
            step_sum["null_max_glm_hits"] = int(res_r["glm_null_n_hits"].max())
        res_r["summary"] = step_sum
        per_rank[str(r)] = res_r
        summaries.append(step_sum)
        prev_activities = act_full

    summary_arrays = {col: np.asarray([s[col] for s in summaries]) for col in summaries[0]}
    n_pass_arr = np.asarray(summary_arrays["n_glm_pass"], dtype=np.int64)
    glm_n_plateau = int(n_pass_arr.max())
    glm_plateau_rank = int(ranks_list[int(np.argmax(n_pass_arr == glm_n_plateau))])
    disp_record = (
        dispersion
        if (
            dispersion is None
            or isinstance(dispersion, (str, int, float, np.integer, np.floating))
        )
        else "array"
    )
    glm_params = {
        "layer": use_layer,
        "family": fam,
        "link": lnk,
        "dispersion": disp_record,
        "size_factors_key": size_factors_key,
        "depth_key": depth_key,
        "sample_key": sample_key,
        "covariates_key": covariates_key,
        "cv_folds": cv_folds,
        "scope": scope,
        "split_mode": used_split_mode,
        "min_feature_nuclei": int(min_nuc),
        "m_union": int(m_union),
        "alpha": float(alpha),
        "min_abs_coef": float(min_abs_coef),
        "min_hits": int(min_hits),
        "null": bool(null),
    }
    del fold_cache, scores_full, comps_full, Y_csr, prev_activities
    tl_joint._free_gpu(dev)
    return per_rank, summary_arrays, glm_plateau_rank, glm_n_plateau, glm_params


def rank_screen(
    adata,
    ranks,
    *,
    method="glm",
    contrast="jade",
    use_key="pf_pca",
    residual_key="pf_residual",
    key_added="pf_rank_screen",
    cv_folds=2,
    scope="top_union",
    split_mode="auto",
    half_a=None,
    peak_block_bp=1_000_000,
    chrom_key="pf_chrom",
    pos_key="pf_mid",
    sample_key=None,
    depth_key=None,
    min_feature_nuclei=None,
    m_union=100,
    chunk_features=10_000,
    null=False,
    null_max_features=None,
    n_splits=3,
    min_r=0.30,
    layer=None,
    family="auto",
    link=None,
    dispersion="auto",
    size_factors_key=None,
    covariates_key=None,
    alpha=0.05,
    min_abs_coef=0.0,
    min_hits=5,
    seed=0,
    device="auto",
    max_sweeps=600,
    threshold=None,
    schedule_seed=None,
    max_iter=1000,
    tol=1e-7,
    glm_tol=1e-8,
    glm_max_iter=100,
    copy=False,
):
    """Screen ICA ranks via held-out CV feature-split GLM and/or cell-split cross-projection ICA.

    ``method`` chooses the screening criterion:

    - ``"glm"`` (default): **held-out CV Feature-Split Joint GLM** via
      :mod:`cuglm`. Precomputes ``cv_folds``-fold training PCAs and held-out
      feature-half projections once at ``max(ranks)`` (random 50/50 genes for
      NB RNA; alternating genomic blocks for Bernoulli ATAC), refits
      feature-space gICA per candidate rank, and combines held-out ``cuglm``
      Wald tests across folds via inverse-variance meta-analysis. Strictly
      leak-free under arbitrary NB overdispersion and ATAC cut-site parity
      while preserving 100% UMI / fragment depth. Pass ``null=True`` for a
      matched shuffled-IC negative control at every rank.
    - ``"cross_split"``: **cell-split cross-projection ICA**. Works on both NB
      and Bernoulli single-modality AnnData matrices without requiring
      :mod:`cuglm`. Repeats ``n_splits`` disjoint 50/50 cell partitions; fits
      independent residual models, PCA, and feature-space gICA on halves A and
      B; cross-projects each half onto the opposite PCA basis once per split
      without materializing dense residuals; and Hungarian-matches components on
      the symmetrized activity correlation
      ``r_sym = 0.5 * (|r(A_hat_{B<-A}, A_B)| + |r(A_A, A_hat_{A<-B})|)``.
    - ``"both"``: runs both methods and stores both plateaus side by side.

    ``adata``'s full-data PCA and gICA are left untouched.

    Stores
    ------
    ``adata.uns[key_added]`` : dict with
        - ``method``: ``"glm"``, ``"cross_split"``, or ``"both"``
        - ``ranks``: sorted int64 array of screened ranks
        - ``plateau_rank``: smallest screened rank attaining ``n_plateau_programs``
        - ``n_plateau_programs``: plateau program count (GLM for ``"glm"`` /
          ``"both"``, cross-split mean for ``"cross_split"``)
        - ``cross_split_plateau_rank``, ``n_cross_split_plateau_programs``:
          added when ``method="both"``
        - ``summary``: dict of rank-aligned 1D arrays (tabulate via
          :func:`programfinder.get.rank_screen_table`)
        - ``per_rank``: dict mapping ``str(r)`` to that rank's per-IC GLM
          and/or cross-split match-rank arrays (tabulate via
          :func:`programfinder.get.screen_table`)
        - ``params``, ``runtime_s``
    """
    if method not in RANK_SCREEN_METHODS:
        raise ValueError(f"method must be one of {RANK_SCREEN_METHODS}, got {method!r}")
    if contrast not in CONTRASTS:
        raise ValueError(f"contrast must be one of {CONTRASTS}, got {contrast!r}")

    ranks_raw = list(ranks)
    if not ranks_raw or not all(_is_int(r) for r in ranks_raw):
        raise ValueError(f"ranks must be integers >= 2, got {ranks!r}")
    ranks_list = sorted({int(r) for r in ranks_raw})
    if ranks_list[0] < 2:
        raise ValueError(f"ranks must be integers >= 2, got {ranks!r}")
    max_r = ranks_list[-1]

    run_glm = method in ("glm", "both")
    run_cs = method in ("cross_split", "both")

    if run_glm:
        _screen._import_cuglm()

    if run_cs:
        if not _is_int(n_splits) or int(n_splits) < 1:
            raise ValueError(f"n_splits must be an integer >= 1, got {n_splits!r}")
        n_splits = int(n_splits)
        if isinstance(min_r, (bool, np.bool_)) or not (0.0 < float(min_r) < 1.0):
            raise ValueError(f"min_r must lie strictly in (0, 1), got {min_r!r}")
        min_r = float(min_r)
        max_cs_rank = min(int(adata.n_obs) // 2 - 1, int(adata.n_vars) - 1)
        if max_r > max_cs_rank:
            raise ValueError(
                f"cross_split requires max(ranks) <= min(n_obs // 2 - 1, n_vars - 1) "
                f"({max_cs_rank}), got max(ranks)={max_r} for shape {adata.shape}"
            )

    res_spec = _require_residual_spec(adata, residual_key)
    adata = adata.copy() if copy else adata
    started = time.time()
    dev = resolve_device(device)

    per_rank = {}
    summary_arrays = {}
    params = {
        "method": method,
        "contrast": contrast,
        "use_key": use_key,
        "residual_key": residual_key,
        "layer": res_spec["layer"] if layer is None else layer,
        "seed": int(seed),
        "device": dev,
        "max_sweeps": int(max_sweeps),
        "threshold": threshold,
        "schedule_seed": schedule_seed,
        "max_iter": int(max_iter),
        "tol": float(tol),
    }

    glm_plateau_rank = None
    glm_n_plateau = None
    if run_glm:
        per_rank_fs, summary_fs, glm_plateau_rank, glm_n_plateau, fs_params = (
            _run_feature_split_rank_screen(
                adata,
                ranks_list,
                residual_key=residual_key,
                res_spec=res_spec,
                use_key=use_key,
                layer=layer,
                contrast=contrast,
                family=family,
                link=link,
                dispersion=dispersion,
                size_factors_key=size_factors_key,
                depth_key=depth_key,
                sample_key=sample_key,
                covariates_key=covariates_key,
                cv_folds=cv_folds,
                scope=scope,
                split_mode=split_mode,
                half_a=half_a,
                peak_block_bp=peak_block_bp,
                chrom_key=chrom_key,
                pos_key=pos_key,
                min_feature_nuclei=min_feature_nuclei,
                m_union=m_union,
                chunk_features=chunk_features,
                alpha=alpha,
                min_abs_coef=min_abs_coef,
                min_hits=min_hits,
                null=null,
                null_max_features=null_max_features,
                seed=seed,
                dev=dev,
                max_sweeps=max_sweeps,
                threshold=threshold,
                schedule_seed=schedule_seed,
                max_iter=max_iter,
                tol=tol,
                glm_tol=glm_tol,
                glm_max_iter=glm_max_iter,
            )
        )
        per_rank.update(per_rank_fs)
        summary_arrays.update(summary_fs)
        params.update(fs_params)

    cs_plateau_rank = None
    cs_n_plateau = None
    if run_cs:
        per_rank_cs, summary_cs, cs_plateau_rank, cs_n_plateau = _run_cross_split_screen(
            adata,
            ranks_list,
            residual_key=residual_key,
            res_spec=res_spec,
            use_key=use_key,
            layer=layer,
            contrast=contrast,
            n_splits=n_splits,
            min_r=min_r,
            seed=seed,
            device=dev,
            max_sweeps=max_sweeps,
            threshold=threshold,
            schedule_seed=schedule_seed,
            max_iter=max_iter,
            tol=tol,
        )
        if "rank" in summary_arrays:
            summary_cs.pop("rank", None)
        summary_arrays.update(summary_cs)
        for rkey, cs_r in per_rank_cs.items():
            if rkey in per_rank:
                cs_sum = cs_r.pop("summary")
                per_rank[rkey].update(cs_r)
                per_rank[rkey]["summary"].update(
                    {k: v for k, v in cs_sum.items() if k != "rank"}
                )
            else:
                per_rank[rkey] = cs_r
        params.update({"n_splits": int(n_splits), "min_r": float(min_r)})

    out = {
        "method": method,
        "ranks": np.asarray(ranks_list, dtype=np.int64),
        "plateau_rank": glm_plateau_rank if run_glm else cs_plateau_rank,
        "n_plateau_programs": glm_n_plateau if run_glm else cs_n_plateau,
        "summary": summary_arrays,
        "per_rank": per_rank,
        "params": params,
        "runtime_s": round(time.time() - started, 2),
    }
    if method == "both":
        out["cross_split_plateau_rank"] = cs_plateau_rank
        out["n_cross_split_plateau_programs"] = cs_n_plateau
    adata.uns[key_added] = out
    return adata if copy else None


def joint_rank_screen(
    adatas: dict,
    ranks,
    *,
    w: float | None = None,
    weight_alpha: float | None = None,
    weights=None,
    noise_energy: dict[str, float] | None = None,
    contrast: str = "jade",
    modality_weights="balanced",
    residual_key: str | dict[str, str] = "pf_residual",
    layer: str | dict[str, str | None] | None = None,
    cv_folds: int = 2,
    scope: str = "top_union",
    split_mode: str | dict[str, str] = "auto",
    half_a: dict | None = None,
    peak_block_bp: int = 1_000_000,
    chrom_key: str = "pf_chrom",
    pos_key: str = "pf_mid",
    sample_key: str | None = None,
    depth_key: str | dict[str, str | None] | None = None,
    covariates_key=None,
    family: str | dict[str, str] = "auto",
    link: str | dict[str, str | None] | None = None,
    dispersion="auto",
    min_feature_nuclei: int | dict[str, int | None] | None = None,
    m_union: int = 100,
    chunk_features: int = 10_000,
    alpha: float = 0.05,
    min_abs_coef: float = 0.0,
    min_hits: int | dict[str, int] = 5,
    null: bool = False,
    null_max_features: int | dict[str, int | None] | None = None,
    n_noise: int = 64,
    noise_n_comps: int = 100,
    oversample: int = 20,
    n_power: int = 10,
    pca_method: str = "krylov",
    seed: int = 0,
    device: str = "auto",
    max_sweeps: int = 600,
    threshold=None,
    schedule_seed=None,
    max_iter: int = 1000,
    tol: float = 1e-7,
    glm_tol: float = 1e-8,
    glm_max_iter: int = 100,
    key_added: str = "pf_joint_rank_screen",
    target=None,
) -> dict:
    """Screen joint multi-modal ICA ranks via hoisted held-out CV feature-split GLM.

    Generalizes :func:`programfinder.tl.rank_screen` (``method="glm"``) to
    paired multi-modal cohorts (e.g. ``{"rna": rna, "atac": atac}``):

    1. **Hoisted once at ``max(ranks)``:** fits the full-cohort weighted joint
       PCA and, for each of ``cv_folds`` stratified cell folds, refits residual
       nulls, bulk-noise weights (unless fixed), and weighted joint PCA strictly
       on training nuclei, then precomputes held-out feature-half projections
       for every modality (random 50/50 genes for NB RNA; alternating genomic
       blocks for Bernoulli ATAC).
    2. **Per candidate rank ``r``:** runs JADE (default
       ``modality_weights="balanced"``) on the leading ``r`` PCs, reconstructs
       each modality's held-out opposite-half activities (keeping the partner
       modality's weights intact, matching :func:`feature_split_glm`) via a
       cheap ``Q[:, :r] @ M_al`` multiply, fits joint ``cuglm`` Wald GLMs on
       each modality, and combines folds by inverse-variance meta-analysis.
    3. Marks an IC as passing in modality ``m`` when its held-out hits meet
       ``min_hits`` and overall when it passes in at least one modality
       (preserving RNA-only and ATAC-only programs alongside shared ones).

    Returns the screen summary dictionary and optionally stores it under
    ``target.uns[key_added]``. Tabulate with
    :func:`programfinder.get.joint_rank_screen_table` /
    :func:`programfinder.get.joint_screen_table` and plot with
    :func:`programfinder.pl.joint_rank_screen`.
    """
    _screen._import_cuglm()
    if contrast not in CONTRASTS:
        raise ValueError(f"contrast must be one of {CONTRASTS}, got {contrast!r}")
    if not _is_int(cv_folds) or int(cv_folds) < 2:
        raise ValueError(f"cv_folds must be an integer >= 2, got {cv_folds!r}")
    cv_folds = int(cv_folds)
    if scope not in ("top_union", "all"):
        raise ValueError(f"scope must be 'top_union' or 'all', got {scope!r}")
    _pca.validate_method(pca_method, name="pca_method")

    mod_names, n_obs = tl_joint._validate_aligned_adatas(adatas)
    ranks_raw = list(ranks)
    if not ranks_raw or not all(_is_int(r) for r in ranks_raw):
        raise ValueError(f"ranks must be integers >= 2, got {ranks!r}")
    ranks_list = sorted({int(r) for r in ranks_raw})
    if ranks_list[0] < 2:
        raise ValueError(f"ranks must be integers >= 2, got {ranks!r}")
    max_r = ranks_list[-1]

    if modality_weights is None:
        obj_weights = None
    elif modality_weights == "balanced":
        obj_weights = {m: 1.0 / len(mod_names) for m in mod_names}
    elif isinstance(modality_weights, dict):
        missing = [m for m in mod_names if m not in modality_weights]
        if missing:
            raise ValueError(f"modality_weights missing modalities {missing!r}")
        obj_weights = {m: float(modality_weights[m]) for m in mod_names}
    else:
        raise ValueError(
            "modality_weights must be None, 'balanced', or a dict of positive weights summing to 1"
        )

    started = time.time()
    dev = resolve_device(device)
    use_gpu = dev == "gpu"

    rk_map = _per_modality_option(residual_key, mod_names, "residual_key")
    layer_map = _per_modality_option(layer, mod_names, "layer")
    split_mode_map = _per_modality_option(split_mode, mod_names, "split_mode")
    half_a_map = (
        {m: half_a.get(m) for m in mod_names}
        if isinstance(half_a, dict)
        else {m: None for m in mod_names}
    )
    depth_key_map = _per_modality_option(depth_key, mod_names, "depth_key")
    fam_req_map = _per_modality_option(family, mod_names, "family")
    link_req_map = _per_modality_option(link, mod_names, "link")
    disp_req_map = _per_modality_option(dispersion, mod_names, "dispersion")
    min_nuc_req_map = _per_modality_option(min_feature_nuclei, mod_names, "min_feature_nuclei")
    min_hits_map = {
        m: int(v) for m, v in _per_modality_option(min_hits, mod_names, "min_hits").items()
    }
    null_cap_map = _per_modality_option(null_max_features, mod_names, "null_max_features")
    for m, cap in null_cap_map.items():
        if null and cap is not None and int(cap) < 1:
            raise ValueError(f"null_max_features[{m!r}] must be >= 1, got {cap!r}")

    samples = None
    if sample_key is not None:
        samples = tl_joint._lookup_obs_column(
            sample_key, *(adatas[m] for m in mod_names)
        ).astype(str)
    covariates = _encode_covariates(
        adatas[mod_names[0]], covariates_key,
        extra_adatas=tuple(adatas[m] for m in mod_names[1:]),
    )

    folds = _joint.stratified_kfold_splits(
        samples if samples is not None else n_obs, cv_folds, seed=seed
    )
    min_tr = min(tr.size for tr, _ in folds)
    total_vars = sum(int(adatas[m].n_vars) for m in mod_names)
    max_cv_rank = min(min_tr - 1, total_vars - 1)
    if max_r > max_cv_rank:
        raise ValueError(
            f"joint_rank_screen CV requires max(ranks) <= min(min_train_obs - 1, total_vars - 1) "
            f"({max_cv_rank}), got max(ranks)={max_r}"
        )

    # Resolve per-modality specs, split masks, counts, depths, and GLM configs
    mod_specs = {}
    mask_a_map = {}
    used_split_modes = {}
    Y_csr_map = {}
    glm_depth_map = {}
    fam_map, link_map, disp_map, min_nuc_map, fit_fn_map = {}, {}, {}, {}, {}

    for m_idx, m in enumerate(mod_names):
        ad_m = adatas[m]
        res_spec_m = _require_residual_spec(ad_m, rk_map[m])
        u_spec_m = tl_joint._resolve_modality_spec(
            ad_m, residual_key=rk_map[m], layer=layer_map[m]
        )
        if layer_map[m] is not None and res_spec_m.get("depth_key") is None:
            u_spec_m = dict(u_spec_m)
            u_spec_m["depth"] = tl_joint._depth_from_counts(u_spec_m["counts"])
        mod_specs[m] = u_spec_m

        model_m = u_spec_m["model"]
        fam_m = (
            ("binomial" if model_m == "bernoulli" else "nb")
            if fam_req_map[m] == "auto"
            else fam_req_map[m]
        )
        if link_req_map[m] is not None and fam_m != "binomial":
            raise ValueError(
                f"link only applies to family='binomial', got family={fam_m!r} for {m!r}"
            )
        lnk_m = (
            ("cloglog" if fam_m == "binomial" else None)
            if link_req_map[m] is None
            else link_req_map[m]
        )
        disp_req_m = disp_req_map[m]
        if fam_m != "nb":
            disp_m = None
        elif isinstance(disp_req_m, str) and disp_req_m == "auto":
            disp_m = "glmgampoi"
        else:
            disp_m = disp_req_m
        fam_map[m], link_map[m], disp_map[m] = fam_m, lnk_m, disp_m

        mask_m, used_sm_m = _resolve_split_mask(
            ad_m,
            model=model_m,
            split_mode=split_mode_map[m],
            half_a=half_a_map[m],
            peak_block_bp=peak_block_bp,
            chrom_key=chrom_key,
            pos_key=pos_key,
            seed=int(seed) + m_idx,
        )
        mask_a_map[m] = mask_m
        used_split_modes[m] = used_sm_m

        use_layer_m = res_spec_m["layer"] if layer_map[m] is None else layer_map[m]
        raw_m = _counts(ad_m, use_layer_m)
        Y_csr_map[m] = (
            raw_m
            if (sparse.isspmatrix_csr(raw_m) and raw_m.dtype == np.float32)
            else sparse.csr_matrix(raw_m, dtype=np.float32)
        )

        if depth_key_map[m] is not None:
            glm_depth_map[m] = np.asarray(
                tl_joint._lookup_obs_column(
                    depth_key_map[m], ad_m, *(adatas[x] for x in mod_names)
                ),
                dtype=np.float64,
            )
        else:
            glm_depth_map[m] = u_spec_m["depth"]

        min_nuc_map[m] = (
            (min(100, max(1, n_obs // 20)) if fam_m == "nb" else 0)
            if min_nuc_req_map[m] is None
            else int(min_nuc_req_map[m])
        )
        fit_fn_map[m] = partial(
            _feature_split.fit_feature_split_glm,
            family=fam_m,
            link=lnk_m,
            dispersion=disp_m,
            chunk_features=chunk_features,
            max_iter=glm_max_iter,
            tol=glm_tol,
            device=dev,
        )

    # 1. Full-cohort weighted joint PCA once at max_r (reuse stored null when layer not overridden)
    full_blocks = {
        m: (
            _pca.CentredOperator(residual_operator(adatas[m], key=rk_map[m], device=dev))
            if layer_map[m] is None
            else tl_joint._fit_centred_operator(
                mod_specs[m]["counts"], mod_specs[m]["depth"],
                model=mod_specs[m]["model"], residual=mod_specs[m]["residual"],
                clip=mod_specs[m]["clip"], depth_bins=mod_specs[m]["depth_bins"],
                block_size=mod_specs[m]["block_size"], dispersion=mod_specs[m]["dispersion"],
                device=dev, return_frozen=False,
            )
        )
        for m in mod_names
    }
    if noise_energy is None:
        noise_mean, noise_sd = tl_joint._estimate_modality_noise_energies(
            full_blocks,
            sample_labels=samples,
            noise_n_comps=min(int(noise_n_comps), max_r),
            n_noise=n_noise,
            oversample=oversample,
            n_power=n_power,
            pca_method=pca_method,
            seed=int(seed),
        )
    else:
        noise_mean = {m: float(noise_energy[m]) for m in mod_names}
        noise_sd = {m: np.nan for m in mod_names}

    resolved_full = _joint.resolve_joint_weights(
        noise_mean, w=w, alpha=weight_alpha, weights=weights
    )
    block_weights_full = resolved_full["block_weights"]
    op_full = _joint.StackedOperator(
        [full_blocks[m] for m in mod_names],
        [block_weights_full[m] for m in mod_names],
        names=mod_names,
    )
    full_slices = op_full.slices
    pca_full = _pca.randomized_pca(
        op_full, max_r, oversample=oversample, n_power=n_power,
        seed=int(seed), xp=op_full._xp, method=pca_method,
    )
    scores_full = np.asarray(pca_full["scores"], dtype=np.float64)
    comps_full = np.asarray(pca_full["components"], dtype=np.float64)
    _pca.require_rank(pca_full["singular_values"], max_r, "joint_rank_screen full PCA")
    del full_blocks, op_full, pca_full
    tl_joint._free_gpu(dev)

    # 2. Hoist per-fold training joint PCA + held-out feature-half projections once at max_r
    fold_cache = []
    tested_union = {m: np.zeros(int(adatas[m].n_vars), dtype=bool) for m in mod_names}

    for f_idx, (tr_idx, te_idx) in enumerate(folds):
        tr_blocks, frozen_map = {}, {}
        for m in mod_names:
            ms = mod_specs[m]
            op_tr_m, fr_m = tl_joint._fit_centred_operator(
                ms["counts"][tr_idx], ms["depth"][tr_idx],
                model=ms["model"], residual=ms["residual"], clip=ms["clip"],
                depth_bins=ms["depth_bins"], block_size=ms["block_size"],
                dispersion=ms["dispersion"], device=dev, return_frozen=True,
            )
            tr_blocks[m] = op_tr_m
            frozen_map[m] = fr_m

        if weights is not None or noise_energy is not None:
            w_fold = {m: float(block_weights_full[m]) for m in mod_names}
        else:
            nc_noise = min(int(noise_n_comps), max_r, max(2, tr_idx.size // 4))
            samp_tr = samples[tr_idx] if samples is not None else None
            noise_f, _ = tl_joint._estimate_modality_noise_energies(
                tr_blocks,
                sample_labels=samp_tr,
                noise_n_comps=nc_noise,
                n_noise=n_noise,
                oversample=oversample,
                n_power=n_power,
                pca_method=pca_method,
                seed=int(seed) + f_idx,
            )
            w_fold = _joint.resolve_joint_weights(
                noise_f, w=w, alpha=weight_alpha
            )["block_weights"]

        op_tr_full = _joint.StackedOperator(
            [tr_blocks[m] for m in mod_names],
            [w_fold[m] for m in mod_names],
            names=mod_names,
        )
        tr_slices = op_tr_full.slices
        pca_tr = _pca.randomized_pca(
            op_tr_full, max_r, oversample=oversample, n_power=n_power,
            seed=int(seed) + f_idx, xp=op_tr_full._xp, method=pca_method,
        )
        P_tr = np.asarray(pca_tr["components"], dtype=np.float64)
        Z_tr = np.asarray(pca_tr["scores"], dtype=np.float64)
        _pca.require_rank(pca_tr["singular_values"], max_r, f"joint_rank_screen CV fold {f_idx}")
        del tr_blocks, op_tr_full, pca_tr
        tl_joint._free_gpu(dev)

        Q_a_map, Q_b_map = {}, {}
        Y_te_map, tested_f_map, tested_idx_f_map, depth_te_map = {}, {}, {}, {}
        for m in mod_names:
            ms = mod_specs[m]
            op_te_m, alive_m = tl_joint._build_heldout_operator(
                ms["counts"][te_idx], ms["depth"][te_idx], frozen_map[m], device=dev
            )
            if op_te_m is None:
                raise ValueError(f"CV fold {f_idx}: no training-alive features remain in {m!r}")
            P_m_alive = P_tr[:, tr_slices[m]][:, alive_m]
            qa_m, qb_m = _feature_split.project_feature_halves(
                op_te_m, P_m_alive, mask_a_map[m][alive_m]
            )
            del op_te_m
            tl_joint._free_gpu(dev)
            wm = float(w_fold[m])
            Q_a_map[m] = wm * qa_m
            Q_b_map[m] = wm * qb_m

            Y_te_m, det_te_m = _slice_fold_counts(
                Y_csr_map[m], te_idx, keep_csr=(scope == "top_union"), is_binomial=(fam_map[m] == "binomial")
            )
            mn_m = min_nuc_map[m]
            min_nuc_f = 0 if mn_m == 0 else max(1, round(mn_m * (te_idx.size / float(n_obs))))
            tf_m = det_te_m >= min_nuc_f
            tidx_m = np.flatnonzero(tf_m)
            if tidx_m.size == 0:
                raise ValueError(
                    f"CV fold {f_idx} ({m!r}): no features pass "
                    f"scaled min_feature_nuclei={min_nuc_f}"
                )
            tested_union[m] |= tf_m
            Y_te_map[m] = Y_te_m
            tested_f_map[m] = tf_m
            tested_idx_f_map[m] = tidx_m
            depth_te_map[m] = glm_depth_map[m][te_idx]

        Q_full_map = {m: Q_a_map[m] + Q_b_map[m] for m in mod_names}
        Q_partner_map = {
            m: sum(Q_full_map[o] for o in mod_names if o != m)
            for m in mod_names
        }
        del Q_full_map

        fold_cache.append({
            "tr_idx": tr_idx,
            "te_idx": te_idx,
            "Z_tr": Z_tr,
            "P_tr": P_tr,
            "tr_slices": tr_slices,
            "Q_a": Q_a_map,
            "Q_b": Q_b_map,
            "Q_partner": Q_partner_map,
            "Y_te": Y_te_map,
            "tested_f": tested_f_map,
            "tested_idx_f": tested_idx_f_map,
            "depth_te": depth_te_map,
            "samp_te": samples[te_idx] if samples is not None else None,
            "cov_te": covariates[te_idx] if covariates is not None else None,
        })

    n_genome_union = {m: int(tested_union[m].sum()) for m in mod_names}
    ica_kw = {
        "contrast": contrast,
        "use_gpu": use_gpu,
        "max_sweeps": max_sweeps,
        "threshold": threshold,
        "schedule_seed": schedule_seed,
        "seed": seed,
        "max_iter": max_iter,
        "tol": tol,
    }

    # 3. Sweep candidate ranks: JADE + hoisted multi-modal readout + held-out cuglm per modality
    per_rank = {}
    summaries = []
    prev_activities = None
    full_mod_slices = full_slices if obj_weights is not None else None

    for r_pos, r in enumerate(ranks_list):
        fit_full = feature_ica(
            scores_full[:, :r], comps_full[:r],
            modality_slices=full_mod_slices, objective_weights=obj_weights, **ica_kw,
        )
        act_full = np.asarray(fit_full["activities"], dtype=np.float64)

        fold_glms = {m: [] for m in mod_names}
        fold_null_glms = {m: [] for m in mod_names}
        fold_r_ab = {m: [] for m in mod_names}
        fold_r_ab_mod = {m: [] for m in mod_names}
        fold_train_r = []

        null_seeds_by_mod = {
            m: np.random.SeedSequence([int(seed), 1, r_pos, m_idx]).spawn(cv_folds)
            for m_idx, m in enumerate(mod_names)
        }
        rng_null_cap_by_mod = {
            m: np.random.default_rng(np.random.SeedSequence([int(seed), 2, r_pos, m_idx]))
            for m_idx, m in enumerate(mod_names)
        }
        shared_null_feats = {m: None for m in mod_names}
        null_was_capped = {m: False for m in mod_names}

        for f_idx, fc in enumerate(fold_cache):
            tr_mod_slices = fc["tr_slices"] if obj_weights is not None else None
            ica_tr = feature_ica(
                fc["Z_tr"][:, :r], fc["P_tr"][:r],
                modality_slices=tr_mod_slices, objective_weights=obj_weights, **ica_kw,
            )
            M_tr = np.asarray(ica_tr["score_to_activity"], dtype=np.float64)
            L_tr = np.asarray(ica_tr["loadings"], dtype=np.float64).T
            act_tr = np.asarray(ica_tr["activities"], dtype=np.float64)

            cj, signs, tr_r = _align_fold_ics(act_full[fc["tr_idx"]], act_tr)
            M_al = M_tr[:, cj] * signs[None, :]
            L_al = L_tr[:, cj] * signs[None, :]
            fold_train_r.append(tr_r)

            for m in mod_names:
                mod_a = fc["Q_a"][m][:, :r] @ M_al
                mod_b = fc["Q_b"][m][:, :r] @ M_al
                partner = fc["Q_partner"][m][:, :r] @ M_al
                act_a = mod_a + partner
                act_b = mod_b + partner

                L_al_m = L_al[fc["tr_slices"][m]]
                f_idx_arr = (
                    _select_top_union(L_al_m, fc["tested_idx_f"][m], m_union)
                    if scope == "top_union"
                    else None
                )
                fg = fit_fn_map[m](
                    fc["Y_te"][m], mask_a_map[m], act_a, act_b,
                    depth=fc["depth_te"][m], tested_mask=fc["tested_f"][m],
                    samples=fc["samp_te"], covariates=fc["cov_te"],
                    feature_indices=f_idx_arr, n_tested_genome=int(fc["tested_f"][m].sum()),
                    null=False,
                )
                fold_glms[m].append(fg)
                fold_r_ab[m].append(_feature_split.col_corr(act_a, act_b))
                fold_r_ab_mod[m].append(_feature_split.col_corr(mod_a, mod_b))

                if null:
                    null_idx = f_idx_arr
                    cap_m = null_cap_map[m]
                    if cap_m is not None:
                        cand_f = f_idx_arr if f_idx_arr is not None else fc["tested_idx_f"][m]
                        null_idx, shared_null_feats[m], capped_f = _sample_shared_null_feats(
                            cand_f, mask_a_map[m], int(cap_m),
                            shared_null_feats[m], rng_null_cap_by_mod[m],
                        )
                        null_was_capped[m] = null_was_capped[m] or capped_f
                    ng = fit_fn_map[m](
                        fc["Y_te"][m], mask_a_map[m], act_a, act_b,
                        depth=fc["depth_te"][m], tested_mask=fc["tested_f"][m],
                        samples=fc["samp_te"], covariates=fc["cov_te"],
                        feature_indices=null_idx, n_tested_genome=int(fc["tested_f"][m].sum()),
                        null=True,
                        null_seed=int(null_seeds_by_mod[m][f_idx].generate_state(1)[0]),
                        null_max_features=None,
                    )
                    fold_null_glms[m].append(ng)

        hits_by_mod, pass_by_mod = {}, {}
        r_ab_by_mod, r_ab_mod_by_mod = {}, {}
        null_hits_by_mod = {}

        for m in mod_names:
            meta_m = _meta_combine_fold_glms(
                fold_glms[m], K=r, scope=scope, n_genome=n_genome_union[m], mask_a=mask_a_map[m]
            )
            n_sig_m, n_sig_fc_m, _ = _summarize_glm(
                meta_m, alpha=float(alpha), min_abs_coef=float(min_abs_coef)
            )
            hits_m = n_sig_fc_m if float(min_abs_coef) > 0.0 else n_sig_m
            hits_by_mod[m] = hits_m
            pass_by_mod[m] = hits_m >= min_hits_map[m]
            r_ab_by_mod[m] = np.nanmean(np.vstack(fold_r_ab[m]), axis=0)
            r_ab_mod_by_mod[m] = np.nanmean(np.vstack(fold_r_ab_mod[m]), axis=0)
            if null:
                meta_null_m = _meta_combine_fold_glms(
                    fold_null_glms[m], K=r, scope=scope, n_genome=n_genome_union[m],
                    mask_a=mask_a_map[m], force_conservative=null_was_capped[m],
                )
                ns_nm, ns_fc_nm, _ = _summarize_glm(
                    meta_null_m, alpha=float(alpha), min_abs_coef=float(min_abs_coef)
                )
                null_hits_by_mod[m] = ns_fc_nm if float(min_abs_coef) > 0.0 else ns_nm

        glm_pass = np.logical_or.reduce([pass_by_mod[m] for m in mod_names])
        glm_hits = np.maximum.reduce([hits_by_mod[m] for m in mod_names])
        cv_r_mean = np.mean(np.vstack(fold_train_r), axis=0)

        res_r = {
            "glm_n_hits": glm_hits,
            "glm_pass": glm_pass,
            "glm_cv_train_r": cv_r_mean,
        }
        for m in mod_names:
            res_r[f"glm_n_hits_{m}"] = hits_by_mod[m]
            res_r[f"glm_pass_{m}"] = pass_by_mod[m]
            res_r[f"glm_n_tested_{m}"] = np.full(r, n_genome_union[m], dtype=np.int64)
            res_r[f"glm_r_ab_{m}"] = r_ab_by_mod[m]
            res_r[f"glm_r_ab_modality_{m}"] = r_ab_mod_by_mod[m]
            if null:
                res_r[f"glm_null_n_hits_{m}"] = null_hits_by_mod[m]
        if null:
            res_r["glm_null_n_hits"] = np.maximum.reduce([null_hits_by_mod[m] for m in mod_names])

        if prev_activities is None:
            res_r.update({
                "is_new": np.ones(r, dtype=bool),
                "prev_match": np.full(r, -1, dtype=np.int64),
                "prev_match_r": np.full(r, np.nan, dtype=np.float64),
                "prev_max_abs_r": np.full(r, np.nan, dtype=np.float64),
            })
        else:
            res_r.update(_screen.match_previous_rank(prev_activities, act_full))

        step_sum = _screen.summarize_rank_step(res_r)
        step_sum["median_glm_cv_train_r"] = float(np.nanmedian(cv_r_mean))
        is_new_mask = np.asarray(res_r["is_new"], dtype=bool)
        for m in mod_names:
            hm = hits_by_mod[m]
            pm = pass_by_mod[m]
            step_sum[f"n_glm_pass_{m}"] = int(pm.sum())
            step_sum[f"median_glm_hits_{m}"] = _screen._safe_stat(hm, np.median)
            step_sum[f"median_glm_r_ab_{m}"] = float(np.nanmedian(r_ab_by_mod[m]))
            step_sum[f"median_glm_r_ab_modality_{m}"] = float(np.nanmedian(r_ab_mod_by_mod[m]))
            step_sum[f"new_n_glm_pass_{m}"] = int(pm[is_new_mask].sum())
            step_sum[f"new_median_glm_hits_{m}"] = _screen._safe_stat(hm[is_new_mask], np.median)
            if null:
                step_sum[f"null_max_glm_hits_{m}"] = int(null_hits_by_mod[m].max())
        if null:
            step_sum["null_max_glm_hits"] = int(res_r["glm_null_n_hits"].max())

        res_r["summary"] = step_sum
        per_rank[str(r)] = res_r
        summaries.append(step_sum)
        prev_activities = act_full

    summary_arrays = {col: np.asarray([s[col] for s in summaries]) for col in summaries[0]}
    n_pass_arr = np.asarray(summary_arrays["n_glm_pass"], dtype=np.int64)
    glm_n_plateau = int(n_pass_arr.max())
    glm_plateau_rank = int(ranks_list[int(np.argmax(n_pass_arr == glm_n_plateau))])

    disp_record = {
        m: (
            disp_map[m]
            if (
                disp_map[m] is None
                or isinstance(disp_map[m], (str, int, float, np.integer, np.floating))
            )
            else "array"
        )
        for m in mod_names
    }
    out = {
        "method": "glm",
        "modalities": mod_names,
        "ranks": np.asarray(ranks_list, dtype=np.int64),
        "plateau_rank": glm_plateau_rank,
        "n_plateau_programs": glm_n_plateau,
        "noise_energy": noise_mean,
        "noise_energy_sd": noise_sd,
        "weights": block_weights_full,
        "w": resolved_full["w"],
        "alpha": resolved_full["alpha"],
        "summary": summary_arrays,
        "per_rank": per_rank,
        "params": {
            "method": "glm",
            "contrast": contrast,
            "modality_weights": obj_weights,
            "residual_key": rk_map,
            "family": fam_map,
            "link": link_map,
            "dispersion": disp_record,
            "split_mode": used_split_modes,
            "peak_block_bp": int(peak_block_bp),
            "sample_key": sample_key,
            "covariates_key": covariates_key,
            "cv_folds": cv_folds,
            "scope": scope,
            "min_feature_nuclei": min_nuc_map,
            "m_union": int(m_union),
            "alpha": float(alpha),
            "min_abs_coef": float(min_abs_coef),
            "min_hits": min_hits_map,
            "null": bool(null),
            "oversample": int(oversample),
            "n_power": int(n_power),
            "pca_method": pca_method,
            "seed": int(seed),
            "device": dev,
        },
        "runtime_s": round(time.time() - started, 2),
    }

    del fold_cache, scores_full, comps_full, Y_csr_map, prev_activities
    tl_joint._free_gpu(dev)

    if target is not None:
        target.uns[key_added] = out
    return out


# --------------------------------------------------------------------------
# Feature-split joint GLM screen (unimodal and joint multi-modal)
# --------------------------------------------------------------------------

def _resolve_split_mask(
    target_adata,
    *,
    model: str,
    split_mode: str,
    half_a,
    peak_block_bp: int,
    chrom_key: str,
    pos_key: str,
    seed: int,
) -> tuple[np.ndarray, str]:
    n_feat = int(target_adata.n_vars)
    if half_a is not None:
        mask = np.asarray(half_a, dtype=bool)
        if mask.shape != (n_feat,):
            raise ValueError(f"half_a shape {mask.shape} != n_vars {n_feat}")
        if not mask.any() or mask.all():
            raise ValueError("half_a must place at least one feature in each half")
        return mask, "custom"

    if split_mode not in ("auto", "random", "alternating_blocks"):
        raise ValueError(
            f"split_mode must be 'auto', 'random', or 'alternating_blocks', got {split_mode!r}"
        )

    want_geo = split_mode == "alternating_blocks" or (
        split_mode == "auto" and model == "bernoulli"
    )
    if want_geo:
        mask = tl_joint._resolve_feature_mask(
            target_adata, peak_block_bp=peak_block_bp, chrom_key=chrom_key, pos_key=pos_key
        )
        if mask is not None:
            return mask, "alternating_blocks"
        if split_mode == "alternating_blocks":
            raise ValueError(
                "split_mode='alternating_blocks' requires genomic coordinates "
                f"({chrom_key!r}/{pos_key!r} or chr:start-end var_names) spanning both halves"
            )
        warnings.warn(
            "no genomic coordinates found for Bernoulli feature split; falling back to a "
            "random 50/50 split (co-accessible adjacent peaks may span both halves).",
            UserWarning,
            stacklevel=3,
        )

    rng = np.random.default_rng(int(seed))
    mask = rng.permutation(n_feat) < (n_feat // 2)
    return mask, "random"


def _col_nnz(Y) -> np.ndarray:
    """Per-column non-zero cell counts without forcing a full CSR->CSC transpose."""
    if sparse.isspmatrix_csc(Y):
        return np.diff(Y.indptr)
    if not Y.has_canonical_format:
        Y.sum_duplicates()
    nz = Y.indices[Y.data != 0] if Y.nnz else np.empty(0, dtype=np.int32)
    return np.bincount(nz, minlength=Y.shape[1])


def _slice_fold_counts(Y_csr: sparse.csr_matrix, te_idx: np.ndarray, *, keep_csr: bool, is_binomial: bool):
    """Slice held-out fold rows from CSR; keep CSR when subsetting columns (top_union)."""
    Y_te = Y_csr[te_idx]
    if keep_csr:
        if not Y_te.has_canonical_format:
            Y_te.sum_duplicates()
        return Y_te, _col_nnz(Y_te)
    Y_te = Y_te.tocsc()
    Y_te.sum_duplicates()
    if is_binomial and Y_te.nnz:
        d_min, d_max = float(Y_te.data.min()), float(Y_te.data.max())
        if d_min <= 0.0 or d_max != 1.0:
            Y_te.data = (Y_te.data > 0).astype(np.float32)
    Y_te.eliminate_zeros()
    return Y_te, np.diff(Y_te.indptr)


def _select_top_union(loadings: np.ndarray, tested_idx: np.ndarray, m_union: int) -> np.ndarray:
    """Sorted union of top ``m_union`` positive and negative loaded testable features per IC."""
    m_u = min(int(m_union), tested_idx.size)
    L_t = loadings[tested_idx]
    union_set: set[int] = set()
    for k in range(L_t.shape[1]):
        lk = L_t[:, k]
        union_set.update(tested_idx[np.argsort(-lk)[:m_u]].tolist())
        union_set.update(tested_idx[np.argsort(lk)[:m_u]].tolist())
    return np.array(sorted(union_set), dtype=np.int64)


def _summarize_glm(glm_out: dict, *, alpha: float, min_abs_coef: float):
    """Per-IC discovery counts and minimum finite p-value from a GLM result dict."""
    q = glm_out["qvalue"]
    p = glm_out["pvalue"]
    c = glm_out["coef"]
    K = q.shape[1]
    sig = np.isfinite(q) & (q < alpha)
    sig_fc = sig & (np.abs(c) >= min_abs_coef)
    min_p = np.array(
        [float(np.nanmin(p[:, k])) if np.isfinite(p[:, k]).any() else np.nan for k in range(K)],
        dtype=np.float64,
    )
    return sig.sum(axis=0).astype(np.int64), sig_fc.sum(axis=0).astype(np.int64), min_p


def _tail_glm_metrics(
    loadings: np.ndarray,
    tested_mask: np.ndarray,
    glm_out: dict,
    *,
    m_glm: int,
    alpha: float,
    min_abs_coef: float,
) -> dict:
    """Per-IC positive and negative tail confirmation on top ``m_glm`` testable features."""
    K = loadings.shape[1]
    tested_idx = np.flatnonzero(tested_mask)
    feats = glm_out["features"]
    coef = np.asarray(glm_out["coef"], dtype=np.float64)
    qval = np.asarray(glm_out["qvalue"], dtype=np.float64)

    out = {
        "glm_frac_pos": np.full(K, np.nan, dtype=np.float64),
        "glm_frac_neg": np.full(K, np.nan, dtype=np.float64),
        "glm_fc_frac_pos": np.full(K, np.nan, dtype=np.float64),
        "glm_fc_frac_neg": np.full(K, np.nan, dtype=np.float64),
        "med_beta_pos": np.full(K, np.nan, dtype=np.float64),
        "med_beta_neg": np.full(K, np.nan, dtype=np.float64),
    }
    if tested_idx.size == 0 or feats.size == 0:
        out["glm_frac"] = np.full(K, np.nan, dtype=np.float64)
        return out

    m_take = min(int(m_glm), tested_idx.size)
    L_t = loadings[tested_idx]
    for k in range(K):
        lk = L_t[:, k]
        for sign, suffix in ((1.0, "pos"), (-1.0, "neg")):
            top_f = tested_idx[np.argsort(-sign * lk)[:m_take]]
            pos = np.searchsorted(feats, top_f)
            present = (pos < feats.size) & (feats[np.minimum(pos, feats.size - 1)] == top_f)
            rows = pos[present]
            if rows.size == 0:
                out[f"glm_frac_{suffix}"][k] = 0.0
                out[f"glm_fc_frac_{suffix}"][k] = 0.0
                continue
            betas = coef[rows, k]
            qs = qval[rows, k]
            sig = np.isfinite(qs) & (qs < alpha) & ((sign * betas) > 0.0)
            sig_fc = sig & (np.abs(betas) >= min_abs_coef)
            out[f"glm_frac_{suffix}"][k] = float(sig.sum()) / float(m_take)
            out[f"glm_fc_frac_{suffix}"][k] = float(sig_fc.sum()) / float(m_take)
            signed = sign * betas
            finite = signed[np.isfinite(signed)]
            out[f"med_beta_{suffix}"][k] = float(np.median(finite)) if finite.size else np.nan

    out["glm_frac"] = np.fmax(out["glm_frac_pos"], out["glm_frac_neg"])
    return out


def _align_fold_ics(ref_act_tr: np.ndarray, fold_act_tr: np.ndarray):
    """Hungarian-align fold training ICs to stored IC slots (training cells only)."""
    A = np.asarray(ref_act_tr, dtype=np.float64)
    B = np.asarray(fold_act_tr, dtype=np.float64)
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)
    An = Ac / np.maximum(np.linalg.norm(Ac, axis=0, keepdims=True), 1e-12)
    Bn = Bc / np.maximum(np.linalg.norm(Bc, axis=0, keepdims=True), 1e-12)
    corr = An.T @ Bn
    ri, cj = linear_sum_assignment(-np.abs(corr))
    matched_corr = corr[ri, cj]
    return cj, np.where(matched_corr >= 0.0, 1.0, -1.0), np.abs(matched_corr)


def _merge_status(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
    """Aggregate categorical cuglm statuses across folds (0=converged, 8=singular, else failure)."""
    valid = _feature_split._VALID_CUGLM_STATUS
    out = prev.copy()
    unseen = prev < 0
    out[unseen] = curr[unseen]
    seen = ~unseen
    if seen.any():
        p, c = prev[seen], curr[seen]
        p_ok = np.isin(p, valid)
        c_ok = np.isin(c, valid)
        both_ok = p_ok & c_ok
        merged = np.where(both_ok, np.where((p == 0) & (c == 0), 0, 8), np.where(p_ok, c, p))
        out[seen] = merged
    return out


def _meta_combine_fold_glms(
    fold_glms: list[dict],
    *,
    K: int,
    scope: str,
    n_genome: int,
    mask_a: np.ndarray,
    force_conservative: bool = False,
) -> dict:
    """Inverse-variance meta-analysis of per-fold held-out feature GLMs."""
    nonempty = [fg["features"] for fg in fold_glms if fg["features"].size]
    if not nonempty:
        return _feature_split.empty_glm_result(K, n_genome)

    feats_all = np.unique(np.concatenate(nonempty)).astype(np.int64)
    n_f = feats_all.size
    w_sum = np.zeros((n_f, K), dtype=np.float64)
    wb_sum = np.zeros((n_f, K), dtype=np.float64)
    status_all = np.full(n_f, -1, dtype=np.int32)

    for fg in fold_glms:
        if not fg["features"].size:
            continue
        rows = np.searchsorted(feats_all, fg["features"])
        st = np.asarray(fg["status"], dtype=np.int32)
        cf = np.asarray(fg["coef"], dtype=np.float64)
        sf = np.asarray(fg["se"], dtype=np.float64)
        ok_row = np.isin(st, _feature_split._VALID_CUGLM_STATUS)[:, None]
        ok = ok_row & np.isfinite(cf) & np.isfinite(sf) & (sf > 0.0)
        iv = np.where(ok, 1.0 / np.where(ok, sf * sf, 1.0), 0.0)
        w_sum[rows] += iv
        wb_sum[rows] += np.where(ok, iv * cf, 0.0)
        status_all[rows] = _merge_status(status_all[rows], st)

    has = w_sum > 0.0
    coef_meta = np.where(has, wb_sum / np.where(has, w_sum, 1.0), np.nan)
    se_meta = np.where(has, 1.0 / np.sqrt(np.where(has, w_sum, 1.0)), np.nan)
    p_meta = _feature_split.wald_pvalues(coef_meta, se_meta)
    q_meta = (
        _feature_split.conservative_genome_bh(p_meta, n_genome)
        if (scope == "top_union" or force_conservative)
        else _feature_split.bh_columns(p_meta)
    )
    return {
        "features": feats_all,
        "coef": coef_meta.astype(np.float32),
        "se": se_meta.astype(np.float32),
        "pvalue": p_meta,
        "qvalue": q_meta,
        "status": np.where(status_all < 0, 0, status_all).astype(np.int32),
        "built_half": np.where(mask_a[feats_all], "B", "A").astype("U1"),
        "n_tested_genome": int(n_genome),
    }


def _fit_fold_basis(
    *,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    f_idx: int,
    is_joint: bool,
    modality: str | None,
    mod_names: list[str] | None,
    mod_specs: dict | None,
    u_spec: dict | None,
    jp: dict | None,
    pca_params: dict,
    gica_spec: dict,
    stored_act: np.ndarray,
    mask_a: np.ndarray,
    pca_samples,
    seed: int,
    dev: str,
):
    """Refit null, PCA, and gICA strictly on ``tr_idx`` and project held-out ``te_idx``."""
    K = stored_act.shape[1]
    oversample, n_power, pca_method = _pca_sketch_params_from_dict(pca_params)
    gparams = gica_spec.get("params", {})
    contrast = str(gica_spec.get("contrast", "jade"))
    obj_weights = gparams.get("modality_weights")
    pca_samp_tr = pca_samples[tr_idx] if pca_samples is not None else None

    if is_joint:
        tr_blocks = {}
        frozen_map = {}
        for m in mod_names:
            ms = mod_specs[m]
            op_tr, fr_m = tl_joint._fit_centred_operator(
                ms["counts"][tr_idx], ms["depth"][tr_idx],
                model=ms["model"], residual=ms["residual"], clip=ms["clip"],
                depth_bins=ms["depth_bins"], block_size=ms["block_size"],
                dispersion=ms["dispersion"], device=dev, return_frozen=True,
            )
            tr_blocks[m] = op_tr
            frozen_map[m] = fr_m

        w_mode = pca_params.get("weight_mode")
        if w_mode == "weights" or (
            w_mode is None and jp.get("w") is None and jp.get("alpha") is None
        ):
            w_list = [float(jp["weights"][m]) for m in mod_names]
        else:
            nc_noise = min(
                int(pca_params.get("noise_n_comps", 60)), max(2, tr_idx.size // 4)
            )
            n_noise = int(pca_params.get("n_noise", 48))
            noise_m, _ = tl_joint._estimate_modality_noise_energies(
                tr_blocks,
                sample_labels=pca_samp_tr,
                noise_n_comps=nc_noise,
                n_noise=n_noise,
                oversample=oversample,
                n_power=n_power,
                pca_method=pca_method,
                seed=int(seed) + f_idx,
            )
            if w_mode == "alpha" or (w_mode is None and jp.get("w") is None):
                resolved = _joint.resolve_joint_weights(noise_m, alpha=jp["alpha"])
            elif w_mode == "default":
                resolved = _joint.resolve_joint_weights(noise_m)
            else:
                resolved = _joint.resolve_joint_weights(noise_m, w=jp["w"])
            w_list = [resolved["block_weights"][m] for m in mod_names]

        op_tr_full = _joint.StackedOperator(
            [tr_blocks[m] for m in mod_names], w_list, names=mod_names
        )
        feat_slice = op_tr_full.slices[modality]
        tr_slices = op_tr_full.slices
        mod_slices = tr_slices if obj_weights is not None else None
    else:
        op_tr_full, fr_u = tl_joint._fit_centred_operator(
            u_spec["counts"][tr_idx], u_spec["depth"][tr_idx],
            model=u_spec["model"], residual=u_spec["residual"], clip=u_spec["clip"],
            depth_bins=u_spec["depth_bins"], block_size=u_spec["block_size"],
            dispersion=u_spec["dispersion"], device=dev, return_frozen=True,
        )
        feat_slice = slice(0, int(u_spec["counts"].shape[1]))
        tr_slices = None
        mod_slices = None

    xp = op_tr_full._xp
    pca_tr = _pca.randomized_pca(
        op_tr_full, K, oversample=oversample, n_power=n_power,
        seed=int(seed) + f_idx, xp=xp, method=pca_method,
    )
    P_tr = np.asarray(pca_tr["components"], dtype=np.float64)
    Z_tr = np.asarray(pca_tr["scores"], dtype=np.float64)
    _pca.require_rank(pca_tr["singular_values"], K, f"feature_split_glm CV fold {f_idx}")
    del op_tr_full, pca_tr
    if is_joint:
        del tr_blocks
    tl_joint._free_gpu(dev)

    ica_tr = feature_ica(
        Z_tr,
        P_tr,
        contrast=contrast,
        modality_slices=mod_slices,
        objective_weights=obj_weights if mod_slices is not None else None,
        max_sweeps=int(gparams.get("max_sweeps", 600)),
        threshold=gparams.get("threshold"),
        schedule_seed=gparams.get("schedule_seed"),
        seed=int(gparams.get("seed", 0)),
        max_iter=int(gparams.get("max_iter", 1000)),
        tol=float(gparams.get("tol", 1e-7)),
        use_gpu=(dev == "gpu"),
    )
    W_tr = P_tr.T @ np.asarray(ica_tr["score_to_activity"], dtype=np.float64)
    L_tr = np.asarray(ica_tr["loadings"], dtype=np.float64).T
    act_tr = np.asarray(ica_tr["activities"], dtype=np.float64)

    cj, signs, tr_r = _align_fold_ics(stored_act[tr_idx], act_tr)
    W_al = W_tr[:, cj] * signs[None, :]
    L_al_mod = (L_tr[:, cj] * signs[None, :])[feat_slice]

    # Build frozen held-out operator(s) using shared alive-feature slicing (NB + Bernoulli)
    if is_joint:
        te_blocks, te_weights, te_names, W_parts = [], [], [], []
        mask_a_te = None
        for m, w_m in zip(mod_names, w_list, strict=True):
            ms = mod_specs[m]
            op_m, alive_m = tl_joint._build_heldout_operator(
                ms["counts"][te_idx], ms["depth"][te_idx], frozen_map[m], device=dev
            )
            if op_m is None:
                if m == modality:
                    raise ValueError(f"CV fold {f_idx}: no training-alive features in {modality!r}")
                continue
            te_blocks.append(op_m)
            te_weights.append(w_m)
            te_names.append(m)
            W_parts.append(W_al[tr_slices[m]][alive_m])
            if m == modality:
                mask_a_te = mask_a[alive_m]
        op_te_full = _joint.StackedOperator(te_blocks, te_weights, names=te_names)
        W_te = np.vstack(W_parts)
        feat_slice_te = op_te_full.slices[modality]
    else:
        op_te_full, alive_u = tl_joint._build_heldout_operator(
            u_spec["counts"][te_idx], u_spec["depth"][te_idx], fr_u, device=dev
        )
        if op_te_full is None:
            raise ValueError(f"CV fold {f_idx}: no training-alive features remain")
        W_te = W_al[alive_u]
        mask_a_te = mask_a[alive_u]
        feat_slice_te = slice(0, int(alive_u.sum()))

    split_te = _feature_split.feature_split_activities(
        op_te_full, W_te, mask_a_te, feature_slice=feat_slice_te
    )
    del op_te_full
    if is_joint:
        del te_blocks, op_m
    tl_joint._free_gpu(dev)
    return split_te, L_al_mod, tr_r


def _run_feature_split_glm_cv(
    *,
    adata,
    adatas,
    modality,
    gica_spec,
    use_pca_key,
    residual_key,
    target_adata,
    target_rk,
    stored_act,
    mod_loadings,
    mask_a,
    Y_csc,
    depth,
    samples,
    fit_fn,
    min_nuc,
    scope,
    m_union,
    m_glm,
    alpha,
    min_abs_coef,
    cv_folds,
    null,
    null_max_features,
    seed,
    dev,
):
    """Held-out nuclei K-fold feature-split GLM evaluation."""
    n_obs, K = stored_act.shape
    folds = _joint.stratified_kfold_splits(
        samples if samples is not None else n_obs, cv_folds, seed=seed
    )
    pca_spec = adata.uns.get(use_pca_key, {})
    pca_params = pca_spec.get("params", {})

    is_joint = adatas is not None
    if is_joint:
        jp = pca_spec
        mod_names = [str(m) for m in jp["modalities"]]
        mod_specs = {
            m: tl_joint._resolve_modality_spec(
                adatas[m],
                residual_key=residual_key[m] if isinstance(residual_key, dict) else residual_key,
            )
            for m in mod_names
        }
        pca_sk = pca_params.get("sample_key")
        pca_samples = (
            tl_joint._lookup_obs_column(pca_sk, adata, *(adatas[m] for m in mod_names))
            if pca_sk is not None
            else None
        )
        u_spec = None
    else:
        jp, mod_names, mod_specs, pca_samples = None, None, None, None
        u_spec = tl_joint._resolve_modality_spec(target_adata, residual_key=target_rk)

    if null and null_max_features is not None and int(null_max_features) < 1:
        raise ValueError(f"null_max_features must be >= 1, got {null_max_features!r}")

    tested_union = np.zeros(Y_csc.shape[1], dtype=bool)
    Y_csr = Y_csc if sparse.isspmatrix_csr(Y_csc) else Y_csc.tocsr()
    is_binom = fit_fn.keywords.get("family") == "binomial"
    fold_glms, fold_null_glms = [], []
    fold_r_ab, fold_r_ab_mod, fold_train_r = [], [], []
    fold_n_sig, fold_glm_frac = [], []
    null_seeds = np.random.SeedSequence([int(seed), 1]).spawn(cv_folds)
    rng_null_cap = np.random.default_rng(np.random.SeedSequence([int(seed), 2]))
    shared_null_feats: np.ndarray | None = None
    null_was_capped = False

    for f_idx, (tr_idx, te_idx) in enumerate(folds):
        split_te, L_al_mod, tr_r = _fit_fold_basis(
            tr_idx=tr_idx, te_idx=te_idx, f_idx=f_idx, is_joint=is_joint, modality=modality,
            mod_names=mod_names, mod_specs=mod_specs, u_spec=u_spec, jp=jp,
            pca_params=pca_params, gica_spec=gica_spec, stored_act=stored_act, mask_a=mask_a,
            pca_samples=pca_samples, seed=seed, dev=dev,
        )

        Y_te, det_te = _slice_fold_counts(
            Y_csr, te_idx, keep_csr=(scope == "top_union"), is_binomial=is_binom
        )
        min_nuc_f = (
            0 if min_nuc == 0 else max(1, round(min_nuc * (te_idx.size / float(n_obs))))
        )
        tested_f = det_te >= min_nuc_f
        tested_idx_f = np.flatnonzero(tested_f)
        if tested_idx_f.size == 0:
            raise ValueError(
                f"CV fold {f_idx}: no features pass scaled min_feature_nuclei={min_nuc_f}"
            )
        tested_union |= tested_f
        f_idx_arr = (
            _select_top_union(L_al_mod, tested_idx_f, m_union)
            if scope == "top_union"
            else None
        )
        samp_te = samples[te_idx] if samples is not None else None

        fg = fit_fn(
            Y_te, mask_a, split_te["A"], split_te["B"],
            depth=depth[te_idx], tested_mask=tested_f, samples=samp_te,
            feature_indices=f_idx_arr, n_tested_genome=int(tested_f.sum()), null=False,
        )
        fold_glms.append(fg)
        fold_r_ab.append(np.asarray(split_te["r_ab"], dtype=np.float64))
        fold_r_ab_mod.append(np.asarray(split_te["r_ab_modality"], dtype=np.float64))
        fold_train_r.append(tr_r)
        ns_f, _, _ = _summarize_glm(fg, alpha=alpha, min_abs_coef=min_abs_coef)
        fold_n_sig.append(ns_f.astype(np.float64))
        fold_glm_frac.append(
            _tail_glm_metrics(
                L_al_mod, tested_f, fg, m_glm=m_glm, alpha=alpha, min_abs_coef=min_abs_coef
            )["glm_frac"]
        )

        if null:
            null_idx = f_idx_arr
            if null_max_features is not None:
                cand_f = f_idx_arr if f_idx_arr is not None else tested_idx_f
                null_idx, shared_null_feats, capped_f = _sample_shared_null_feats(
                    cand_f, mask_a, int(null_max_features), shared_null_feats, rng_null_cap
                )
                null_was_capped = null_was_capped or capped_f
            ng = fit_fn(
                Y_te, mask_a, split_te["A"], split_te["B"],
                depth=depth[te_idx], tested_mask=tested_f, samples=samp_te,
                feature_indices=null_idx, n_tested_genome=int(tested_f.sum()),
                null=True, null_seed=int(null_seeds[f_idx].generate_state(1)[0]),
                null_max_features=None,
            )
            fold_null_glms.append(ng)

    # Pool across folds using exact union of fold-eligible features as BH denominator
    n_genome_union = int(tested_union.sum())
    meta_glm = _meta_combine_fold_glms(
        fold_glms, K=K, scope=scope, n_genome=n_genome_union, mask_a=mask_a
    )
    n_sig, n_sig_fc, min_p = _summarize_glm(meta_glm, alpha=alpha, min_abs_coef=min_abs_coef)
    tail_stats = _tail_glm_metrics(
        mod_loadings, tested_union, meta_glm, m_glm=m_glm, alpha=alpha, min_abs_coef=min_abs_coef
    )

    out = {
        "glm": meta_glm,
        "tested_mask": tested_union,
        "r_ab": np.nanmean(np.vstack(fold_r_ab), axis=0),
        "r_ab_modality": np.nanmean(np.vstack(fold_r_ab_mod), axis=0),
        "cv_train_r": np.mean(np.vstack(fold_train_r), axis=0),
        "n_sig": n_sig,
        "n_sig_fc": n_sig_fc,
        "min_p": min_p,
        "tail_stats": tail_stats,
        "cv_folds_summary": {
            "n_sig": np.vstack(fold_n_sig),
            "glm_frac": np.vstack(fold_glm_frac),
            "r_ab": np.vstack(fold_r_ab),
            "r_ab_modality": np.vstack(fold_r_ab_mod),
            "train_r": np.vstack(fold_train_r),
        },
    }
    if null:
        meta_null = _meta_combine_fold_glms(
            fold_null_glms, K=K, scope=scope, n_genome=n_genome_union, mask_a=mask_a,
            force_conservative=null_was_capped,
        )
        ns_n, ns_fc_n, _ = _summarize_glm(meta_null, alpha=alpha, min_abs_coef=min_abs_coef)
        nt = _tail_glm_metrics(
            mod_loadings, tested_union, meta_null, m_glm=m_glm, alpha=alpha,
            min_abs_coef=min_abs_coef,
        )
        out["null"] = {
            "features": meta_null["features"],
            "n_features_fitted": int(meta_null["features"].size),
            "n_sig": ns_n,
            "n_sig_fc": ns_fc_n,
            "glm_frac_pos": nt["glm_frac_pos"],
            "glm_frac_neg": nt["glm_frac_neg"],
            "glm_frac": nt["glm_frac"],
        }
    return out


def feature_split_glm(
    adata,
    *,
    adatas: dict | None = None,
    modality: str | None = None,
    gica_key: str = "pf_gica",
    residual_key: str | dict[str, str] = "pf_residual",
    layer: str | None = None,
    sample_key: str | None = None,
    depth_key: str | None = None,
    scope: str = "top_union",
    split_mode: str = "auto",
    half_a=None,
    peak_block_bp: int = 1_000_000,
    chrom_key: str = "pf_chrom",
    pos_key: str = "pf_mid",
    family: str = "auto",
    link: str | None = None,
    dispersion="auto",
    min_feature_nuclei: int | None = None,
    chunk_features: int = 10_000,
    max_iter: int = 100,
    tol: float = 1e-8,
    m_union: int = 100,
    m_glm: int = 50,
    alpha: float = 0.05,
    min_abs_coef: float = 0.405,
    cv_folds: int = 2,
    null: bool = False,
    null_max_features: int | None = None,
    seed: int = 0,
    device: str = "auto",
    key_added: str | None = None,
    copy: bool = False,
):
    """Feature-Split Joint GLM screen via ``cuglm`` (unimodal or joint).

    Reconstructs each IC's linear feature weights ``W`` over the residual
    operator, partitions the tested modality's features into disjoint 50/50
    halves ``A`` and ``B`` (leaving the partner modality's weights intact in
    joint multi-modal fits), and fits a chunked joint within-sample GLM of each
    half's features against the activities built from the opposite half:

    .. math::

        \\eta_{ij} = \\log(\\text{depth}_i) + b_{\\text{sample}(i)}
                     + \\sum_{k=1}^{K} \\beta_{jk}\\, \\text{zscore}(\\text{IC}_k^{(-h)})

    Parameters
    ----------
    adata : AnnData carrying a ``tl.gica`` fit under ``gica_key``.
        For a joint multi-modal fit (``tl.joint_pca`` followed by ``tl.gica``),
        pass the joint AnnData as ``adata``, the source modality AnnDatas as
        ``adatas={"rna": rna, "atac": atac}``, and the tested ``modality``.
    scope : ``"top_union"`` (default) or ``"all"``
        - ``"top_union"``: fast IC screen on the union of the top ``m_union``
          positive and negative loaded testable features per IC, with
          conservative genome-wide BH (scaled by ``n_tested_genome``) and
          per-tail ``glm_frac`` confirmation over the top ``m_glm`` features.
        - ``"all"``: full-genome feature membership testing every feature with
          ``n_detected >= min_feature_nuclei`` (pooled genome-wide BH).
    split_mode : ``"auto"``, ``"random"``, or ``"alternating_blocks"``
        ``"auto"`` uses random 50/50 features for NB/RNA and alternating genomic
        blocks (``peak_block_bp``) for Bernoulli/ATAC when coordinates exist.
    family : ``"auto"``, ``"nb"``, or ``"binomial"``
        ``"auto"`` selects NB (``dispersion="glmgampoi"``) for NB nulls and
        ``binomial`` (``link="cloglog"``) for Bernoulli nulls.
    cv_folds : int, default ``2``
        - ``>= 2`` (default, held-out nuclei CV): refits nulls, PCA, and gICA
          strictly on each training fold, projects unseen held-out nuclei
          through the frozen training ``W``, and fits ``cuglm`` strictly on
          held-out nuclei. Per-fold two-sided tests are strictly out-of-sample;
          fold ICs are aligned to the stored full-cohort slots on training rows
          only for exploratory inverse-variance pooling across folds.
        - ``0`` (same-cell locked-IC mode): projects full-cohort ``W`` on the
          same cells used for PCA/gICA. Suitable for fast post-selection
          feature membership on already rank-selected components, but not
          leak-free for weak noise ICs.
    null : bool
        If True, also runs a matched row-wise within-sample shuffled-IC GLM
        calibration check (optionally capped at ``null_max_features``).

    Notes
    -----
    For default RNA depth (total UMI count across all genes), a tested gene
    contributes slightly to the cell's depth scaling of the opposite half's
    residuals. Results are stored in ``adata.uns[gica_key][subkey]`` and
    tabulated via :func:`programfinder.get.feature_split_glm_table` and
    :func:`programfinder.get.feature_split_glm_features`.
    """
    if scope not in ("top_union", "all"):
        raise ValueError(f"scope must be 'top_union' or 'all', got {scope!r}")
    if int(cv_folds) not in (0,) and int(cv_folds) < 2:
        raise ValueError(f"cv_folds must be 0 (same-cell) or >= 2 (held-out CV), got {cv_folds!r}")
    if scope == "top_union" and int(m_glm) > int(m_union):
        raise ValueError(f"m_glm={m_glm} must be <= m_union={m_union} when scope='top_union'")
    cv_folds = int(cv_folds)
    _screen._import_cuglm()

    adata = adata.copy() if copy else adata
    if gica_key not in adata.uns:
        raise KeyError(f"adata.uns[{gica_key!r}] not found; run tl.gica first")

    started = time.time()
    dev = resolve_device(device)
    gica_spec = adata.uns[gica_key]
    use_pca_key = gica_spec["params"]["use_key"]
    comp_key = f"{use_pca_key}_components"
    if comp_key not in adata.varm:
        raise KeyError(f"PCA components {comp_key!r} not found in adata.varm")

    stored_act = np.asarray(adata.obsm[f"X_{gica_key}"], dtype=np.float64)
    loadings_all = np.asarray(adata.varm[f"{gica_key}_loadings"], dtype=np.float64)
    K = stored_act.shape[1]
    V_r = np.asarray(adata.varm[comp_key][:, :K], dtype=np.float64)
    W = V_r @ np.asarray(gica_spec["score_to_activity"], dtype=np.float64)

    # Build centred operator (unimodal or stacked joint multi-modal)
    raw_op = None
    blocks = None
    if adatas is None:
        if modality is not None:
            raise ValueError("pass adatas={...} when specifying modality")
        if not isinstance(residual_key, str):
            raise ValueError("residual_key must be a string for unimodal fits")
        raw_op = residual_operator(adata, key=residual_key, device=dev)
        mean_col = f"{use_pca_key}_mean"
        mean_vec = (
            np.asarray(adata.var[mean_col], dtype=np.float32) if mean_col in adata.var else None
        )
        op = _pca.CentredOperator(raw_op, mean=mean_vec)
        target_adata, target_rk = adata, residual_key
        feature_slice = slice(0, int(adata.n_vars))
        mod_loadings = loadings_all
    else:
        if modality is None or modality not in adatas:
            raise ValueError(
                f"modality must be one of {list(adatas)!r} when adatas is provided, "
                f"got {modality!r}"
            )
        if use_pca_key not in adata.uns or "modalities" not in adata.uns[use_pca_key]:
            raise KeyError(
                f"joint PCA metadata not found under adata.uns[{use_pca_key!r}]; "
                "run tl.joint_pca first"
            )
        jp = adata.uns[use_pca_key]
        mod_names = [str(m) for m in jp["modalities"]]
        ref_obs = np.asarray(adata.obs_names, dtype=str)
        has_fnames = "feature_name" in adata.var
        blocks, block_weights = [], []
        for m in mod_names:
            if m not in adatas:
                raise KeyError(f"modality {m!r} missing from adatas")
            ad_m = adatas[m]
            if not np.array_equal(np.asarray(ad_m.obs_names, dtype=str), ref_obs):
                raise ValueError(f"modality {m!r} obs_names do not match joint adata")
            lo, hi = jp["feature_offsets"][m]
            if has_fnames:
                expected = np.asarray(adata.var["feature_name"].iloc[int(lo):int(hi)], dtype=str)
                got = np.asarray(ad_m.var_names, dtype=str)
                if not np.array_equal(got, expected):
                    raise ValueError(
                        f"modality {m!r} var_names do not match joint adata feature order"
                    )
            elif ad_m.n_vars != (int(hi) - int(lo)):
                raise ValueError(
                    f"modality {m!r} has {ad_m.n_vars} features, expected {int(hi) - int(lo)}"
                )
            rk_m = residual_key[m] if isinstance(residual_key, dict) else residual_key
            blocks.append(_pca.CentredOperator(residual_operator(ad_m, key=rk_m, device=dev)))
            block_weights.append(float(jp["weights"][m]))
        op = _joint.StackedOperator(blocks, block_weights, names=mod_names)
        target_adata = adatas[modality]
        target_rk = residual_key[modality] if isinstance(residual_key, dict) else residual_key
        lo, hi = jp["feature_offsets"][modality]
        feature_slice = slice(int(lo), int(hi))
        mod_loadings = loadings_all[feature_slice]

    res_spec = target_adata.uns[target_rk]
    model = str(res_spec["model"])
    fam = ("binomial" if model == "bernoulli" else "nb") if family == "auto" else family
    if link is not None and fam != "binomial":
        raise ValueError(f"link only applies to family='binomial', got family={fam!r}")

    mask_a, used_split_mode = _resolve_split_mask(
        target_adata, model=model, split_mode=split_mode, half_a=half_a,
        peak_block_bp=peak_block_bp, chrom_key=chrom_key, pos_key=pos_key, seed=seed,
    )

    if cv_folds >= 2:
        xp, _ = _backend(dev)
        Af = np.asarray(
            to_host(op.matmat(np.ascontiguousarray(W, dtype=np.float32)), xp), np.float64
        )
        rebuilt_r = np.abs(_feature_split.col_corr(Af, stored_act))
        split_act = None
    else:
        split_act = _feature_split.feature_split_activities(
            op, W, mask_a, feature_slice=feature_slice, stored_activities=stored_act,
        )
        Af = split_act["full"]
        rebuilt_r = split_act["rebuilt_r"]
    del op, raw_op, blocks
    tl_joint._free_gpu(dev)

    # Resolve GLM inputs (copy=True avoids mutating caller CSC float32 buffers in-place)
    use_layer = layer if layer is not None else res_spec.get("layer")
    Y_csc = sparse.csc_matrix(_counts(target_adata, use_layer), dtype=np.float32, copy=True)
    Y_csc.sum_duplicates()
    Y_csc.eliminate_zeros()
    detected = np.diff(Y_csc.indptr)

    lnk = ("cloglog" if fam == "binomial" else None) if link is None else link
    is_auto_disp = isinstance(dispersion, str) and dispersion == "auto"
    if fam != "nb":
        disp = None
    elif is_auto_disp:
        disp = "glmgampoi"
    else:
        disp = dispersion

    min_nuc = (100 if fam == "nb" else 0) if min_feature_nuclei is None else int(min_feature_nuclei)
    tested_mask = detected >= min_nuc
    tested_idx = np.flatnonzero(tested_mask)
    if cv_folds == 0 and tested_idx.size == 0:
        max_det = int(detected.max()) if detected.size else 0
        raise ValueError(
            f"no features pass min_feature_nuclei={min_nuc} (max detected={max_det})"
        )

    spec_depth_key = res_spec.get("depth_key")
    if depth_key is not None:
        depth_src = target_adata.obs if depth_key in target_adata.obs else adata.obs
        depth = np.asarray(depth_src[depth_key], dtype=np.float64)
    elif spec_depth_key is not None and spec_depth_key in target_adata.obs:
        depth = np.asarray(target_adata.obs[spec_depth_key], dtype=np.float64)
    elif f"{target_rk}_depth" in target_adata.obs:
        depth = np.asarray(target_adata.obs[f"{target_rk}_depth"], dtype=np.float64)
    else:
        depth = np.maximum(np.asarray(Y_csr.sum(axis=1)).ravel().astype(np.float64), 1.0)

    samples = None
    if sample_key is not None:
        if sample_key in adata.obs:
            samples = adata.obs[sample_key].astype(str).to_numpy()
        elif sample_key in target_adata.obs:
            samples = target_adata.obs[sample_key].astype(str).to_numpy()
        else:
            raise KeyError(f"sample_key {sample_key!r} not found in adata.obs")

    eff_support = _stability.effective_support(Af)
    bshare = (
        _feature_split.between_sample_share(Af, samples)
        if samples is not None
        else np.full(K, np.nan, dtype=np.float64)
    )

    fit_fn = partial(
        _feature_split.fit_feature_split_glm,
        family=fam,
        link=lnk,
        dispersion=disp,
        chunk_features=chunk_features,
        max_iter=max_iter,
        tol=tol,
        device=dev,
    )

    if cv_folds >= 2:
        cv_out = _run_feature_split_glm_cv(
            adata=adata, adatas=adatas, modality=modality, gica_spec=gica_spec,
            use_pca_key=use_pca_key, residual_key=residual_key, target_adata=target_adata,
            target_rk=target_rk, stored_act=stored_act, mod_loadings=mod_loadings,
            mask_a=mask_a, Y_csc=Y_csc, depth=depth, samples=samples, fit_fn=fit_fn,
            min_nuc=min_nuc, scope=scope, m_union=m_union, m_glm=m_glm,
            alpha=float(alpha), min_abs_coef=float(min_abs_coef), cv_folds=cv_folds,
            null=null, null_max_features=null_max_features, seed=seed, dev=dev,
        )
        real_glm = cv_out["glm"]
        tested_out = cv_out["tested_mask"]
        r_ab_out, r_ab_mod_out = cv_out["r_ab"], cv_out["r_ab_modality"]
        n_sig, n_sig_fc, min_p = cv_out["n_sig"], cv_out["n_sig_fc"], cv_out["min_p"]
        tail_stats = cv_out["tail_stats"]
    else:
        feat_indices = (
            _select_top_union(mod_loadings, tested_idx, m_union) if scope == "top_union" else None
        )
        real_glm = fit_fn(
            Y_csc, mask_a, split_act["A"], split_act["B"],
            depth=depth, tested_mask=tested_mask, samples=samples,
            feature_indices=feat_indices, n_tested_genome=int(tested_mask.sum()), null=False,
        )
        tested_out = tested_mask
        r_ab_out, r_ab_mod_out = split_act["r_ab"], split_act["r_ab_modality"]
        n_sig, n_sig_fc, min_p = _summarize_glm(
            real_glm, alpha=float(alpha), min_abs_coef=float(min_abs_coef)
        )
        tail_stats = _tail_glm_metrics(
            mod_loadings, tested_mask, real_glm, m_glm=m_glm,
            alpha=float(alpha), min_abs_coef=float(min_abs_coef),
        )

    if disp is None or isinstance(disp, str):
        disp_param = disp
    elif isinstance(disp, numbers.Real) and not isinstance(disp, (bool, np.bool_)):
        disp_param = float(disp)
    else:
        disp_param = "array"

    result = {
        "feature_names": np.asarray(target_adata.var_names[real_glm["features"]], dtype=str),
        "features": real_glm["features"],
        "coef": real_glm["coef"],
        "se": real_glm["se"],
        "pvalue": real_glm["pvalue"],
        "qvalue": real_glm["qvalue"],
        "status": real_glm["status"],
        "built_half": real_glm["built_half"],
        "half_a": mask_a,
        "tested_mask": tested_out,
        "n_tested_genome": int(real_glm["n_tested_genome"]),
        "n_features_fitted": int(real_glm["features"].size),
        "effective_support": eff_support,
        "rebuilt_r": rebuilt_r,
        "r_ab": r_ab_out,
        "r_ab_modality": r_ab_mod_out,
        "between_sample_share": bshare,
        "n_sig": n_sig,
        "n_sig_fc": n_sig_fc,
        "min_p": min_p,
        **tail_stats,
        "params": {
            "scope": scope,
            "modality": modality,
            "gica_key": gica_key,
            "pca_key": use_pca_key,
            "split_mode": used_split_mode,
            "family": fam,
            "link": lnk,
            "dispersion": disp_param,
            "min_feature_nuclei": int(min_nuc),
            "chunk_features": int(chunk_features),
            "max_iter": int(max_iter),
            "m_union": int(m_union),
            "m_glm": int(m_glm),
            "alpha": float(alpha),
            "min_abs_coef": float(min_abs_coef),
            "sample_key": sample_key,
            "cv_folds": int(cv_folds),
            "null": bool(null),
            "null_max_features": None if null_max_features is None else int(null_max_features),
            "seed": int(seed),
            "device": dev,
        },
    }
    if cv_folds >= 2:
        result["cv_train_r"] = cv_out["cv_train_r"]
        result["cv_folds_summary"] = cv_out["cv_folds_summary"]
        if "null" in cv_out:
            result["null"] = cv_out["null"]
    elif null:
        null_seed_0 = int(np.random.SeedSequence([int(seed), 1]).generate_state(1)[0])
        null_glm = fit_fn(
            Y_csc, mask_a, split_act["A"], split_act["B"],
            depth=depth, tested_mask=tested_mask, samples=samples,
            feature_indices=feat_indices, n_tested_genome=int(tested_mask.sum()),
            null=True, null_seed=null_seed_0, null_max_features=null_max_features,
        )
        ns_n, ns_fc_n, _ = _summarize_glm(
            null_glm, alpha=float(alpha), min_abs_coef=float(min_abs_coef)
        )
        null_tail = _tail_glm_metrics(
            mod_loadings, tested_mask, null_glm, m_glm=m_glm,
            alpha=float(alpha), min_abs_coef=float(min_abs_coef),
        )
        result["null"] = {
            "features": null_glm["features"],
            "n_features_fitted": int(null_glm["features"].size),
            "n_sig": ns_n,
            "n_sig_fc": ns_fc_n,
            "glm_frac_pos": null_tail["glm_frac_pos"],
            "glm_frac_neg": null_tail["glm_frac_neg"],
            "glm_frac": null_tail["glm_frac"],
        }

    result["runtime_s"] = round(time.time() - started, 2)

    subkey = (
        key_added
        if key_added is not None
        else (f"feature_split_glm_{modality}" if modality is not None else "feature_split_glm")
    )
    adata.uns[gica_key][subkey] = result
    return adata if copy else None
