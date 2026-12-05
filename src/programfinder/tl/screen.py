"""Rank screening for feature-space ICA on AnnData.

    pf.pp.residual_null(adata, model="nb", clip=30)
    pf.tl.pca(adata, n_comps=100)
    pf.tl.rank_screen(adata, ranks=[10, 20, 30, 50, 75])
    pf.get.rank_screen_table(adata)               # one row per rank
    pf.get.screen_table(adata, key="pf_rank_screen", rank=50)  # one row per IC
    pf.pl.rank_screen(adata)

Or evaluate the four diagnostics on a single already-fitted ``tl.gica``::

    pf.tl.gica(adata, n_comps=50)
    pf.tl.gica_screen(adata)
    pf.get.screen_table(adata)
"""

from __future__ import annotations

import time

import numpy as np
from scipy import sparse

from .. import _pca, _screen
from .._backend import _backend, resolve_device
from .._basis import CONTRASTS, feature_ica
from .._residual import BernoulliResidualOperator, NBResidualOperator, _null_parameters
from ..pp import _counts, residual_operator
from .decomposition import _span

__all__ = ["RANK_SCREEN_METHODS", "gica_screen", "rank_screen"]

RANK_SCREEN_METHODS = ("glm", "cross_split", "both")


def _encode_covariates(adata, covariates_key):
    """Build a numeric (n_obs, p_cov) covariate matrix from ``adata.obs``."""
    if covariates_key is None:
        return None
    import pandas as pd

    keys = [covariates_key] if isinstance(covariates_key, str) else list(covariates_key)
    if not keys:
        return None
    blocks = []
    for col in keys:
        if col not in adata.obs:
            raise KeyError(f"covariate {col!r} not found in adata.obs")
        series = adata.obs[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            vals = series.to_numpy(dtype=np.float64)[:, None]
            if not np.isfinite(vals).all():
                raise ValueError(f"covariate {col!r} contains non-finite values")
            blocks.append(vals)
        else:
            dummies = pd.get_dummies(series, drop_first=True, dtype=np.float64)
            if dummies.shape[1] > 0:
                blocks.append(dummies.to_numpy(dtype=np.float64))
    if not blocks:
        return None
    return np.hstack(blocks)


def _resolve_glm_inputs(
    adata,
    *,
    residual_key,
    layer,
    family,
    link,
    dispersion,
    size_factors_key,
    covariates_key,
):
    """Resolve response matrix, GLM family/link, dispersion, size factors, covariates."""
    res_spec = adata.uns.get(residual_key) if residual_key is not None else None
    use_layer = (
        layer if layer is not None else (res_spec["layer"] if res_spec is not None else None)
    )
    counts = _counts(adata, use_layer)

    if family == "auto":
        if res_spec is not None and res_spec["model"] == "bernoulli":
            fam = "binomial"
            lnk = "cloglog" if link is None else link
        else:
            fam = "nb"
            lnk = link
    else:
        fam = family
        lnk = link

    if dispersion == "auto":
        if fam == "nb":
            disp_col = f"{residual_key}_dispersion" if residual_key is not None else None
            if (
                res_spec is not None
                and res_spec["model"] == "nb"
                and disp_col in adata.var
            ):
                disp = np.asarray(adata.var[disp_col], dtype=np.float64)
            else:
                disp = "glmgampoi"
        else:
            disp = None
    else:
        disp = dispersion if fam == "nb" else None

    needs_sf = fam in ("nb", "poisson") or (fam == "binomial" and lnk == "cloglog")
    if size_factors_key is not None:
        sf = np.asarray(adata.obs[size_factors_key], dtype=np.float64)
    elif needs_sf:
        depth_col = f"{residual_key}_depth" if residual_key is not None else None
        if res_spec is not None and depth_col in adata.obs:
            depth = np.asarray(adata.obs[depth_col], dtype=np.float64)
            sf = depth / depth.mean() if res_spec["model"] == "bernoulli" else depth
        else:
            depth = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
            sf = depth / depth.mean()
    else:
        sf = None

    covariates = _encode_covariates(adata, covariates_key)
    return counts, fam, lnk, disp, sf, covariates


def _gene_vectors(adata, pca_key, *, weight_by_sv=True):
    """(n_features, R_max) loading vectors from the stored PCA."""
    comp_key = f"{pca_key}_components"
    if comp_key not in adata.varm:
        raise KeyError(f"no PCA components under {comp_key!r}; run tl.pca first")
    V = np.asarray(adata.varm[comp_key], dtype=np.float64)
    if weight_by_sv and pca_key in adata.uns and "singular_values" in adata.uns[pca_key]:
        sv = np.asarray(adata.uns[pca_key]["singular_values"], dtype=np.float64)
        V = V * sv[None, : V.shape[1]]
    return V


def _knn_graph(adata, pca_key, *, neighbors_key, n_neighbors, use_gpu):
    """Either row-normalise an existing ``adata.obsp`` graph or build exact kNN on PCA."""
    if neighbors_key is not None:
        if neighbors_key not in adata.obsp:
            raise KeyError(f"neighbors graph {neighbors_key!r} not found in adata.obsp")
        return _screen.row_normalize_graph(adata.obsp[neighbors_key])
    scores_key = f"X_{pca_key}"
    if scores_key not in adata.obsm:
        raise KeyError(f"no PCA scores under {scores_key!r}; run tl.pca first")
    return _screen.build_knn_graph(
        adata.obsm[scores_key], n_neighbors=n_neighbors, use_gpu=use_gpu
    )


def _expression_for_merge(adata, residual_key, counts, device):
    """Prefer the matrix-free residual operator when recorded, else raw counts."""
    if residual_key is not None and residual_key in adata.uns:
        return residual_operator(adata, key=residual_key, device=device)
    return counts


def _evaluate_basis(
    activities,
    loadings_rows,
    *,
    counts,
    expression,
    gene_vectors,
    knn_graph,
    coherence_null,
    glm_null,
    family,
    link,
    dispersion,
    size_factors,
    covariates,
    glm_mode,
    glm_test,
    alpha,
    min_abs_coef,
    min_hits,
    top_n,
    pole,
    noise_floor,
    n_random,
    seed,
    split_r,
    knn_min,
    device,
    batch_size,
    glm_tol,
    glm_max_iter,
):
    """Run all four screening diagnostics on one (activities, loadings) basis."""
    use_gpu = device == "gpu"
    glm = _screen.glm_hits(
        counts,
        activities,
        family=family,
        link=link,
        dispersion=dispersion,
        size_factors=size_factors,
        covariates=covariates,
        mode=glm_mode,
        test=glm_test,
        alpha=alpha,
        min_abs_coef=min_abs_coef,
        min_hits=min_hits,
        device=device,
        null_fit=glm_null,
        batch_size=batch_size,
        tol=glm_tol,
        max_iter=glm_max_iter,
    )
    merge = _screen.merge_effective_rank(
        loadings_rows,
        expression,
        top_n=top_n,
        pole=pole,
        noise_floor=noise_floor,
        use_gpu=use_gpu,
    )
    coh = _screen.loading_coherence(
        loadings_rows,
        gene_vectors,
        top_n=top_n,
        pole=pole,
        n_random=n_random,
        seed=seed,
        null=coherence_null,
        use_gpu=use_gpu,
    )
    split = _screen.activity_splitting(activities, split_r=split_r)
    knn = _screen.knn_coherence(
        activities, knn_graph, knn_min=knn_min, use_gpu=use_gpu
    )

    per_ic = {
        "glm_n_hits": glm["n_hits"],
        "glm_pass": glm["pass_mask"],
        "glm_n_tested": glm["n_tested"],
        "merge_effective_rank": merge["effective_rank"],
        "merge_top_eigenvalue": merge["top_eigenvalue"],
        "merge_n_modes": merge["n_modes_above_floor"],
        "merge_mean_abs_corr": merge["mean_abs_corr"],
        "loading_coherence": coh["coherence"],
        "loading_coherence_z": coh["coherence_z"],
        "loading_coherence_ratio": coh["coherence_ratio"],
        "loading_coherence_null_mean": coh["null_mean"],
        "loading_coherence_null_sd": coh["null_sd"],
        "split_max_abs_r": split["max_abs_r"],
        "split_partner_r": split["partner_r"],
        "split_partner": split["partner"],
        "split_mask": split["split_mask"],
        "activity_corr": split["corr"],
        "knn_coherence": knn["coherence"],
        "salt_and_pepper": knn["salt_and_pepper"],
    }
    per_ic["summary"] = _screen.summarize_rank(per_ic)
    return per_ic


def gica_screen(
    adata,
    *,
    key="pf_gica",
    residual_key="pf_residual",
    layer=None,
    family="auto",
    link=None,
    dispersion="auto",
    size_factors_key=None,
    covariates_key=None,
    glm_mode="marginal",
    glm_test=None,
    alpha=0.05,
    min_abs_coef=0.0,
    min_hits=5,
    top_n=30,
    pole="abs",
    noise_floor="mp",
    n_random=200,
    weight_by_sv=True,
    split_r=0.5,
    neighbors_key=None,
    n_neighbors=15,
    knn_min=0.1,
    seed=0,
    device="auto",
    batch_size=None,
    glm_tol=1e-8,
    glm_max_iter=100,
    copy=False,
):
    """Evaluate the four rank-screening metrics on a stored ``tl.gica`` fit.

    Computes per-IC:

    1. **GLM hits** (``cuglm``): ``glm_n_hits`` and ``glm_pass`` (``>= min_hits``);
    2. **Merging**: ``merge_effective_rank`` (effective rank of top-gene
       residual correlations above the MP noise edge) and
       ``loading_coherence`` / ``loading_coherence_z`` (top-gene PCA loading
       coherence vs random gene sets);
    3. **Splitting**: ``split_max_abs_r`` (largest ``|r|`` of cell activity
       with another IC) and ``split_partner``;
    4. **kNN coherence**: ``knn_coherence`` (Moran's I on the cell kNN graph)
       and ``salt_and_pepper`` (``< knn_min``).

    Stores per-IC arrays and their scalar ``summary`` in
    ``adata.uns[key]["screen"]``; tabulate with :func:`programfinder.get.screen_table`.
    """
    adata = adata.copy() if copy else adata
    if key not in adata.uns:
        raise KeyError(f"adata.uns[{key!r}] not found; run tl.gica first")
    spec = adata.uns[key]
    pca_key = spec["params"]["use_key"]
    dev = resolve_device(device)
    use_gpu = dev == "gpu"

    activities = np.asarray(adata.obsm[f"X_{key}"], dtype=np.float64)
    loadings_rows = np.asarray(adata.varm[f"{key}_loadings"], dtype=np.float64).T

    counts, fam, lnk, disp, sf, covariates = _resolve_glm_inputs(
        adata,
        residual_key=residual_key,
        layer=layer,
        family=family,
        link=link,
        dispersion=dispersion,
        size_factors_key=size_factors_key,
        covariates_key=covariates_key,
    )
    expression = _expression_for_merge(adata, residual_key, counts, dev)
    gene_vecs = _gene_vectors(adata, pca_key, weight_by_sv=weight_by_sv)
    knn_graph = _knn_graph(
        adata, pca_key, neighbors_key=neighbors_key, n_neighbors=n_neighbors, use_gpu=use_gpu
    )

    started = time.time()
    result = _evaluate_basis(
        activities,
        loadings_rows,
        counts=counts,
        expression=expression,
        gene_vectors=gene_vecs,
        knn_graph=knn_graph,
        coherence_null=None,
        glm_null=None,
        family=fam,
        link=lnk,
        dispersion=disp,
        size_factors=sf,
        covariates=covariates,
        glm_mode=glm_mode,
        glm_test=glm_test,
        alpha=alpha,
        min_abs_coef=min_abs_coef,
        min_hits=min_hits,
        top_n=top_n,
        pole=pole,
        noise_floor=noise_floor,
        n_random=n_random,
        seed=seed,
        split_r=split_r,
        knn_min=knn_min,
        device=dev,
        batch_size=batch_size,
        glm_tol=glm_tol,
        glm_max_iter=glm_max_iter,
    )
    effective_test = glm_test if glm_test is not None else (
        "lrt" if glm_mode == "marginal" else "wald"
    )
    result["params"] = {
        "family": fam,
        "link": lnk,
        "glm_mode": glm_mode,
        "glm_test": effective_test,
        "alpha": float(alpha),
        "min_abs_coef": float(min_abs_coef),
        "min_hits": int(min_hits),
        "top_n": int(top_n),
        "pole": pole,
        "noise_floor": noise_floor,
        "n_random": int(n_random),
        "weight_by_sv": bool(weight_by_sv),
        "split_r": float(split_r),
        "neighbors_key": neighbors_key,
        "n_neighbors": int(n_neighbors),
        "knn_min": float(knn_min),
        "seed": int(seed),
        "device": dev,
    }
    result["runtime_s"] = round(time.time() - started, 2)
    adata.uns[key]["screen"] = result
    return adata if copy else None


def _parse_count_split(count_split, *, family=None, counts=None):
    if count_split is None or count_split is False:
        return None
    if count_split == "auto":
        if family not in ("nb", "poisson"):
            return None
        from scipy import sparse as _sp
        data = counts.data if _sp.issparse(counts) else np.asarray(counts).ravel()
        if data.size and (
            not np.all(np.isfinite(data))
            or np.any(data < 0)
            or np.any(np.floor(data) != data)
        ):
            return None
        return 0.5
    if count_split is True:
        return 0.5
    if isinstance(count_split, (int, float, np.integer, np.floating)):
        p = float(count_split)
        if np.isfinite(p) and 0.0 < p < 1.0:
            return p
    raise ValueError(
        f"count_split must be 'auto', None, bool, or a float in (0, 1), got {count_split!r}"
    )


def _split_nb_operator(adata, counts_part, *, residual_key, device):
    """Build an NBResidualOperator on one half of a count split, inheriting
    the recorded residual settings without leaking parameters across halves.
    """
    depth = np.maximum(np.asarray(counts_part.sum(axis=1)).ravel().astype(np.float64), 1.0)
    sf = depth / depth.mean()
    spec = adata.uns.get(residual_key) if residual_key is not None else None
    if spec is not None and spec.get("model") == "nb":
        res_type = spec.get("residual", "pearson")
        depth_bins = spec["depth_bins"]
        depth_bins = None if depth_bins is None else int(depth_bins)
        block_size = int(spec["block_size"])
        clip = spec.get("clip")
        disp_spec = None
        if res_type == "deviance":
            disp_col = f"{residual_key}_dispersion"
            if disp_col in adata.var:
                arr = np.asarray(adata.var[disp_col], dtype=np.float64)
                disp_spec = float(arr[0]) if arr.size and np.ptp(arr) == 0.0 else "mom"
    else:
        res_type, depth_bins, block_size, clip, disp_spec = "pearson", 256, 512, None, None
    op = NBResidualOperator(
        counts_part,
        size_factors=sf,
        depth_bins=depth_bins,
        block_size=block_size,
        device=device,
        clip=clip,
        residual=res_type,
        dispersion=disp_spec,
    )
    return op, sf


def _subset_residual_operator(adata, counts_csr, rows, *, residual_key, device):
    """Build an independent residual operator on a subset of cells ``rows``.

    Supports both NB and Bernoulli nulls recorded by :func:`pp.residual_null`,
    re-estimating feature null parameters strictly on ``rows`` so disjoint cell
    splits share no information.
    """
    counts_sub = counts_csr[rows]
    spec = adata.uns.get(residual_key) if residual_key is not None else None
    model = spec.get("model", "nb") if spec is not None else "nb"
    res_type = spec.get("residual", "pearson") if spec is not None else "pearson"
    depth_bins = spec["depth_bins"] if spec is not None else 256
    if depth_bins is not None:
        depth_bins = min(int(depth_bins), len(rows))
    block_size = int(spec["block_size"]) if spec is not None else 512
    clip = spec.get("clip") if spec is not None else None

    if model == "bernoulli":
        depth_col = f"{residual_key}_depth" if residual_key is not None else None
        if depth_col is not None and depth_col in adata.obs:
            depths_sub = np.asarray(adata.obs[depth_col], dtype=np.float64)[rows]
        else:
            depths_sub = np.asarray(counts_sub.sum(axis=1)).ravel().astype(np.float64)
        return BernoulliResidualOperator(
            counts_sub,
            depths=depths_sub,
            depth_bins=depth_bins,
            block_size=block_size,
            device=device,
            clip=clip,
            residual=res_type,
        )

    depth_col = f"{residual_key}_depth" if residual_key is not None else None
    if (
        spec is not None
        and spec.get("depth_key") is not None
        and depth_col is not None
        and depth_col in adata.obs
    ):
        d = np.asarray(adata.obs[depth_col], dtype=np.float64)[rows]
        sf_sub = d / d.mean()
    else:
        depth_sub = np.maximum(
            np.asarray(counts_sub.sum(axis=1)).ravel().astype(np.float64), 1.0
        )
        sf_sub = depth_sub / depth_sub.mean()

    disp_spec = None
    if res_type == "deviance" and spec is not None:
        disp_col = f"{residual_key}_dispersion"
        if disp_col in adata.var:
            arr = np.asarray(adata.var[disp_col], dtype=np.float64)
            disp_spec = float(arr[0]) if arr.size and np.ptp(arr) == 0.0 else "mom"

    return NBResidualOperator(
        counts_sub,
        size_factors=sf_sub,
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
    if isinstance(n_splits, (bool, np.bool_)) or int(n_splits) < 1:
        raise ValueError(f"n_splits must be an integer >= 1, got {n_splits!r}")
    n_splits = int(n_splits)
    if isinstance(min_r, (bool, np.bool_)) or not (0.0 < float(min_r) < 1.0):
        raise ValueError(f"min_r must lie strictly in (0, 1), got {min_r!r}")
    min_r = float(min_r)

    n_obs = int(adata.n_obs)
    n_half = n_obs // 2
    max_r = ranks_list[-1]
    if n_half < max_r:
        raise ValueError(
            f"cross_split requires at least 2 * max(ranks) cells ({2 * max_r}), "
            f"got {n_obs}"
        )
    if max_r > adata.n_vars:
        raise ValueError(
            f"max(ranks)={max_r} exceeds n_vars={adata.n_vars}"
        )

    res_spec = adata.uns.get(residual_key) if residual_key is not None else None
    use_layer = (
        layer if layer is not None else (res_spec["layer"] if res_spec is not None else None)
    )
    counts = _counts(adata, use_layer)
    counts_csr = counts.tocsr() if sparse.issparse(counts) else np.asarray(counts)

    pca_params = (
        adata.uns[use_key].get("params", {})
        if use_key in adata.uns and isinstance(adata.uns[use_key], dict)
        else {}
    )
    oversample = int(pca_params.get("oversample", 20))
    n_power = int(pca_params.get("n_power", 7))
    xp, _ = _backend(device)
    use_gpu = device == "gpu"

    r_sym_by_rank = {r: np.empty((n_splits, r), dtype=np.float64) for r in ranks_list}
    r_min_by_rank = {r: np.empty((n_splits, r), dtype=np.float64) for r in ranks_list}

    rng = np.random.default_rng(seed)
    for s in range(n_splits):
        perm = rng.permutation(n_obs)
        rows_a = perm[:n_half]
        rows_b = perm[n_half:]

        op_a = _pca.CentredOperator(
            _subset_residual_operator(
                adata, counts_csr, rows_a, residual_key=residual_key, device=device
            )
        )
        op_b = _pca.CentredOperator(
            _subset_residual_operator(
                adata, counts_csr, rows_b, residual_key=residual_key, device=device
            )
        )
        pca_a = _pca.randomized_pca(
            op_a,
            max_r,
            oversample=oversample,
            n_power=n_power,
            seed=int(seed) + 2 * s,
            xp=xp,
        )
        pca_b = _pca.randomized_pca(
            op_b,
            max_r,
            oversample=oversample,
            n_power=n_power,
            seed=int(seed) + 2 * s + 1,
            xp=xp,
        )
        scores_a = np.asarray(pca_a["scores"], dtype=np.float64)
        comps_a = np.asarray(pca_a["components"], dtype=np.float64)
        scores_b = np.asarray(pca_b["scores"], dtype=np.float64)
        comps_b = np.asarray(pca_b["components"], dtype=np.float64)

        for r in ranks_list:
            fit_a = feature_ica(
                scores_a[:, :r],
                comps_a[:r],
                contrast=contrast,
                use_gpu=use_gpu,
                max_sweeps=max_sweeps,
                threshold=threshold,
                schedule_seed=schedule_seed,
                seed=int(seed) + 2 * s,
                max_iter=max_iter,
                tol=tol,
            )
            fit_b = feature_ica(
                scores_b[:, :r],
                comps_b[:r],
                contrast=contrast,
                use_gpu=use_gpu,
                max_sweeps=max_sweeps,
                threshold=threshold,
                schedule_seed=schedule_seed,
                seed=int(seed) + 2 * s + 1,
                max_iter=max_iter,
                tol=tol,
            )
            proj_ba = _screen.cross_project_activities(
                op_b, comps_a[:r], fit_a["score_to_activity"]
            )
            proj_ab = _screen.cross_project_activities(
                op_a, comps_b[:r], fit_b["score_to_activity"]
            )
            matched = _screen.cross_split_match(
                fit_a["activities"], fit_b["activities"], proj_ba, proj_ab
            )
            r_sym_by_rank[r][s] = matched["r_sym"]
            r_min_by_rank[r][s] = matched["r_min"]

        del op_a, op_b

    per_rank_cs = {}
    summaries_cs = []
    for r in ranks_list:
        r_sym = r_sym_by_rank[r]
        r_min = r_min_by_rank[r]
        mean_r_sym = r_sym.mean(axis=0)
        std_r_sym = r_sym.std(axis=0)
        mean_r_min = r_min.mean(axis=0)
        n_pass_splits = (r_sym >= min_r).sum(axis=1).astype(np.float64)
        summary_r = {
            "rank": int(r),
            "n_cross_split_pass": float(n_pass_splits.mean()),
            "n_cross_split_pass_std": float(n_pass_splits.std()),
            "frac_cross_split_pass": float(n_pass_splits.mean() / r),
            "median_cross_split_r": float(np.median(r_sym)),
            "min_cross_split_r": float(mean_r_sym.min()) if mean_r_sym.size else np.nan,
        }
        per_rank_cs[str(r)] = {
            "cross_split_r_sym": r_sym,
            "cross_split_r_min": r_min,
            "cross_split_mean_r_sym": mean_r_sym,
            "cross_split_std_r_sym": std_r_sym,
            "cross_split_mean_r_min": mean_r_min,
            "cross_split_pass": mean_r_sym >= min_r,
            "summary": summary_r,
        }
        summaries_cs.append(summary_r)

    summary_cols = list(summaries_cs[0].keys())
    summary_arrays = {
        col: np.asarray([s[col] for s in summaries_cs]) for col in summary_cols
    }
    n_pass_arr = np.asarray(summary_arrays["n_cross_split_pass"], dtype=np.float64)
    n_plateau = float(n_pass_arr.max()) if n_pass_arr.size else 0.0
    plateau_rank = int(ranks_list[int(np.argmax(n_pass_arr == n_plateau))])
    return per_rank_cs, summary_arrays, plateau_rank, n_plateau


def rank_screen(
    adata,
    ranks,
    *,
    method="glm",
    contrast="jade",
    use_key="pf_pca",
    residual_key="pf_residual",
    key_added="pf_rank_screen",
    keep_fits=False,
    count_split="auto",
    n_splits=3,
    min_r=0.30,
    layer=None,
    family="auto",
    link=None,
    dispersion="auto",
    size_factors_key=None,
    covariates_key=None,
    glm_mode="joint",
    glm_test=None,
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
    batch_size=None,
    glm_tol=1e-8,
    glm_max_iter=100,
    copy=False,
):
    """Screen ICA ranks via count-split GLM hits and/or cell-split cross-projection ICA.

    ``method`` chooses the screening criterion:

    - ``"glm"`` (default): **count-split GLM-hit plateau**. For count models
      (``nb`` / ``poisson``), integer counts are split by default
      (``count_split="auto"`` -> 50/50) via Binomial thinning
      ``X_fit ~ Binomial(X, p)``, ``X_test = X - X_fit`` (Neufeld et al. 2024).
      PCA and feature-space gICA are fitted on ``X_fit`` at every rank ``r`` in
      ``ranks``, and ``cuglm`` tests each IC's cell activity against the
      independent ``X_test`` counts. Spurious ICs collapse to ~0 held-out hits,
      so ``n_glm_pass`` plateaus once all true programs have entered the PC
      subspace. Pass ``count_split=False`` for in-sample screening (automatic
      for Bernoulli / binomial data).
    - ``"cross_split"``: **cell-split cross-projection ICA**. Modality-agnostic
      (works on NB RNA, Bernoulli ATAC, and joint multimodal operators without
      ``cuglm``). Repeats ``n_splits`` disjoint 50/50 cell partitions; fits
      independent residual nulls, PCA, and feature-space gICA on halves A and B;
      cross-projects B cells through A's readout filter and A cells through B's
      filter without materializing dense residuals; and Hungarian-matches
      components on the symmetrized activity correlation
      ``r_sym = 0.5 * (|r(A_hat_{B<-A}, A_B)| + |r(A_A, A_hat_{A<-B})|)``.
      True programs stay reproducible (``r_sym >= min_r``) while noise and
      few-cell outlier bursts collapse to the null floor (~0.1), producing a
      clean ``n_cross_split_pass`` plateau.
    - ``"both"``: runs both methods and stores both plateaus side by side.

    ``adata``'s full-data PCA and gICA are left untouched.

    Stores
    ------
    ``adata.uns[key_added]`` : dict with
        - ``method``: ``"glm"``, ``"cross_split"``, or ``"both"``
        - ``ranks``: sorted int64 array of screened ranks
        - ``plateau_rank``: smallest screened rank attaining ``n_plateau_programs``
        - ``n_plateau_programs``: plateau program count (GLM for ``"glm"`` /
          ``"both"``, cross-split for ``"cross_split"``)
        - ``cross_split_plateau_rank``, ``n_cross_split_plateau_programs``:
          added when ``method="both"``
        - ``summary``: dict of rank-aligned 1D arrays (tabulate via
          :func:`programfinder.get.rank_screen_table`)
        - ``per_rank``: dict mapping ``str(r)`` to that rank's per-IC results
          (tabulate via ``pf.get.screen_table(adata, key=key_added, rank=r)``)
        - ``params``, ``runtime_s``

    If ``keep_fits=True`` (only for ``method="glm"`` or ``"both"``), also stores
    each rank's gICA fit under ``f"{key_added}_r{r}"`` in the same layout as
    ``tl.gica``.
    """
    if method not in RANK_SCREEN_METHODS:
        raise ValueError(
            f"method must be one of {RANK_SCREEN_METHODS}, got {method!r}"
        )
    if contrast not in CONTRASTS:
        raise ValueError(f"contrast must be one of {CONTRASTS}, got {contrast!r}")
    if method == "cross_split" and keep_fits:
        raise ValueError("keep_fits=True is only supported when method is 'glm' or 'both'")
    ranks_list = sorted({int(r) for r in ranks})
    if not ranks_list or ranks_list[0] < 2:
        raise ValueError(f"ranks must be integers >= 2, got {ranks!r}")

    adata = adata.copy() if copy else adata
    started = time.time()
    dev = resolve_device(device)
    use_gpu = dev == "gpu"

    run_glm = method in ("glm", "both")
    run_cs = method in ("cross_split", "both")

    per_rank = {}
    summary_arrays = {}
    params = {
        "method": method,
        "contrast": contrast,
        "use_key": use_key,
        "residual_key": residual_key,
        "seed": int(seed),
        "device": dev,
        "keep_fits": bool(keep_fits),
    }

    glm_plateau_rank = None
    glm_n_plateau = None
    if run_glm:
        counts, fam, lnk, disp, sf, covariates = _resolve_glm_inputs(
            adata,
            residual_key=residual_key,
            layer=layer,
            family=family,
            link=link,
            dispersion=dispersion,
            size_factors_key=size_factors_key,
            covariates_key=covariates_key,
        )
        split_frac = _parse_count_split(count_split, family=fam, counts=counts)

        if split_frac is not None:
            if fam not in ("nb", "poisson"):
                raise ValueError(
                    f"count_split applies only to count families ('nb', 'poisson'), got {fam!r}"
                )
            counts_fit, counts_test = _screen.binomial_count_split(
                counts, fit_fraction=split_frac, seed=seed
            )
            op_fit, _ = _split_nb_operator(
                adata, counts_fit, residual_key=residual_key, device=dev
            )
            pca_params = (
                adata.uns[use_key].get("params", {})
                if use_key in adata.uns and isinstance(adata.uns[use_key], dict)
                else {}
            )
            oversample = int(pca_params.get("oversample", 20))
            n_power = int(pca_params.get("n_power", 7))
            max_r = ranks_list[-1]
            xp, _ = _backend(dev)
            pca_fit = _pca.randomized_pca(
                _pca.CentredOperator(op_fit),
                max_r,
                oversample=oversample,
                n_power=n_power,
                seed=seed,
                xp=xp,
            )
            scores_all = np.asarray(pca_fit["scores"], dtype=np.float64)
            comps_all = np.asarray(pca_fit["components"], dtype=np.float64)

            depth_test = np.maximum(
                np.asarray(counts_test.sum(axis=1)).ravel().astype(np.float64), 1.0
            )
            sf_test = depth_test / depth_test.mean()
            counts = counts_test
            if size_factors_key is None:
                sf = sf_test
            if dispersion == "auto" and fam == "nb":
                # Fixed per-gene MoM dispersion fitted once strictly on X_test
                _, disp = _null_parameters(counts_test.tocsr(), sf)
        else:
            # Validate max rank against the stored PCA once up front.
            scores_all, comps_all = _span(adata, use_key, ranks_list[-1])

        effective_test = glm_test if glm_test is not None else (
            "lrt" if glm_mode == "marginal" else "wald"
        )
        glm_null = None
        fit_disp = disp
        if glm_mode == "marginal" and (
            effective_test == "lrt" or (fam == "nb" and isinstance(disp, str))
        ):
            glm_null = _screen.fit_glm_null(
                counts,
                family=fam,
                link=lnk,
                dispersion=disp,
                size_factors=sf,
                covariates=covariates,
                device=dev,
                batch_size=batch_size,
                tol=glm_tol,
                max_iter=glm_max_iter,
            )
            if fam == "nb" and isinstance(disp, str):
                fit_disp = glm_null[0].dispersion
        else:
            counts = _screen._prepare_glm_counts(counts, fam, device=dev)

        summaries = []
        prev_activities = None
        for r in ranks_list:
            fit = feature_ica(
                scores_all[:, :r],
                comps_all[:r],
                contrast=contrast,
                use_gpu=use_gpu,
                max_sweeps=max_sweeps,
                threshold=threshold,
                schedule_seed=schedule_seed,
                seed=seed,
                max_iter=max_iter,
                tol=tol,
            )
            if keep_fits:
                fit_key = f"{key_added}_r{r}"
                adata.obsm[f"X_{fit_key}"] = fit["activities"].astype(np.float32)
                adata.varm[f"{fit_key}_loadings"] = np.ascontiguousarray(
                    fit["loadings"].T.astype(np.float32)
                )
                adata.uns[fit_key] = {
                    "contrast": contrast,
                    "W": fit["W"],
                    "K": fit["K"],
                    "K_inv": fit["K_inv"],
                    "feature_mean": fit["feature_mean"],
                    "whitening_eigenvalues": fit["whitening_eigenvalues"],
                    "scale": fit["scale"],
                    "sign": fit["sign"],
                    "score_to_activity": fit["score_to_activity"],
                    "feature_to_source": fit["feature_to_source"],
                    "excess_kurtosis": fit["excess_kurtosis"],
                    "reconstruction_relative_error": fit["reconstruction_relative_error"],
                    "diagnostics": fit["diagnostics"],
                    "params": {
                        "n_comps": int(r),
                        "use_key": use_key,
                        "max_sweeps": int(max_sweeps),
                        "threshold": threshold,
                        "schedule_seed": schedule_seed,
                        "seed": int(seed),
                        "max_iter": int(max_iter),
                        "tol": float(tol),
                        "device": "cpu" if contrast == "picard" else dev,
                    },
                }

            glm_res = _screen.glm_hits(
                counts,
                fit["activities"],
                family=fam,
                link=lnk,
                dispersion=fit_disp,
                size_factors=sf,
                covariates=covariates,
                mode=glm_mode,
                test=effective_test,
                alpha=alpha,
                min_abs_coef=min_abs_coef,
                min_hits=min_hits,
                null_fit=glm_null,
                device=dev,
                batch_size=batch_size,
                tol=glm_tol,
                max_iter=glm_max_iter,
            )
            res_r = {
                "glm_n_hits": glm_res["n_hits"],
                "glm_pass": glm_res["pass_mask"],
                "glm_n_tested": glm_res["n_tested"],
            }
            if prev_activities is None:
                res_r["is_new"] = np.ones(r, dtype=bool)
                res_r["prev_match"] = np.full(r, -1, dtype=np.int64)
                res_r["prev_match_r"] = np.full(r, np.nan, dtype=np.float64)
                res_r["prev_max_abs_r"] = np.full(r, np.nan, dtype=np.float64)
            else:
                step = _screen.match_previous_rank(prev_activities, fit["activities"])
                res_r.update(step)
            res_r["summary"] = _screen.summarize_rank_step(res_r)
            per_rank[str(r)] = res_r
            summaries.append(res_r["summary"])
            prev_activities = fit["activities"]

        summary_cols = list(summaries[0].keys())
        summary_arrays.update({
            col: np.asarray([s[col] for s in summaries]) for col in summary_cols
        })
        n_pass_arr = np.asarray(summary_arrays["n_glm_pass"], dtype=np.int64)
        glm_n_plateau = int(n_pass_arr.max()) if n_pass_arr.size else 0
        glm_plateau_rank = int(ranks_list[int(np.argmax(n_pass_arr == glm_n_plateau))])
        params.update({
            "family": fam,
            "link": lnk,
            "glm_mode": glm_mode,
            "glm_test": effective_test,
            "alpha": float(alpha),
            "min_abs_coef": float(min_abs_coef),
            "min_hits": int(min_hits),
            "count_split": split_frac,
        })

    cs_plateau_rank = None
    cs_n_plateau = None
    if run_cs:
        per_rank_cs, summary_cs, cs_plateau_rank, cs_n_plateau = _run_cross_split_screen(
            adata,
            ranks_list,
            residual_key=residual_key,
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
        for col, arr in summary_cs.items():
            if col != "rank" or col not in summary_arrays:
                summary_arrays[col] = arr
        for rkey, cs_r in per_rank_cs.items():
            if rkey in per_rank:
                cs_sum = cs_r["summary"]
                for k, v in cs_r.items():
                    if k != "summary":
                        per_rank[rkey][k] = v
                for k, v in cs_sum.items():
                    if k != "rank":
                        per_rank[rkey]["summary"][k] = v
            else:
                per_rank[rkey] = cs_r
        params.update({
            "n_splits": int(n_splits),
            "min_r": float(min_r),
        })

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


# --------------------------------------------------------------------------
# Feature-split joint GLM screen (unimodal and joint multi-modal)
