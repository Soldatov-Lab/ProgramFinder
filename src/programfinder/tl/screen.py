"""Rank screening for feature-space ICA on AnnData.

    pf.pp.residual_null(adata, model="nb", clip="auto")
    pf.tl.rank_screen(adata, ranks=[10, 20, 30, 50, 75])
    pf.get.rank_screen_table(adata)                             # one row per rank
    pf.get.screen_table(adata, rank=50)                         # one row per IC
    pf.pl.rank_screen(adata)
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy import sparse

from .. import _pca, _screen
from .._backend import _backend, resolve_device
from .._basis import CONTRASTS, feature_ica
from .._residual import BernoulliResidualOperator, NBResidualOperator, _null_parameters
from ..pp import _counts
from .decomposition import _span

__all__ = ["RANK_SCREEN_METHODS", "rank_screen"]

RANK_SCREEN_METHODS = ("glm", "cross_split", "both")


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _encode_covariates(adata, covariates_key):
    """Build a numeric ``(n_obs, p_cov)`` covariate matrix from ``adata.obs``."""
    if covariates_key is None:
        return None
    import pandas as pd

    keys = [covariates_key] if isinstance(covariates_key, str) else list(covariates_key)
    blocks = []
    for col in keys:
        if col not in adata.obs:
            raise KeyError(f"covariate {col!r} not found in adata.obs")
        series = adata.obs[col]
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


def _pca_sketch_params(adata, use_key):
    pca_params = (
        adata.uns[use_key].get("params", {})
        if use_key in adata.uns and isinstance(adata.uns[use_key], dict)
        else {}
    )
    return int(pca_params.get("oversample", 20)), int(pca_params.get("n_power", 7))


def _resolve_glm_inputs(
    adata,
    *,
    residual_key,
    res_spec,
    layer,
    family,
    link,
    dispersion,
    size_factors_key,
    covariates_key,
):
    """Resolve response matrix, GLM family/link, dispersion, size factors, covariates."""
    use_layer = res_spec["layer"] if layer is None else layer
    counts = _counts(adata, use_layer)

    if family == "auto":
        if res_spec["model"] == "bernoulli":
            fam, lnk = "binomial", ("cloglog" if link is None else link)
        else:
            fam, lnk = "nb", link
    else:
        fam, lnk = family, link

    is_auto_disp = isinstance(dispersion, str) and dispersion == "auto"
    if fam != "nb":
        disp = None
    elif is_auto_disp:
        disp_col = f"{residual_key}_dispersion"
        if res_spec["model"] == "nb" and disp_col in adata.var:
            disp = np.asarray(adata.var[disp_col], dtype=np.float64)
        else:
            disp = "glmgampoi"
    else:
        disp = dispersion

    needs_sf = fam in ("nb", "poisson") or (fam == "binomial" and lnk == "cloglog")
    if size_factors_key is not None:
        sf = np.asarray(adata.obs[size_factors_key], dtype=np.float64)
    elif needs_sf:
        depth_col = f"{residual_key}_depth"
        depth = np.asarray(adata.obs[depth_col], dtype=np.float64)
        sf = depth / depth.mean() if res_spec["model"] == "bernoulli" else depth
    else:
        sf = None

    covariates = _encode_covariates(adata, covariates_key)
    return counts, use_layer, fam, lnk, disp, is_auto_disp, sf, covariates


def _parse_count_split(count_split, *, family, counts):
    if count_split is None or count_split is False:
        return None
    if isinstance(count_split, str) and count_split == "auto":
        if family not in ("nb", "poisson"):
            warnings.warn(
                f"count_split='auto' does not apply to family={family!r}; running in-sample "
                "GLM without count-splitting (consider method='cross_split' for Bernoulli/ATAC).",
                UserWarning,
                stacklevel=3,
            )
            return None
        data = counts.data if sparse.issparse(counts) else counts
        if _screen._is_nonneg_integer(data):
            return 0.5
        warnings.warn(
            "count_split='auto' detected non-integer counts; falling back to in-sample GLM "
            "without count-splitting (pass count_split=False to silence).",
            UserWarning,
            stacklevel=3,
        )
        return None
    if count_split is True:
        return 0.5
    if isinstance(count_split, (int, float, np.integer, np.floating)):
        p = float(count_split)
        if np.isfinite(p) and 0.0 < p < 1.0:
            return p
    raise ValueError(
        f"count_split must be 'auto', None, bool, or a float in (0, 1), got {count_split!r}"
    )


def _build_part_residual_operator(adata, counts_part, *, residual_key, res_spec, device, rows=None):
    """Build an independent residual operator on a count-split or cell-split partition.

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

    if rows is not None and model == "bernoulli":
        depths = np.asarray(adata.obs[depth_col], dtype=np.float64)[rows]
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
    oversample, n_power = _pca_sketch_params(adata, use_key)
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
            op, max_r, oversample=oversample, n_power=n_power, seed=half_seed, xp=xp
        )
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


def rank_screen(
    adata,
    ranks,
    *,
    method="glm",
    contrast="jade",
    use_key="pf_pca",
    residual_key="pf_residual",
    key_added="pf_rank_screen",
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

    - ``"glm"`` (default): **count-split GLM-hit plateau**. For integer count
      families (``nb`` / ``poisson``), ``count_split="auto"`` splits counts
      50/50 via Binomial thinning ``X_fit ~ Binomial(X, p)``,
      ``X_test = X - X_fit``. PCA and feature-space gICA are fitted on
      ``X_fit`` at every rank ``r`` in ``ranks``, and :mod:`cuglm` tests each
      IC's cell activity against ``X_test``. Under a Poisson null the folds are
      strictly independent (Neufeld et al. 2024); for NB counts with modest
      overdispersion this acts as a fast thinning heuristic (residual covariance
      ``p(1-p)*phi*mu^2`` grows with overdispersion). Pass ``count_split=False``
      for in-sample screening using the stored ``use_key`` PCA; for Bernoulli /
      ATAC data ``method="cross_split"`` is recommended instead of in-sample
      GLM.
    - ``"cross_split"``: **cell-split cross-projection ICA**. Works on both NB
      and Bernoulli single-modality AnnData matrices without requiring
      :mod:`cuglm`. Repeats ``n_splits`` disjoint 50/50 cell partitions; fits
      independent residual nulls, PCA, and feature-space gICA on halves A and B;
      cross-projects each half onto the opposite PCA basis once per split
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
        _screen._validate_glm_mode_test(glm_mode, glm_test)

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
    use_gpu = dev == "gpu"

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
        counts, use_layer, fam, lnk, disp, is_auto_disp, sf, covariates = _resolve_glm_inputs(
            adata,
            residual_key=residual_key,
            res_spec=res_spec,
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
            max_split_rank = min(int(adata.n_obs) - 1, int(adata.n_vars) - 1)
            if max_r > max_split_rank:
                raise ValueError(
                    f"max(ranks)={max_r} exceeds centered rank bound "
                    f"min(n_obs - 1, n_vars - 1)={max_split_rank}"
                )
            counts_fit, counts_test = _screen.binomial_count_split(
                counts, fit_fraction=split_frac, seed=seed
            )
            op_fit = _build_part_residual_operator(
                adata,
                counts_fit,
                residual_key=residual_key,
                res_spec=res_spec,
                device=dev,
            )
            oversample, n_power = _pca_sketch_params(adata, use_key)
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
            del op_fit, pca_fit, counts_fit

            counts = counts_test
            del counts_test
            if size_factors_key is None:
                depth_test = np.maximum(
                    np.asarray(counts.sum(axis=1)).ravel().astype(np.float64), 1.0
                )
                sf = depth_test / depth_test.mean()
            if is_auto_disp and fam == "nb":
                _, disp = _null_parameters(counts.astype(np.float64), sf)
        else:
            if max_r > int(adata.n_vars) - 1:
                raise ValueError(
                    f"max(ranks)={max_r} exceeds n_vars - 1 ({adata.n_vars - 1})"
                )
            scores_all, comps_all = _span(adata, use_key, max_r)

        glm_ctx = _screen.prepare_glm_context(
            counts,
            family=fam,
            link=lnk,
            dispersion=disp,
            size_factors=sf,
            covariates=covariates,
            mode=glm_mode,
            test=glm_test,
            device=dev,
            batch_size=batch_size,
            tol=glm_tol,
            max_iter=glm_max_iter,
        )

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
            glm_res = _screen.glm_hits(
                counts,
                fit["activities"],
                alpha=alpha,
                min_abs_coef=min_abs_coef,
                min_hits=min_hits,
                context=glm_ctx,
            )
            res_r = {
                "glm_n_hits": glm_res["n_hits"],
                "glm_pass": glm_res["pass_mask"],
                "glm_n_tested": glm_res["n_tested"],
            }
            if prev_activities is None:
                res_r.update({
                    "is_new": np.ones(r, dtype=bool),
                    "prev_match": np.full(r, -1, dtype=np.int64),
                    "prev_match_r": np.full(r, np.nan, dtype=np.float64),
                    "prev_max_abs_r": np.full(r, np.nan, dtype=np.float64),
                })
            else:
                res_r.update(_screen.match_previous_rank(prev_activities, fit["activities"]))
            res_r["summary"] = _screen.summarize_rank_step(res_r)
            per_rank[str(r)] = res_r
            summaries.append(res_r["summary"])
            prev_activities = fit["activities"]

        summary_arrays.update({
            col: np.asarray([s[col] for s in summaries]) for col in summaries[0]
        })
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
        params.update({
            "layer": use_layer,
            "family": fam,
            "link": lnk,
            "dispersion": disp_record,
            "size_factors_key": size_factors_key,
            "covariates_key": covariates_key,
            "glm_mode": glm_mode,
            "glm_test": glm_ctx["test"],
            "alpha": float(alpha),
            "min_abs_coef": float(min_abs_coef),
            "min_hits": int(min_hits),
            "count_split": split_frac,
        })
        del glm_ctx, counts, scores_all, comps_all, prev_activities, fit
        if use_gpu:
            xp, _ = _backend(dev)
            xp.get_default_memory_pool().free_all_blocks()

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
