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
from scipy.optimize import linear_sum_assignment

from .. import _feature_split, _genome, _joint, _pca, _screen
from .._backend import _backend, resolve_device
from .._basis import CONTRASTS, feature_ica
from .._residual import BernoulliResidualOperator, NBResidualOperator, _null_parameters
from .._stability import alternating_blocks
from ..pp import _counts, residual_operator
from .decomposition import _span

__all__ = ["RANK_SCREEN_METHODS", "feature_split_glm", "rank_screen"]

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
        return mask, "custom"

    if split_mode not in ("auto", "random", "alternating_blocks"):
        raise ValueError(
            f"split_mode must be 'auto', 'random', or 'alternating_blocks', got {split_mode!r}"
        )

    want_geo = split_mode == "alternating_blocks" or (
        split_mode == "auto" and model == "bernoulli"
    )
    if want_geo:
        chrom, pos = None, None
        if chrom_key in target_adata.var and pos_key in target_adata.var:
            chrom = np.asarray(target_adata.var[chrom_key]).astype(str)
            pos = np.asarray(target_adata.var[pos_key], dtype=np.int64)
        elif chrom_key == "pf_chrom" and pos_key == "pf_mid":
            try:
                c, s, e = _genome.parse_feature_names(target_adata.var_names)
                chrom = np.asarray(c).astype(str)
                pos = (np.asarray(s, dtype=np.int64) + np.asarray(e, dtype=np.int64)) // 2
            except ValueError:
                chrom = None
        if chrom is not None and pos is not None:
            mask = alternating_blocks(pos, int(peak_block_bp), group=chrom)
            if mask.any() and (~mask).any():
                return mask, "alternating_blocks"
        if split_mode == "alternating_blocks":
            raise ValueError(
                "split_mode='alternating_blocks' requires genomic coordinates "
                f"({chrom_key!r}/{pos_key!r} or chr:start-end var_names) spanning both halves"
            )

    rng = np.random.default_rng(int(seed))
    mask = rng.permutation(n_feat) < (n_feat // 2)
    return mask, "random"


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
    feat_to_row = {int(f): i for i, f in enumerate(feats)}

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
            rows = [feat_to_row[int(f)] for f in top_f if int(f) in feat_to_row]
            if not rows:
                continue
            rows_arr = np.asarray(rows, dtype=np.int64)
            betas = coef[rows_arr, k]
            qs = qval[rows_arr, k]
            same_sign = (sign * betas) > 0.0
            sig = np.isfinite(qs) & (qs < alpha) & same_sign
            sig_fc = sig & (np.abs(betas) >= min_abs_coef)
            out[f"glm_frac_{suffix}"][k] = float(sig.mean())
            out[f"glm_fc_frac_{suffix}"][k] = float(sig_fc.mean())
            signed = sign * betas
            finite = signed[np.isfinite(signed)]
            out[f"med_beta_{suffix}"][k] = float(np.median(finite)) if finite.size else np.nan

    out["glm_frac"] = np.fmax(out["glm_frac_pos"], out["glm_frac_neg"])
    return out


def _make_cv_folds(n_obs: int, n_folds: int, samples=None, *, seed: int = 0):
    """Build ``n_folds`` disjoint ``(train_idx, test_idx)`` cell partitions."""
    rng = np.random.default_rng(int(seed))
    fold_ids = np.empty(n_obs, dtype=np.int64)
    if samples is not None:
        _, codes = np.unique(np.asarray(samples), return_inverse=True)
        counts = np.bincount(codes)
        if counts.size > 1 and int(counts.min()) >= n_folds:
            for g in range(counts.size):
                rows = rng.permutation(np.flatnonzero(codes == g))
                fold_ids[rows] = np.arange(rows.size) % n_folds
        else:
            perm = rng.permutation(n_obs)
            fold_ids[perm] = np.arange(n_obs) % n_folds
    else:
        perm = rng.permutation(n_obs)
        fold_ids[perm] = np.arange(n_obs) % n_folds

    folds = []
    for f in range(n_folds):
        te = np.flatnonzero(fold_ids == f)
        tr = np.flatnonzero(fold_ids != f)
        folds.append((tr, te))
    return folds


def _zero_dead_columns(counts_csr, dead_mask: np.ndarray):
    """Zero out held-out counts for features that had zero detections in training."""
    if not np.any(dead_mask):
        return counts_csr
    csc = counts_csr.tocsc(copy=True)
    for j in np.flatnonzero(dead_mask):
        csc.data[csc.indptr[j] : csc.indptr[j + 1]] = 0.0
    csc.eliminate_zeros()
    return csc.tocsr()


def _align_fold_ics(ref_act_tr: np.ndarray, fold_act_tr: np.ndarray):
    """Hungarian-align fold training ICs to full-cohort IC slots (training cells only)."""
    A = np.asarray(ref_act_tr, dtype=np.float64)
    B = np.asarray(fold_act_tr, dtype=np.float64)
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)
    An = Ac / np.maximum(np.linalg.norm(Ac, axis=0, keepdims=True), 1e-12)
    Bn = Bc / np.maximum(np.linalg.norm(Bc, axis=0, keepdims=True), 1e-12)
    corr = An.T @ Bn
    ri, cj = linear_sum_assignment(-np.abs(corr))
    matched_corr = corr[ri, cj]
    signs = np.where(matched_corr >= 0.0, 1.0, -1.0)
    return cj, signs, np.abs(matched_corr)


def _meta_combine_fold_glms(fold_glms: list[dict], *, K: int, scope: str, n_genome: int) -> dict:
    """Inverse-variance meta-analysis of per-fold held-out feature GLMs."""
    feat_set: set[int] = set()
    half_map: dict[int, str] = {}
    for fg in fold_glms:
        for f_id, bh in zip(fg["features"], fg["built_half"], strict=True):
            fi = int(f_id)
            feat_set.add(fi)
            half_map[fi] = str(bh)
    if not feat_set:
        empty_f = np.zeros((0, K), dtype=np.float32)
        empty_p = np.zeros((0, K), dtype=np.float64)
        return {
            "features": np.zeros(0, dtype=np.int64),
            "coef": empty_f,
            "se": empty_f,
            "pvalue": empty_p,
            "qvalue": empty_p,
            "status": np.zeros(0, dtype=np.int32),
            "built_half": np.zeros(0, dtype="U1"),
            "n_tested_genome": int(n_genome),
        }

    feats_all = np.array(sorted(feat_set), dtype=np.int64)
    f_to_row = {int(f): i for i, f in enumerate(feats_all)}
    n_f = feats_all.size
    w_sum = np.zeros((n_f, K), dtype=np.float64)
    wb_sum = np.zeros((n_f, K), dtype=np.float64)
    status_all = np.zeros(n_f, dtype=np.int32)

    for fg in fold_glms:
        rows = np.array([f_to_row[int(f)] for f in fg["features"]], dtype=np.int64)
        cf = np.asarray(fg["coef"], dtype=np.float64)
        sf = np.asarray(fg["se"], dtype=np.float64)
        ok = np.isfinite(cf) & np.isfinite(sf) & (sf > 0.0)
        iv = np.where(ok, 1.0 / np.where(ok, sf * sf, 1.0), 0.0)
        w_sum[rows] += iv
        wb_sum[rows] += np.where(ok, iv * cf, 0.0)
        status_all[rows] = np.maximum(status_all[rows], np.asarray(fg["status"], dtype=np.int32))

    has = w_sum > 0.0
    coef_meta = np.where(has, wb_sum / np.where(has, w_sum, 1.0), np.nan)
    se_meta = np.where(has, 1.0 / np.sqrt(np.where(has, w_sum, 1.0)), np.nan)
    p_meta = _feature_split.wald_pvalues(coef_meta, se_meta)
    q_meta = (
        _feature_split.conservative_genome_bh(p_meta, n_genome)
        if scope == "top_union"
        else _feature_split.bh_columns(p_meta)
    )
    built_all = np.array([half_map[int(f)] for f in feats_all], dtype="U1")
    return {
        "features": feats_all,
        "coef": coef_meta.astype(np.float32),
        "se": se_meta.astype(np.float32),
        "pvalue": p_meta,
        "qvalue": q_meta,
        "status": status_all,
        "built_half": built_all,
        "n_tested_genome": int(n_genome),
    }


def _make_heldout_operator(counts_te, depth_te, frozen, *, device):
    """Build a held-out CentredOperator from frozen training null parameters and means."""
    counts_f32 = counts_te if counts_te.dtype == np.float32 else counts_te.astype(np.float32)
    db = None if frozen["depth_bins"] is None else min(int(frozen["depth_bins"]), counts_f32.shape[0])
    if frozen["model"] == "bernoulli":
        op = BernoulliResidualOperator(
            counts_f32,
            depths=np.asarray(depth_te, dtype=np.float64),
            detection_rate=frozen["detection_rate"],
            depth_bins=db,
            block_size=frozen["block_size"],
            device=device,
            clip=frozen["clip"],
            residual=frozen["residual"],
        )
    else:
        sf = np.maximum(np.asarray(depth_te, dtype=np.float64), 1.0) / frozen["mean_depth"]
        op = NBResidualOperator(
            counts_f32,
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
    mask_a,
    Y_csc,
    depth,
    samples,
    fam,
    lnk,
    disp,
    min_nuc,
    scope,
    m_union,
    m_glm,
    alpha,
    min_abs_coef,
    chunk_features,
    max_iter,
    tol,
    cv_folds,
    null,
    null_seed,
    null_max_features,
    seed,
    dev,
):
    """Leak-free K-fold held-out nuclei feature-split GLM evaluation."""
    from . import joint as tl_joint

    n_obs, K = stored_act.shape
    folds = _make_cv_folds(n_obs, cv_folds, samples=samples, seed=seed)
    contrast = str(gica_spec.get("contrast", "jade"))
    obj_weights = gica_spec.get("params", {}).get("modality_weights")

    is_joint = adatas is not None
    if is_joint:
        jp = adata.uns[use_pca_key]
        mod_names = [str(m) for m in jp["modalities"]]
        mod_specs = {}
        for m in mod_names:
            rk_m = residual_key[m] if isinstance(residual_key, dict) else residual_key
            mod_specs[m] = tl_joint._resolve_modality_spec(
                adatas[m],
                residual_key=rk_m or "pf_residual",
            )
    else:
        u_spec = tl_joint._resolve_modality_spec(
            target_adata,
            residual_key=target_rk or "pf_residual",
        )

    fold_glms = []
    fold_null_glms = []
    fold_r_ab = []
    fold_r_ab_mod = []
    fold_train_r = []
    fold_n_sig = []
    fold_n_sig_fc = []
    fold_min_p = []
    fold_tails = []
    fold_null_n_sig = []
    fold_null_n_sig_fc = []
    fold_null_tails = []
    fold_n_genome = []

    for f_idx, (tr_idx, te_idx) in enumerate(folds):
        if is_joint:
            tr_blocks = {}
            frozen_map = {}
            for m in mod_names:
                ms = mod_specs[m]
                op_tr, fr_m = tl_joint._fit_centred_operator(
                    ms["counts"][tr_idx],
                    ms["depth"][tr_idx],
                    model=ms["model"],
                    residual=ms["residual"],
                    clip=ms["clip"],
                    depth_bins=ms["depth_bins"],
                    block_size=ms["block_size"],
                    dispersion=ms["dispersion"],
                    device=dev,
                    return_frozen=True,
                )
                tr_blocks[m] = op_tr
                frozen_map[m] = fr_m

            jp_w = jp.get("w")
            jp_alpha = jp.get("alpha")
            if jp_w is not None and len(mod_names) == 2:
                noise_m, _ = tl_joint._estimate_modality_noise_energies(
                    tr_blocks,
                    noise_n_comps=min(60, max(2, tr_idx.size // 4)),
                    n_noise=48,
                    seed=int(seed) + f_idx,
                )
                w_val = float(jp_w)
                w_list = [
                    float(np.sqrt(1.0 - w_val) / np.sqrt(noise_m[mod_names[0]])),
                    float(np.sqrt(w_val) / np.sqrt(noise_m[mod_names[1]])),
                ]
            elif jp_alpha is not None:
                noise_m, _ = tl_joint._estimate_modality_noise_energies(
                    tr_blocks,
                    noise_n_comps=min(60, max(2, tr_idx.size // 4)),
                    n_noise=48,
                    seed=int(seed) + f_idx,
                )
                a_val = float(jp_alpha)
                w_list = [float(noise_m[m] ** (-0.5 * a_val)) for m in mod_names]
            else:
                w_list = [float(jp["weights"][m]) for m in mod_names]

            op_tr_full = _joint.StackedOperator(
                [tr_blocks[m] for m in mod_names], w_list, names=mod_names
            )
            te_blocks = []
            for m in mod_names:
                ms = mod_specs[m]
                fr_m = frozen_map[m]
                c_te = ms["counts"][te_idx]
                if fr_m["model"] == "bernoulli":
                    c_te = _zero_dead_columns(c_te, np.asarray(fr_m["detection_rate"]) <= 0.0)
                te_blocks.append(
                    _make_heldout_operator(c_te, ms["depth"][te_idx], fr_m, device=dev)
                )
            op_te_full = _joint.StackedOperator(te_blocks, w_list, names=mod_names)
            feat_slice = op_tr_full.slices[modality]
            mod_slices = op_tr_full.slices if obj_weights is not None else None
        else:
            op_tr_full, fr_u = tl_joint._fit_centred_operator(
                u_spec["counts"][tr_idx],
                u_spec["depth"][tr_idx],
                model=u_spec["model"],
                residual=u_spec["residual"],
                clip=u_spec["clip"],
                depth_bins=u_spec["depth_bins"],
                block_size=u_spec["block_size"],
                dispersion=u_spec["dispersion"],
                device=dev,
                return_frozen=True,
            )
            c_te = u_spec["counts"][te_idx]
            if fr_u["model"] == "bernoulli":
                c_te = _zero_dead_columns(c_te, np.asarray(fr_u["detection_rate"]) <= 0.0)
            op_te_full = _make_heldout_operator(
                c_te, u_spec["depth"][te_idx], fr_u, device=dev
            )
            feat_slice = slice(0, int(target_adata.n_vars))
            mod_slices = None

        xp = op_tr_full._xp
        pca_tr = _pca.randomized_pca(
            op_tr_full, K, oversample=20, n_power=8, seed=int(seed) + f_idx, xp=xp
        )
        P_tr = np.asarray(pca_tr["components"], dtype=np.float64)
        Z_tr = np.asarray(pca_tr["scores"], dtype=np.float64)
        ica_tr = feature_ica(
            Z_tr,
            P_tr,
            contrast=contrast,
            modality_slices=mod_slices,
            objective_weights=obj_weights if mod_slices is not None else None,
            use_gpu=(dev == "gpu"),
        )
        W_tr = P_tr.T @ np.asarray(ica_tr["score_to_activity"], dtype=np.float64)
        L_tr = np.asarray(ica_tr["loadings"], dtype=np.float64).T
        act_tr = np.asarray(ica_tr["activities"], dtype=np.float64)

        cj, signs, tr_r = _align_fold_ics(stored_act[tr_idx], act_tr)
        W_al = W_tr[:, cj] * signs[None, :]
        L_al = L_tr[:, cj] * signs[None, :]
        L_al_mod = L_al[feat_slice]

        split_te = _feature_split.feature_split_activities(
            op_te_full, W_al, mask_a, feature_slice=feat_slice
        )
        del op_tr_full, op_te_full
        if dev == "gpu":
            xp_g, _ = _backend("gpu")
            xp_g.get_default_memory_pool().free_all_blocks()

        Y_te = Y_csc[te_idx].tocsc()
        Y_te.eliminate_zeros()
        det_te = np.diff(Y_te.indptr)
        min_nuc_f = (
            0 if min_nuc == 0 else max(1, int(round(min_nuc * (te_idx.size / float(n_obs)))))
        )
        tested_f = det_te >= min_nuc_f
        tested_idx_f = np.flatnonzero(tested_f)
        if tested_idx_f.size == 0:
            raise ValueError(
                f"CV fold {f_idx}: no features pass scaled min_feature_nuclei={min_nuc_f}"
            )
        fold_n_genome.append(int(tested_f.sum()))

        if scope == "top_union":
            m_u = min(int(m_union), tested_idx_f.size)
            L_t = L_al_mod[tested_idx_f]
            uset: set[int] = set()
            for k in range(K):
                lk = L_t[:, k]
                uset.update(tested_idx_f[np.argsort(-lk)[:m_u]].tolist())
                uset.update(tested_idx_f[np.argsort(lk)[:m_u]].tolist())
            f_idx_arr = np.array(sorted(uset), dtype=np.int64)
        else:
            f_idx_arr = None

        samp_te = samples[te_idx] if samples is not None else None
        fg = _feature_split.fit_feature_split_glm(
            Y_te,
            mask_a,
            split_te["A"],
            split_te["B"],
            depth=depth[te_idx],
            tested_mask=tested_f,
            samples=samp_te,
            family=fam,
            link=lnk,
            dispersion=disp,
            chunk_features=chunk_features,
            max_iter=max_iter,
            tol=tol,
            device=dev,
            feature_indices=f_idx_arr,
            n_tested_genome=int(tested_f.sum()),
            null=False,
        )
        fold_glms.append(fg)
        fold_r_ab.append(np.asarray(split_te["r_ab"], dtype=np.float64))
        fold_r_ab_mod.append(np.asarray(split_te["r_ab_modality"], dtype=np.float64))
        fold_train_r.append(tr_r)

        qf, pf_arr, cf = fg["qvalue"], fg["pvalue"], fg["coef"]
        sm = np.isfinite(qf) & (qf < float(alpha))
        fold_n_sig.append(sm.sum(axis=0).astype(np.float64))
        fold_n_sig_fc.append((sm & (np.abs(cf) >= float(min_abs_coef))).sum(axis=0).astype(float))
        fold_min_p.append(
            np.array(
                [
                    float(np.nanmin(pf_arr[:, k])) if np.isfinite(pf_arr[:, k]).any() else np.nan
                    for k in range(K)
                ],
                dtype=np.float64,
            )
        )
        fold_tails.append(
            _tail_glm_metrics(
                L_al_mod, tested_f, fg, m_glm=m_glm, alpha=float(alpha), min_abs_coef=min_abs_coef
            )
        )

        if null:
            ng = _feature_split.fit_feature_split_glm(
                Y_te,
                mask_a,
                split_te["A"],
                split_te["B"],
                depth=depth[te_idx],
                tested_mask=tested_f,
                samples=samp_te,
                family=fam,
                link=lnk,
                dispersion=disp,
                chunk_features=chunk_features,
                max_iter=max_iter,
                tol=tol,
                device=dev,
                feature_indices=f_idx_arr,
                n_tested_genome=int(tested_f.sum()),
                null=True,
                null_seed=int(null_seed) + f_idx,
                null_max_features=null_max_features,
            )
            fold_null_glms.append(ng)
            qn, cn = ng["qvalue"], ng["coef"]
            sn = np.isfinite(qn) & (qn < float(alpha))
            fold_null_n_sig.append(sn.sum(axis=0).astype(np.float64))
            fold_null_n_sig_fc.append(
                (sn & (np.abs(cn) >= float(min_abs_coef))).sum(axis=0).astype(np.float64)
            )
            fold_null_tails.append(
                _tail_glm_metrics(
                    L_al_mod,
                    tested_f,
                    ng,
                    m_glm=m_glm,
                    alpha=float(alpha),
                    min_abs_coef=min_abs_coef,
                )
            )

    n_genome_mean = int(round(float(np.mean(fold_n_genome))))
    meta_glm = _meta_combine_fold_glms(fold_glms, K=K, scope=scope, n_genome=n_genome_mean)
    tail_keys = (
        "glm_frac_pos",
        "glm_frac_neg",
        "glm_frac",
        "glm_fc_frac_pos",
        "glm_fc_frac_neg",
        "med_beta_pos",
        "med_beta_neg",
    )
    tail_avg = {
        tk: np.nanmean(np.vstack([ft[tk] for ft in fold_tails]), axis=0) for tk in tail_keys
    }
    n_sig_mean = np.mean(np.vstack(fold_n_sig), axis=0)
    n_sig_fc_mean = np.mean(np.vstack(fold_n_sig_fc), axis=0)

    out = {
        "glm": meta_glm,
        "r_ab": np.nanmean(np.vstack(fold_r_ab), axis=0),
        "r_ab_modality": np.nanmean(np.vstack(fold_r_ab_mod), axis=0),
        "cv_train_r": np.mean(np.vstack(fold_train_r), axis=0),
        "n_sig": np.rint(n_sig_mean).astype(np.int64),
        "n_sig_fc": np.rint(n_sig_fc_mean).astype(np.int64),
        "min_p": np.nanmin(np.vstack(fold_min_p), axis=0),
        "tail_stats": tail_avg,
        "cv_folds_summary": {
            "n_sig": np.vstack(fold_n_sig),
            "glm_frac": np.vstack([ft["glm_frac"] for ft in fold_tails]),
            "r_ab": np.vstack(fold_r_ab),
            "r_ab_modality": np.vstack(fold_r_ab_mod),
            "train_r": np.vstack(fold_train_r),
        },
    }
    if null:
        meta_null = _meta_combine_fold_glms(
            fold_null_glms, K=K, scope=scope, n_genome=n_genome_mean
        )
        out["null"] = {
            "features": meta_null["features"],
            "n_features_fitted": int(meta_null["features"].size),
            "n_sig": np.rint(np.mean(np.vstack(fold_null_n_sig), axis=0)).astype(np.int64),
            "n_sig_fc": np.rint(np.mean(np.vstack(fold_null_n_sig_fc), axis=0)).astype(np.int64),
            "glm_frac_pos": np.nanmean(
                np.vstack([ft["glm_frac_pos"] for ft in fold_null_tails]), axis=0
            ),
            "glm_frac_neg": np.nanmean(
                np.vstack([ft["glm_frac_neg"] for ft in fold_null_tails]), axis=0
            ),
            "glm_frac": np.nanmean(np.vstack([ft["glm_frac"] for ft in fold_null_tails]), axis=0),
        }
    return out


def feature_split_glm(
    adata,
    *,
    adatas: dict | None = None,
    modality: str | None = None,
    gica_key: str = "pf_gica",
    pca_key: str | None = None,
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
    spike_support: float = 100.0,
    sample_level_share: float = 0.8,
    cv_folds: int = 0,
    null: bool = False,
    null_seed: int = 0,
    null_max_features: int | None = None,
    seed: int = 0,
    device: str = "auto",
    key_added: str | None = None,
    copy: bool = False,
):
    """Feature-Split Joint GLM screen via ``cuglm`` (unimodal or joint).

    Reconstructs each IC's exact linear feature weights ``W`` over the residual
    operator, partitions the tested modality's features into disjoint 50/50
    halves ``A`` and ``B`` (leaving the partner modality's weights intact in
    joint multi-modal fits), and fits a chunked joint within-sample GLM of each
    half's features against the activities built strictly from the opposite half:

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
          ``n_detected >= min_feature_nuclei`` (per-half BH adjustment).
    split_mode : ``"auto"``, ``"random"``, or ``"alternating_blocks"``
        ``"auto"`` uses random 50/50 features for NB/RNA and alternating genomic
        blocks (``peak_block_bp``) for Bernoulli/ATAC when coordinates exist.
    family : ``"auto"``, ``"nb"``, or ``"binomial"``
        ``"auto"`` selects NB (``dispersion="glmgampoi"``) for NB nulls and
        ``binomial`` (``link="cloglog"``) for Bernoulli nulls.
    cv_folds : int, default ``0``
        - ``0`` (same-cell locked-IC mode): projects the full-cohort ``W`` on
          the same cells used for PCA/gICA. Suitable for post-selection feature
          membership on already rank-selected components, but **not** leak-free
          for rank selection or screening weak noise ICs (in-sample SVD aligns
          both halves with the same noise cell vector).
        - ``>= 2`` (leak-free held-out nuclei CV, e.g. ``cv_folds=2``): refits
          nulls, PCA, and gICA strictly on each training fold, aligns fold ICs
          to the full-cohort slots on training cells only, projects held-out
          nuclei through the frozen training ``W``, and fits ``cuglm`` strictly
          on held-out nuclei. Eliminates SVD post-selection leakage completely
          while preserving 100% UMI depth and native binarized ATAC support.
    null : bool
        If True, also runs a within-sample shuffled-IC null fit (optionally
        capped at ``null_max_features`` split evenly across halves).

    Notes
    -----
    Stores results in ``adata.uns[gica_key][subkey]`` (where ``subkey`` defaults
    to ``"feature_split_glm"`` for unimodal fits or
    ``f"feature_split_glm_{modality}"`` for joint fits). Tabulate with
    :func:`programfinder.get.feature_split_glm_table` and
    :func:`programfinder.get.feature_split_glm_features`.
    """
    if scope not in ("top_union", "all"):
        raise ValueError(f"scope must be 'top_union' or 'all', got {scope!r}")
    if int(cv_folds) not in (0,) and int(cv_folds) < 2:
        raise ValueError(f"cv_folds must be 0 (same-cell) or >= 2 (held-out CV), got {cv_folds!r}")
    cv_folds = int(cv_folds)
    adata = adata.copy() if copy else adata
    if gica_key not in adata.uns:
        raise KeyError(f"adata.uns[{gica_key!r}] not found; run tl.gica first")

    started = time.time()
    dev = resolve_device(device)
    gica_spec = adata.uns[gica_key]
    use_pca_key = pca_key if pca_key is not None else gica_spec["params"]["use_key"]
    comp_key = f"{use_pca_key}_components"
    if comp_key not in adata.varm:
        raise KeyError(f"PCA components {comp_key!r} not found in adata.varm")

    stored_act = np.asarray(adata.obsm[f"X_{gica_key}"], dtype=np.float64)
    loadings_all = np.asarray(adata.varm[f"{gica_key}_loadings"], dtype=np.float64)
    K = stored_act.shape[1]
    V_r = np.asarray(adata.varm[comp_key][:, :K], dtype=np.float64)
    s2a = np.asarray(gica_spec["score_to_activity"], dtype=np.float64)
    W = V_r @ s2a

    # Build centred operator (unimodal or stacked joint multi-modal)
    if adatas is None:
        if modality is not None:
            raise ValueError("pass adatas={...} when specifying modality")
        rk = residual_key if isinstance(residual_key, str) else next(iter(residual_key.values()))
        raw_op = residual_operator(adata, key=rk, device=dev)
        mean_col = f"{use_pca_key}_mean"
        mean_vec = (
            np.asarray(adata.var[mean_col], dtype=np.float32) if mean_col in adata.var else None
        )
        op = _pca.CentredOperator(raw_op, mean=mean_vec)
        target_adata = adata
        target_rk = rk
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
        blocks = []
        block_weights = []
        for m in mod_names:
            if m not in adatas:
                raise KeyError(f"modality {m!r} missing from adatas")
            ad_m = adatas[m]
            if not np.array_equal(np.asarray(ad_m.obs_names, dtype=str), ref_obs):
                raise ValueError(f"modality {m!r} obs_names do not match joint adata")
            rk_m = residual_key[m] if isinstance(residual_key, dict) else residual_key
            blocks.append(_pca.CentredOperator(residual_operator(ad_m, key=rk_m, device=dev)))
            block_weights.append(float(jp["weights"][m]))
        op = _joint.StackedOperator(blocks, block_weights, names=mod_names)
        target_adata = adatas[modality]
        target_rk = residual_key[modality] if isinstance(residual_key, dict) else residual_key
        lo, hi = jp["feature_offsets"][modality]
        feature_slice = slice(int(lo), int(hi))
        mod_loadings = loadings_all[feature_slice]

    res_spec = target_adata.uns.get(target_rk) if target_rk is not None else None
    model = res_spec.get("model", "nb") if res_spec is not None else "nb"

    mask_a, used_split_mode = _resolve_split_mask(
        target_adata,
        model=model,
        split_mode=split_mode,
        half_a=half_a,
        peak_block_bp=peak_block_bp,
        chrom_key=chrom_key,
        pos_key=pos_key,
        seed=seed,
    )

    split_act = _feature_split.feature_split_activities(
        op,
        W,
        mask_a,
        feature_slice=feature_slice,
        stored_activities=stored_act,
    )
    del op
    if dev == "gpu":
        xp, _ = _backend("gpu")
        xp.get_default_memory_pool().free_all_blocks()

    # Resolve GLM inputs (counts, detection filter, depth, samples, family)
    use_layer = (
        layer if layer is not None else (res_spec.get("layer") if res_spec is not None else None)
    )
    Y = _counts(target_adata, use_layer)
    Y_csc = sparse.csc_matrix(Y, dtype=np.float32)
    Y_csc.eliminate_zeros()
    detected = np.diff(Y_csc.indptr)

    fam = ("binomial" if model == "bernoulli" else "nb") if family == "auto" else family
    lnk = ("cloglog" if fam == "binomial" else None) if link is None else link
    if dispersion == "auto":
        disp = "glmgampoi" if fam == "nb" else None
    else:
        disp = dispersion if fam == "nb" else None

    min_nuc = (100 if fam == "nb" else 0) if min_feature_nuclei is None else int(min_feature_nuclei)
    tested_mask = detected >= min_nuc
    tested_idx = np.flatnonzero(tested_mask)
    if tested_idx.size == 0:
        max_det = int(detected.max()) if detected.size else 0
        raise ValueError(
            f"no features pass min_feature_nuclei={min_nuc} (max detected={max_det})"
        )

    spec_depth_key = res_spec.get("depth_key") if res_spec is not None else None
    if depth_key is not None:
        depth_src = target_adata.obs if depth_key in target_adata.obs else adata.obs
        depth = np.asarray(depth_src[depth_key], dtype=np.float64)
    elif spec_depth_key is not None and spec_depth_key in target_adata.obs:
        depth = np.asarray(target_adata.obs[spec_depth_key], dtype=np.float64)
    elif target_rk is not None and f"{target_rk}_depth" in target_adata.obs:
        depth = np.asarray(target_adata.obs[f"{target_rk}_depth"], dtype=np.float64)
    else:
        depth = np.maximum(np.asarray(Y_csc.sum(axis=1)).ravel().astype(np.float64), 1.0)

    samples = None
    if sample_key is not None:
        if sample_key in adata.obs:
            samples = adata.obs[sample_key].astype(str).to_numpy()
        elif sample_key in target_adata.obs:
            samples = target_adata.obs[sample_key].astype(str).to_numpy()
        else:
            raise KeyError(f"sample_key {sample_key!r} not found in adata.obs")

    # Per-IC cohort-level descriptors (effective support, spike, sample share)
    Af = split_act["full"]
    Ac = Af - Af.mean(axis=0, keepdims=True)
    m2 = np.maximum((Ac ** 2).mean(axis=0), 1e-24)
    m4 = np.maximum((Ac ** 4).mean(axis=0), 1e-24)
    eff_support = Af.shape[0] / (m4 / (m2 ** 2))
    spike = eff_support < float(spike_support)

    bshare = (
        _feature_split.between_sample_share(Af, samples)
        if samples is not None
        else np.full(K, np.nan, dtype=np.float64)
    )
    is_sample_level = (
        (bshare >= float(sample_level_share))
        if samples is not None
        else np.zeros(K, dtype=bool)
    )

    if cv_folds >= 2:
        cv_out = _run_feature_split_glm_cv(
            adata=adata,
            adatas=adatas,
            modality=modality,
            gica_spec=gica_spec,
            use_pca_key=use_pca_key,
            residual_key=residual_key,
            target_adata=target_adata,
            target_rk=target_rk,
            stored_act=stored_act,
            mask_a=mask_a,
            Y_csc=Y_csc,
            depth=depth,
            samples=samples,
            fam=fam,
            lnk=lnk,
            disp=disp,
            min_nuc=min_nuc,
            scope=scope,
            m_union=m_union,
            m_glm=m_glm,
            alpha=float(alpha),
            min_abs_coef=float(min_abs_coef),
            chunk_features=chunk_features,
            max_iter=max_iter,
            tol=tol,
            cv_folds=cv_folds,
            null=null,
            null_seed=null_seed,
            null_max_features=null_max_features,
            seed=seed,
            dev=dev,
        )
        real_glm = cv_out["glm"]
        r_ab_out = cv_out["r_ab"]
        r_ab_mod_out = cv_out["r_ab_modality"]
        n_sig = cv_out["n_sig"]
        n_sig_fc = cv_out["n_sig_fc"]
        min_p = cv_out["min_p"]
        tail_stats = cv_out["tail_stats"]
    else:
        # Feature subset for scope="top_union" vs full genome for scope="all"
        if scope == "top_union":
            m_u = min(int(m_union), tested_idx.size)
            L_t = mod_loadings[tested_idx]
            union_set: set[int] = set()
            for k in range(K):
                lk = L_t[:, k]
                union_set.update(tested_idx[np.argsort(-lk)[:m_u]].tolist())
                union_set.update(tested_idx[np.argsort(lk)[:m_u]].tolist())
            feat_indices = np.array(sorted(union_set), dtype=np.int64)
        else:
            feat_indices = None

        real_glm = _feature_split.fit_feature_split_glm(
            Y_csc,
            mask_a,
            split_act["A"],
            split_act["B"],
            depth=depth,
            tested_mask=tested_mask,
            samples=samples,
            family=fam,
            link=lnk,
            dispersion=disp,
            chunk_features=chunk_features,
            max_iter=max_iter,
            tol=tol,
            device=dev,
            feature_indices=feat_indices,
            n_tested_genome=int(tested_mask.sum()),
            null=False,
        )
        r_ab_out = split_act["r_ab"]
        r_ab_mod_out = split_act["r_ab_modality"]

        q_real = real_glm["qvalue"]
        p_real = real_glm["pvalue"]
        c_real = real_glm["coef"]
        sig_mask = np.isfinite(q_real) & (q_real < float(alpha))
        sig_fc_mask = sig_mask & (np.abs(c_real) >= float(min_abs_coef))
        n_sig = sig_mask.sum(axis=0).astype(np.int64)
        n_sig_fc = sig_fc_mask.sum(axis=0).astype(np.int64)
        min_p = np.array(
            [
                float(np.nanmin(p_real[:, k])) if np.isfinite(p_real[:, k]).any() else np.nan
                for k in range(K)
            ],
            dtype=np.float64,
        )
        tail_stats = _tail_glm_metrics(
            mod_loadings,
            tested_mask,
            real_glm,
            m_glm=m_glm,
            alpha=float(alpha),
            min_abs_coef=float(min_abs_coef),
        )

    result = {
        "scope": scope,
        "modality": modality,
        "feature_names": np.asarray(target_adata.var_names[real_glm["features"]], dtype=str),
        "features": real_glm["features"],
        "coef": real_glm["coef"],
        "se": real_glm["se"],
        "pvalue": real_glm["pvalue"],
        "qvalue": real_glm["qvalue"],
        "status": real_glm["status"],
        "built_half": real_glm["built_half"],
        "half_a": mask_a,
        "tested_mask": tested_mask,
        "n_tested_genome": int(real_glm["n_tested_genome"]),
        "n_features_fitted": int(real_glm["features"].size),
        "effective_support": eff_support,
        "spike": spike,
        "rebuilt_r": split_act["rebuilt_r"],
        "r_ab": r_ab_out,
        "r_ab_modality": r_ab_mod_out,
        "between_sample_share": bshare,
        "sample_level": is_sample_level,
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
            "dispersion": disp if isinstance(disp, str) or disp is None else "array",
            "min_feature_nuclei": int(min_nuc),
            "chunk_features": int(chunk_features),
            "max_iter": int(max_iter),
            "m_union": int(m_union),
            "m_glm": int(m_glm),
            "alpha": float(alpha),
            "min_abs_coef": float(min_abs_coef),
            "spike_support": float(spike_support),
            "sample_level_share": float(sample_level_share),
            "sample_key": sample_key,
            "cv_folds": int(cv_folds),
            "null": bool(null),
            "seed": int(seed),
            "device": dev,
        },
        "runtime_s": round(time.time() - started, 2),
    }
    if cv_folds >= 2:
        result["cv_train_r"] = cv_out["cv_train_r"]
        result["cv_folds_summary"] = cv_out["cv_folds_summary"]
        if "null" in cv_out:
            result["null"] = cv_out["null"]

    if null and cv_folds == 0:
        null_glm = _feature_split.fit_feature_split_glm(
            Y_csc,
            mask_a,
            split_act["A"],
            split_act["B"],
            depth=depth,
            tested_mask=tested_mask,
            samples=samples,
            family=fam,
            link=lnk,
            dispersion=disp,
            chunk_features=chunk_features,
            max_iter=max_iter,
            tol=tol,
            device=dev,
            feature_indices=feat_indices,
            n_tested_genome=int(tested_mask.sum()),
            null=True,
            null_seed=null_seed,
            null_max_features=null_max_features,
        )
        qn = null_glm["qvalue"]
        cn = null_glm["coef"]
        sig_n = np.isfinite(qn) & (qn < float(alpha))
        sig_n_fc = sig_n & (np.abs(cn) >= float(min_abs_coef))
        null_tail = _tail_glm_metrics(
            mod_loadings,
            tested_mask,
            null_glm,
            m_glm=m_glm,
            alpha=float(alpha),
            min_abs_coef=float(min_abs_coef),
        )
        result["null"] = {
            "features": null_glm["features"],
            "n_features_fitted": int(null_glm["features"].size),
            "n_sig": sig_n.sum(axis=0).astype(np.int64),
            "n_sig_fc": sig_n_fc.sum(axis=0).astype(np.int64),
            "glm_frac_pos": null_tail["glm_frac_pos"],
            "glm_frac_neg": null_tail["glm_frac_neg"],
            "glm_frac": null_tail["glm_frac"],
        }

    subkey = (
        key_added
        if key_added is not None
        else (f"feature_split_glm_{modality}" if modality is not None else "feature_split_glm")
    )
    adata.uns[gica_key][subkey] = result
    return adata if copy else None
