"""Numeric core for ICA rank screening: four per-IC diagnostics.

A feature-space ICA basis at rank ``r`` can fail in four distinct ways:

1. **No feature-level signal (GLM hits)** — an IC has too few statistically
   significant target features (genes / peaks) when raw counts are regressed on
   cell activities with :mod:`cuglm` (default gate: at least 5 hits at BH FDR
   <= 0.05).
2. **Under-factorisation / merging** — at too low a rank, two or more programs
   collapse into one IC. Measured in two complementary ways on the IC's top
   loading features:

   - ``merge_effective_rank``: spectral-entropy effective rank of the top-gene
     empirical correlation matrix above the Marchenko-Pastur noise edge
     (``~1`` for a pure program, ``>= 2`` when multiple uncorrelated modules are
     merged, ``NaN`` when top genes show no above-noise correlation);
   - ``loading_coherence``: mean pairwise ``|cos|`` of the top genes' loading
     vectors in the full PCA loading space, compared (z-score and ratio) to
     randomly selected gene sets of the same size.
3. **Over-factorisation / splitting** — feature-space ICA whitens loadings, not
   cell activities, so a program split across two ICs produces correlated cell
   activities. ``activity_splitting`` reports each IC's largest ``|r|`` with
   any other IC.
4. **Salt-and-pepper noise** — ``knn_coherence`` computes Moran's I of each
   IC's cell activity on a row-normalised cell kNN graph (excluding self-loops):
   ``~1`` for coherent cell states, ``~0`` for scattered single-cell noise.

Every function returns one scalar per IC (shape ``(r,)``) plus diagnostics,
and :func:`summarize_rank` aggregates those into one summary value per rank.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse, stats
from scipy.optimize import linear_sum_assignment

from ._backend import _backend, array_module, resolve_device, to_host

__all__ = [
    "bh_adjust",
    "binomial_count_split",
    "cross_project_activities",
    "cross_split_match",
    "fit_glm_null",
    "glm_hits",
    "top_feature_indices",
    "effective_rank",
    "merge_effective_rank",
    "loading_coherence_null",
    "loading_coherence",
    "activity_splitting",
    "build_knn_graph",
    "row_normalize_graph",
    "knn_coherence",
    "match_previous_rank",
    "summarize_rank",
    "summarize_rank_step",
]


# --------------------------------------------------------------------------
# 1. GLM hits via cuglm
# --------------------------------------------------------------------------

def bh_adjust(pvalues):
    """Benjamini-Hochberg FDR adjustment, preserving NaNs."""
    p = np.asarray(pvalues, dtype=np.float64)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order] * (m / np.arange(1, m + 1, dtype=np.float64))
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    res = np.empty(m, dtype=np.float64)
    res[order] = adjusted
    out[valid] = res
    return out


def binomial_count_split(counts, fit_fraction=0.5, *, seed=0):
    """Split a non-negative integer count matrix ``X = X_fit + X_test`` via
    entrywise Binomial thinning ``X_fit ~ Binomial(X, fit_fraction)``.

    Under a Poisson null (and to close approximation for modest-dispersion NB
    UMI counts), ``X_fit`` and ``X_test`` are independent, eliminating
    in-sample double-dipping when fitting PCA/ICA on ``X_fit`` and scoring
    diagnostics on ``X_test`` (Neufeld et al. 2024).
    """
    if isinstance(fit_fraction, bool) or not isinstance(
        fit_fraction, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"count_split must be a float in (0, 1), got {fit_fraction!r}")
    p = float(fit_fraction)
    if not np.isfinite(p) or not (0.0 < p < 1.0):
        raise ValueError(f"count_split must lie strictly in (0, 1), got {fit_fraction!r}")
    rng = np.random.default_rng(seed)
    if sparse.issparse(counts):
        coo = counts.tocoo()
        data = np.asarray(coo.data, dtype=np.float64)
        if data.size and (
            not np.all(np.isfinite(data))
            or np.any(data < 0)
            or np.any(np.floor(data) != data)
        ):
            raise ValueError("count_split requires finite non-negative integer counts")
        n_int = data.astype(np.int64)
        d_fit = rng.binomial(n_int, p).astype(np.float32)
        d_test = (n_int - d_fit.astype(np.int64)).astype(np.float32)
        x_fit = sparse.csr_matrix((d_fit, (coo.row, coo.col)), shape=counts.shape)
        x_test = sparse.csr_matrix((d_test, (coo.row, coo.col)), shape=counts.shape)
        x_fit.eliminate_zeros()
        x_test.eliminate_zeros()
        return x_fit, x_test
    arr = np.asarray(counts, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0) or np.any(np.floor(arr) != arr):
        raise ValueError("count_split requires finite non-negative integer counts")
    n_int = arr.astype(np.int64)
    x_fit = rng.binomial(n_int, p).astype(np.float32)
    x_test = (n_int - x_fit.astype(np.int64)).astype(np.float32)
    return x_fit, x_test


def _prepare_glm_counts(counts, family, device="cpu"):
    """Prepare response matrix Y for cuglm.

    Handles NumPy, CuPy, and SciPy/CuPy sparse inputs. For ``family="binomial"``
    binarizes non-{0, 1} values and keeps sparse matrices in CSC so cuglm's
    fused sparse CUDA kernel can run. For other families on GPU, stages dense
    float64 on device once if it fits easily in VRAM (<= 1/8 of free memory),
    avoiding repeated host->device copies across ICs and ranks.
    """
    is_cupy = hasattr(counts, "get")
    if is_cupy:
        import cupy as cp
        import cupyx.scipy.sparse as cpx_sparse

        if cpx_sparse.issparse(counts):
            Y = counts if cpx_sparse.isspmatrix_csc(counts) else counts.tocsc()
            if family == "binomial" and Y.nnz and bool(((Y.data != 0) & (Y.data != 1)).any()):
                Y = (Y > 0).astype(cp.float32).tocsc()
                Y.eliminate_zeros()
            return Y
        Y = counts
        if family == "binomial" and bool(((Y != 0) & (Y != 1)).any()):
            Y = (Y > 0).astype(cp.float32)
        return Y

    if sparse.issparse(counts):
        Y = counts if sparse.isspmatrix_csc(counts) else counts.tocsc()
        if family == "binomial" and Y.nnz and ((Y.data != 0) & (Y.data != 1)).any():
            Y = (Y > 0).astype(np.float32).tocsc()
            Y.eliminate_zeros()
            return Y
        if device == "gpu" and family != "binomial":
            import cupy as cp

            free, _ = cp.cuda.runtime.memGetInfo()
            if Y.shape[0] * Y.shape[1] * 8 <= free // 8:
                return cp.asarray(Y.toarray(), dtype=cp.float64)
        return Y

    Y = np.asarray(counts)
    if family == "binomial" and ((Y != 0) & (Y != 1)).any():
        Y = (Y > 0).astype(np.float32)
    if device == "gpu" and family != "binomial":
        import cupy as cp

        free, _ = cp.cuda.runtime.memGetInfo()
        if Y.shape[0] * Y.shape[1] * 8 <= free // 8:
            return cp.asarray(Y, dtype=cp.float64)
    return Y


def _null_design(n_obs, covariates):
    """Intercept column plus optional nuisance covariates, shape (n_obs, p0)."""
    intercept = np.ones((n_obs, 1), dtype=np.float64)
    if covariates is None:
        return intercept
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov[:, None]
    if cov.shape[0] != n_obs:
        raise ValueError(f"covariates have {cov.shape[0]} rows, expected {n_obs}")
    if cov.shape[1] == 0:
        return intercept
    return np.hstack([intercept, cov])


def _standardize_columns(A):
    """Zero-mean, unit-SD columns; returns (A_std, valid_mask)."""
    A = np.asarray(A, dtype=np.float64)
    centred = A - A.mean(axis=0, keepdims=True)
    sd = centred.std(axis=0)
    valid = np.isfinite(sd) & (sd > 1e-12)
    out = np.zeros_like(centred)
    if valid.any():
        out[:, valid] = centred[:, valid] / sd[valid]
    return out, valid


def fit_glm_null(
    counts,
    *,
    family="nb",
    link=None,
    dispersion=None,
    size_factors=None,
    offset=None,
    covariates=None,
    device="auto",
    batch_size=None,
    tol=1e-8,
    max_iter=100,
):
    """Fit the intercept (+ covariates) null GLM once for LRT / dispersion reuse."""
    import cuglm

    dev = resolve_device(device)
    Y = _prepare_glm_counts(counts, family, device=dev)
    X0 = _null_design(Y.shape[0], covariates)
    if family == "nb" and dispersion is None:
        dispersion = "glmgampoi"
    res = cuglm.fit(
        Y,
        X0,
        family=family,
        link=link,
        dispersion=dispersion,
        size_factors=size_factors,
        offset=offset,
        device=dev,
        batch_size=batch_size,
        tol=tol,
        max_iter=max_iter,
    )
    return res, X0, Y


def _lrt_pvalues(full_res, null_res, df=1):
    """LRT p-values matching cuglm.GLMResult.lrt, reusing a pre-fitted null."""
    from cuglm import Status

    diff = null_res.deviance - full_res.deviance
    if full_res.family == "gaussian":
        stat = (diff / df) / (full_res.deviance / full_res.df_resid)
        pvalue = stats.f.sf(np.maximum(stat, 0.0), df, full_res.df_resid)
    else:
        stat = diff
        pvalue = stats.chi2.sf(np.maximum(stat, 0.0), df)
    no_mle = (Status.ALL_ZERO, Status.ALL_ONE)
    degenerate = np.isin(full_res.status, no_mle) | np.isin(null_res.status, no_mle)
    return np.where(degenerate, np.nan, pvalue)


def glm_hits(
    counts,
    activities,
    *,
    family="nb",
    link=None,
    dispersion=None,
    size_factors=None,
    offset=None,
    covariates=None,
    mode="marginal",
    test=None,
    alpha=0.05,
    min_abs_coef=0.0,
    min_hits=5,
    device="auto",
    null_fit=None,
    batch_size=None,
    tol=1e-8,
    max_iter=100,
):
    """Count significant GLM target features per IC using :mod:`cuglm`.

    Parameters
    ----------
    counts : (n_cells, n_features) sparse or dense array
        Raw counts (NB / Poisson), 0/1 detections (binomial), or continuous
        expression (Gaussian).
    activities : (n_cells, r) array
        Per-IC cell activities.
    family : ``"nb"``, ``"binomial"``, ``"poisson"`` or ``"gaussian"``
    link : ``"logit"`` or ``"cloglog"`` for binomial; ``None`` otherwise
    dispersion : NB overdispersion (scalar, per-feature array, ``"glmgampoi"``
        or ``"mle"``). Defaults to ``"glmgampoi"`` for ``family="nb"``.
    size_factors, offset : passed through to :func:`cuglm.fit`.
    covariates : optional (n_cells, p_cov) nuisance covariates included in both
        null and full designs.
    mode : ``"marginal"`` (default, ``Y ~ 1 + cov + a_k`` per IC) or
        ``"joint"`` (``Y ~ 1 + cov + A`` simultaneously). Marginal avoids
        complete separation when ``r`` is large and stays inside cuglm's fused
        sparse binomial kernel on ATAC data.
    test : ``"lrt"`` or ``"wald"``. Defaults to ``"lrt"`` for ``"marginal"``
        (robust to complete separation on marker genes; shares one null fit
        across all ICs and ranks) and ``"wald"`` for ``"joint"`` (one fit per
        rank).
    alpha : BH FDR significance threshold (default 0.05).
    min_abs_coef : minimum ``|coef|`` on the IC's standardized activity
        (default 0.0).
    min_hits : minimum number of hits for an IC to pass (default 5).
    null_fit : optional pre-fitted ``(GLMResult, X0, Y)`` tuple from
        :func:`fit_glm_null`, reused across ranks in a rank screen.
    """
    import cuglm

    if mode not in ("marginal", "joint"):
        raise ValueError(f"mode must be 'marginal' or 'joint', got {mode!r}")
    if test is None:
        test = "lrt" if mode == "marginal" else "wald"
    if test not in ("lrt", "wald"):
        raise ValueError(f"test must be 'lrt' or 'wald', got {test!r}")

    dev = resolve_device(device)
    A_std, valid_ic = _standardize_columns(activities)
    n_obs, r = A_std.shape
    if counts.shape[0] != n_obs:
        raise ValueError(
            f"counts has {counts.shape[0]} cells but activities has {n_obs}"
        )
    n_features = counts.shape[1]

    if null_fit is not None:
        null_res, X0, Y = null_fit
    else:
        Y = _prepare_glm_counts(counts, family, device=dev)
        X0 = _null_design(n_obs, covariates)
        null_res = None

    fit_disp = dispersion
    if family == "nb" and fit_disp is None:
        fit_disp = "glmgampoi"

    # For marginal LRT (or when NB dispersion is estimated in marginal mode),
    # fit the intercept+covariate null once and hold its dispersion fixed so
    # every IC's LRT is strictly nested and fast.
    if mode == "marginal" and (test == "lrt" or (family == "nb" and isinstance(fit_disp, str))):
        if null_res is None:
            null_res, X0, Y = fit_glm_null(
                Y,
                family=family,
                link=link,
                dispersion=fit_disp,
                size_factors=size_factors,
                offset=offset,
                covariates=covariates,
                device=dev,
                batch_size=batch_size,
                tol=tol,
                max_iter=max_iter,
            )
        if family == "nb" and isinstance(fit_disp, str):
            fit_disp = null_res.dispersion

    fit_kw = {
        "family": family,
        "link": link,
        "dispersion": fit_disp if family == "nb" else None,
        "size_factors": size_factors,
        "offset": offset,
        "device": dev,
        "batch_size": batch_size,
        "tol": tol,
        "max_iter": max_iter,
    }

    n_hits = np.zeros(r, dtype=np.int64)
    n_tested = np.zeros(r, dtype=np.int64)

    if mode == "marginal":
        p0 = X0.shape[1]
        contrast = np.zeros(p0 + 1, dtype=np.float64)
        contrast[-1] = 1.0
        coef_init = (
            np.hstack([null_res.coef, np.zeros((n_features, 1), dtype=np.float64)])
            if null_res is not None
            else None
        )
        for k in range(r):
            if not valid_ic[k]:
                continue
            Xk = np.column_stack([X0, A_std[:, k]])
            if np.linalg.matrix_rank(Xk) < Xk.shape[1]:
                continue
            res = cuglm.fit(Y, Xk, coef_init=coef_init, **fit_kw)
            if test == "lrt":
                pval = _lrt_pvalues(res, null_res, df=1)
            else:
                pval = res.wald(contrast)["pvalue"]
            fdr = bh_adjust(pval)
            tested = np.isfinite(fdr)
            n_tested[k] = int(tested.sum())
            hits = tested & (fdr <= alpha) & (np.abs(res.coef[:, -1]) >= min_abs_coef)
            n_hits[k] = int(hits.sum())
    else:
        p0 = X0.shape[1]
        active_idx = np.flatnonzero(valid_ic)
        if active_idx.size > 0:
            X_full = np.hstack([X0, A_std[:, active_idx]])
            if np.linalg.matrix_rank(X_full) < X_full.shape[1]:
                raise ValueError(
                    "joint GLM design [1, covariates, activities] is rank-deficient; "
                    "use mode='marginal' or drop collinear covariates"
                )
            res = cuglm.fit(Y, X_full, **fit_kw)
            if test == "wald":
                coef_ic = res.coef[:, p0:]
                se_ic = res.se[:, p0:]
                with np.errstate(divide="ignore", invalid="ignore"):
                    stat = coef_ic / se_ic
                dist = stats.t(res.df_resid) if family == "gaussian" else stats.norm()
                pvals = 2.0 * dist.sf(np.abs(stat))
                for pos, k in enumerate(active_idx):
                    fdr = bh_adjust(pvals[:, pos])
                    tested = np.isfinite(fdr)
                    n_tested[k] = int(tested.sum())
                    hits = tested & (fdr <= alpha) & (np.abs(coef_ic[:, pos]) >= min_abs_coef)
                    n_hits[k] = int(hits.sum())
            else:
                for pos, k in enumerate(active_idx):
                    keep = [j for j in range(X_full.shape[1]) if j != p0 + pos]
                    pval = res.lrt(X_full[:, keep])["pvalue"]
                    fdr = bh_adjust(pval)
                    tested = np.isfinite(fdr)
                    n_tested[k] = int(tested.sum())
                    hits = (
                        tested
                        & (fdr <= alpha)
                        & (np.abs(res.coef[:, p0 + pos]) >= min_abs_coef)
                    )
                    n_hits[k] = int(hits.sum())

    return {
        "n_hits": n_hits,
        "pass_mask": n_hits >= int(min_hits),
        "n_tested": n_tested,
        "mode": mode,
        "test": test,
        "family": family,
        "link": link,
        "alpha": float(alpha),
        "min_abs_coef": float(min_abs_coef),
        "min_hits": int(min_hits),
    }


# --------------------------------------------------------------------------
# 2. Merging diagnostics: top-gene correlation effective rank & loading coherence
# --------------------------------------------------------------------------

def top_feature_indices(loadings, top_n=30, *, pole="abs"):
    """Top ``m = min(top_n, n_features)`` feature indices per component.

    ``loadings`` has shape ``(r, n_features)`` (rows = components).
    ``pole="abs"`` ranks by ``|loading|`` (captures both unipolar and bipolar
    merges); ``pole="pos"`` ranks by signed positive loading.
    """
    if pole not in ("abs", "pos"):
        raise ValueError(f"pole must be 'abs' or 'pos', got {pole!r}")
    L = np.asarray(loadings, dtype=np.float64)
    if L.ndim != 2:
        raise ValueError(f"loadings must be 2D (r, n_features), got shape {L.shape}")
    r, n_features = L.shape
    m = int(min(int(top_n), n_features))
    if m < 2:
        raise ValueError(f"need at least 2 features (top_n={top_n}, n_features={n_features})")
    scores = np.abs(L) if pole == "abs" else L
    if m == n_features:
        return np.argsort(-scores, axis=1)
    part = np.argpartition(-scores, m - 1, axis=1)[:, :m]
    rows = np.arange(r)[:, None]
    order = np.argsort(-scores[rows, part], axis=1)
    return part[rows, order]


def effective_rank(corr, *, n_obs=None, noise_floor="mp"):
    """Spectral-entropy effective rank of a correlation matrix above a noise floor.

    With ``noise_floor="mp"`` (default), eigenvalues are shifted by the
    Marchenko-Pastur upper edge ``(1 + sqrt(m / n_obs))^2`` (or ``1.0`` when
    ``n_obs`` is omitted) so idiosyncratic gene-level noise does not inflate
    the rank of a pure single-module program. Returns:

    - ``~1.0`` when one coherent module explains the above-noise correlation;
    - ``~k`` when ``k`` equal uncorrelated modules are merged;
    - ``np.nan`` when no eigenvalue exceeds the noise floor.

    Pass ``noise_floor="unit"`` for excess over ``1.0`` or ``noise_floor=0.0``
    for the raw Roy-Vetterli spectral entropy of ``corr``.
    """
    C = np.asarray(corr, dtype=np.float64)
    m = C.shape[0]
    if m < 2:
        return np.nan
    eigvals = np.linalg.eigvalsh(0.5 * (C + C.T))[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    if noise_floor == "mp":
        floor = (1.0 + np.sqrt(m / float(n_obs))) ** 2 if n_obs is not None else 1.0
    elif noise_floor == "unit":
        floor = 1.0
    else:
        floor = float(noise_floor)
        if floor < 0:
            raise ValueError(f"noise_floor must be non-negative, got {noise_floor!r}")
    excess = np.maximum(eigvals - floor, 0.0)
    total = float(excess.sum())
    if total <= 0.0:
        return np.nan
    p = excess[excess > 0.0] / total
    return float(np.exp(-float((p * np.log(p)).sum())))


def _materialize_columns(expression, cols, xp):
    """Materialize ``(n_cells, len(cols))`` float64 values on ``xp``."""
    cols = np.asarray(cols, dtype=np.intp)
    # Matrix-free binned residual operator (NBResidualOperator / BernoulliResidualOperator)
    if hasattr(expression, "_host_residual_null_at") and getattr(
        expression, "depth_bins", None
    ) is not None:
        bins = np.arange(expression.n_bins, dtype=np.intp)[:, None]
        null_table = expression._host_residual_null_at(bins, cols[None, :])
        observed = expression._weighted_counts_host[:, cols].toarray()
        mat = xp.asarray(observed, dtype=xp.float32) - xp.asarray(
            null_table, dtype=xp.float32
        )[xp.asarray(expression.bin_index)]
        return mat.astype(xp.float64)
    # Exact-mode residual operator (compute exact residuals for requested columns)
    if hasattr(expression, "_residual_block") and hasattr(expression, "_observations"):
        out = np.empty((expression.shape[0], cols.size), dtype=np.float64)
        for pos, col in enumerate(cols):
            c = int(col)
            obs_col = expression._observations[:, c:c + 1].toarray()
            blk = expression._residual_block(c, c + 1, obs_col, np)
            if hasattr(expression, "_clipped_block"):
                blk = expression._clipped_block(blk, np)
            out[:, pos] = blk[:, 0]
        return xp.asarray(out, dtype=xp.float64)
    if sparse.issparse(expression):
        return xp.asarray(expression[:, cols].toarray(), dtype=xp.float64)
    return xp.asarray(np.asarray(expression)[:, cols], dtype=xp.float64)


def merge_effective_rank(
    loadings,
    expression,
    *,
    top_n=30,
    pole="abs",
    noise_floor="mp",
    use_gpu=True,
):
    """Per-IC merging diagnostic: effective rank of top-gene correlations.

    Parameters
    ----------
    loadings : (r, n_features) array
        Component loadings (rows = components).
    expression : residual operator or (n_cells, n_features) sparse/dense array
        Cell-by-feature matrix (ideally the Pearson residual operator from
        ``pp.residual_operator``). Only each IC's ``top_n`` columns are
        materialized at a time, keeping memory small.
    top_n : number of top-loading features per IC (default 30).
    pole : ``"abs"`` (default) or ``"pos"``.
    noise_floor : ``"mp"`` (default, Marchenko-Pastur upper edge), ``"unit"``,
        or a non-negative float (``0.0`` for raw spectral entropy).
    """
    xp, _ = array_module(use_gpu)
    idx = top_feature_indices(loadings, top_n=top_n, pole=pole)
    r, m = idx.shape
    n_cells = int(expression.shape[0])
    # Convert sparse matrix to CSC once so repeated column slicing is O(nnz_col).
    if sparse.issparse(expression) and not sparse.isspmatrix_csc(expression):
        expression = expression.tocsc()

    eranks = np.full(r, np.nan, dtype=np.float64)
    top_eigs = np.full(r, np.nan, dtype=np.float64)
    n_modes = np.zeros(r, dtype=np.int64)
    mean_abs_corr = np.full(r, np.nan, dtype=np.float64)

    for k in range(r):
        mat = _materialize_columns(expression, idx[k], xp)
        mat = mat - mat.mean(axis=0, keepdims=True)
        sd = xp.sqrt((mat * mat).mean(axis=0))
        valid = to_host(sd > 1e-12, xp)
        mv = int(valid.sum())
        if mv < 2:
            continue
        mat_v = mat[:, xp.asarray(valid)] / sd[xp.asarray(valid)][None, :]
        C = (mat_v.T @ mat_v) / float(n_cells)
        C_host = np.asarray(to_host(C, xp), dtype=np.float64)
        C_host = 0.5 * (C_host + C_host.T)
        np.fill_diagonal(C_host, 1.0)
        C_host = np.clip(C_host, -1.0, 1.0)

        eigvals = np.maximum(np.linalg.eigvalsh(C_host)[::-1], 0.0)
        top_eigs[k] = float(eigvals[0])
        if noise_floor == "mp":
            floor = (1.0 + np.sqrt(mv / float(n_cells))) ** 2
        elif noise_floor == "unit":
            floor = 1.0
        else:
            floor = float(noise_floor)
        n_modes[k] = int((eigvals > floor).sum())
        eranks[k] = effective_rank(C_host, n_obs=n_cells, noise_floor=noise_floor)
        off_sum = float(np.abs(C_host).sum() - mv)
        mean_abs_corr[k] = off_sum / (mv * (mv - 1))

    return {
        "effective_rank": eranks,
        "top_eigenvalue": top_eigs,
        "n_modes_above_floor": n_modes,
        "mean_abs_corr": mean_abs_corr,
        "top_n": int(m),
        "pole": pole,
        "noise_floor": noise_floor,
    }


def _unit_rows(vectors):
    """Row-normalise (n_features, d) vectors; returns (unit_vecs, valid_mask)."""
    V = np.asarray(vectors, dtype=np.float64)
    if V.ndim != 2:
        raise ValueError(f"gene_vectors must be 2D (n_features, d), got shape {V.shape}")
    norms = np.linalg.norm(V, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-12)
    U = np.zeros_like(V)
    if valid.any():
        U[valid] = V[valid] / norms[valid, None]
    return U, valid


def _batch_mean_abs_cos(U_batch, xp):
    """Mean off-diagonal |cos| for a batch of unit-row blocks (B, m, d)."""
    _, m, _ = U_batch.shape
    G = xp.abs(U_batch @ U_batch.transpose(0, 2, 1))
    diag = xp.einsum("bii->b", G)
    return to_host((G.sum(axis=(1, 2)) - diag) / float(m * (m - 1)), xp)


def loading_coherence_null(
    gene_vectors,
    top_n=30,
    *,
    n_random=200,
    seed=0,
    use_gpu=True,
):
    """Random-gene-set baseline for :func:`loading_coherence`.

    Draws ``n_random`` subsets of size ``top_n`` without replacement from the
    non-zero rows of ``gene_vectors`` and returns the mean and SD of their
    mean off-diagonal ``|cos|``. Computed once and shared across ranks.
    """
    xp, _ = array_module(use_gpu)
    U, valid = _unit_rows(gene_vectors)
    pool = np.flatnonzero(valid)
    m = int(min(int(top_n), pool.size))
    if m < 2 or int(n_random) < 1:
        return {
            "null_mean": np.nan,
            "null_sd": np.nan,
            "n_random": int(n_random),
            "top_n": m,
            "seed": int(seed),
        }
    rng = np.random.default_rng(seed)
    n_random = int(n_random)
    draws = np.empty((n_random, m), dtype=np.intp)
    for b in range(n_random):
        draws[b] = rng.choice(pool, size=m, replace=False)

    U_dev = xp.asarray(U, dtype=xp.float64)
    scores = np.empty(n_random, dtype=np.float64)
    batch = 64
    for lo in range(0, n_random, batch):
        hi = min(lo + batch, n_random)
        idx_b = xp.asarray(draws[lo:hi])
        scores[lo:hi] = _batch_mean_abs_cos(U_dev[idx_b], xp)

    return {
        "null_mean": float(scores.mean()),
        "null_sd": float(scores.std(ddof=1)) if n_random > 1 else np.nan,
        "n_random": n_random,
        "top_n": m,
        "seed": int(seed),
    }


def loading_coherence(
    loadings,
    gene_vectors,
    *,
    top_n=30,
    pole="abs",
    n_random=200,
    seed=0,
    null=None,
    use_gpu=True,
):
    """Coherence of each IC's top-gene loading vectors vs random gene sets.

    For each IC, computes the mean pairwise ``|cos|`` among its top ``top_n``
    genes in ``gene_vectors`` (typically the full max-rank PCA loadings
    ``pf_pca_components``, weighted by singular values). Comparing against
    random gene sets of size ``top_n`` gives both a z-score (``coherence_z``)
    and ratio (``coherence_ratio``). A pure program has high coherence; a
    merged IC mixes orthogonal gene groups and drops; noise sits near zero.
    """
    xp, _ = array_module(use_gpu)
    U, valid = _unit_rows(gene_vectors)
    idx = top_feature_indices(loadings, top_n=top_n, pole=pole)
    r, m = idx.shape

    if null is None:
        null = loading_coherence_null(
            gene_vectors, top_n=m, n_random=n_random, seed=seed, use_gpu=use_gpu
        )
    null_mean = float(null["null_mean"])
    null_sd = float(null["null_sd"])

    coh = np.full(r, np.nan, dtype=np.float64)
    U_dev = xp.asarray(U, dtype=xp.float64)
    for k in range(r):
        cols = idx[k][valid[idx[k]]]
        if cols.size < 2:
            continue
        Uk = U_dev[xp.asarray(cols)]
        G = xp.abs(Uk @ Uk.T)
        mv = int(cols.size)
        coh[k] = float(to_host((G.sum() - xp.trace(G)) / float(mv * (mv - 1)), xp))

    if np.isfinite(null_sd) and null_sd > 1e-12:
        coh_z = (coh - null_mean) / null_sd
    else:
        coh_z = np.full(r, np.nan, dtype=np.float64)
    if np.isfinite(null_mean) and null_mean > 1e-12:
        coh_ratio = coh / null_mean
    else:
        coh_ratio = np.full(r, np.nan, dtype=np.float64)

    return {
        "coherence": coh,
        "coherence_z": coh_z,
        "coherence_ratio": coh_ratio,
        "null_mean": null_mean,
        "null_sd": null_sd,
        "top_n": int(m),
        "pole": pole,
        "n_random": int(null["n_random"]),
        "seed": int(null["seed"]),
    }


# --------------------------------------------------------------------------
# 3. Splitting diagnostic: pairwise cell-activity correlation
# --------------------------------------------------------------------------

def activity_splitting(activities, *, split_r=0.5):
    """Per-IC splitting diagnostic: largest ``|r|`` of cell activity with any other IC.

    Feature-space ICA whitens loadings, not cell activities, so when a program
    splits into two components their cell activities correlate strongly.
    """
    A_std, valid = _standardize_columns(activities)
    n_obs, r = A_std.shape
    corr = np.eye(r, dtype=np.float64)
    if r > 1 and n_obs > 1:
        C = (A_std.T @ A_std) / float(n_obs)
        C = np.clip(0.5 * (C + C.T), -1.0, 1.0)
        np.fill_diagonal(C, 1.0)
        if not valid.all():
            invalid = ~valid
            C[invalid, :] = np.nan
            C[:, invalid] = np.nan
            np.fill_diagonal(C, 1.0)
        corr = C

    max_abs = np.zeros(r, dtype=np.float64)
    partner_r = np.zeros(r, dtype=np.float64)
    partner = np.full(r, -1, dtype=np.int64)
    if r > 1:
        abs_c = np.abs(corr).copy()
        np.fill_diagonal(abs_c, -1.0)
        for k in range(r):
            if not valid[k]:
                max_abs[k] = np.nan
                partner_r[k] = np.nan
                continue
            row = np.where(np.isfinite(abs_c[k]), abs_c[k], -1.0)
            best = int(np.argmax(row))
            if row[best] >= 0.0:
                max_abs[k] = float(row[best])
                partner_r[k] = float(corr[k, best])
                partner[k] = best

    split_mask = np.where(np.isfinite(max_abs), max_abs >= float(split_r), False)
    return {
        "max_abs_r": max_abs,
        "partner_r": partner_r,
        "partner": partner,
        "corr": corr,
        "split_mask": split_mask,
        "split_r": float(split_r),
    }


# --------------------------------------------------------------------------
# 4. kNN coherence of cell activity ("salt-and-pepper" detector)
# --------------------------------------------------------------------------

def build_knn_graph(embedding, *, n_neighbors=15, use_gpu=True, chunk=2048):
    """Row-normalised exact kNN adjacency graph (self-loops excluded).

    Uses chunked Euclidean squared distances via GEMM + ``argpartition`` on
    CuPy (GPU) or NumPy (CPU), so no extra kNN library is needed.
    """
    X = np.asarray(embedding, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"embedding must be 2D (n_cells, d), got shape {X.shape}")
    n = X.shape[0]
    if n < 2:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    k = int(min(int(n_neighbors), n - 1))
    if k < 1:
        raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}")

    xp, _ = array_module(use_gpu)
    Xd = xp.asarray(X, dtype=xp.float32)
    norms2 = xp.sum(Xd * Xd, axis=1)
    indices = np.empty((n, k), dtype=np.int32)
    step = int(max(1, min(chunk, n)))
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        blk = Xd[lo:hi]
        dist2 = norms2[lo:hi, None] + norms2[None, :] - 2.0 * (blk @ Xd.T)
        local = xp.arange(hi - lo)
        dist2[local, xp.arange(lo, hi)] = xp.inf
        if k < n - 1:
            part = xp.argpartition(dist2, k - 1, axis=1)[:, :k]
        else:
            part = xp.argsort(dist2, axis=1)[:, :k]
        indices[lo:hi] = to_host(part, xp).astype(np.int32)

    indptr = np.arange(0, (n + 1) * k, k, dtype=np.int64)
    data = np.full(n * k, 1.0 / float(k), dtype=np.float64)
    return sparse.csr_matrix((data, indices.ravel(), indptr), shape=(n, n))


def row_normalize_graph(graph):
    """Zero diagonal self-loops and row-normalise a sparse cell graph to CSR."""
    W = sparse.csr_matrix(graph, dtype=np.float64, copy=True)
    if W.shape[0] != W.shape[1]:
        raise ValueError(f"graph must be square, got shape {W.shape}")
    W.setdiag(0.0)
    W.eliminate_zeros()
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    inv = np.where(row_sums > 0.0, 1.0 / np.where(row_sums > 0.0, row_sums, 1.0), 0.0)
    return sparse.diags(inv) @ W


def knn_coherence(activities, graph, *, knn_min=0.1, use_gpu=True):
    """Moran's I of each IC's cell activity on a row-normalised cell kNN graph.

    For centred activity ``a`` and row-normalised ``W`` (zero diagonal):

        I = (a^T W a) / (a^T a)

    Smooth / locally coherent programs score near ``1``; scattered
    "salt-and-pepper" noise components score near ``0``.
    """
    A = np.asarray(activities, dtype=np.float64)
    n_obs = A.shape[0]
    if graph.shape != (n_obs, n_obs):
        raise ValueError(
            f"graph has shape {graph.shape}, expected {(n_obs, n_obs)}"
        )
    Ac = A - A.mean(axis=0, keepdims=True)
    denom = (Ac * Ac).sum(axis=0)

    xp, on_gpu = array_module(use_gpu)
    if on_gpu:
        import cupyx.scipy.sparse as cpx_sparse

        W_dev = cpx_sparse.csr_matrix(graph.astype(np.float64))
        Ac_dev = xp.asarray(Ac, dtype=xp.float64)
        numer = to_host((Ac_dev * (W_dev @ Ac_dev)).sum(axis=0), xp)
    else:
        WA = graph @ Ac
        numer = (Ac * WA).sum(axis=0)

    coh = np.where(denom > 1e-24, numer / np.where(denom > 1e-24, denom, 1.0), np.nan)
    salt_and_pepper = np.where(np.isfinite(coh), coh < float(knn_min), True)
    return {
        "coherence": coh,
        "salt_and_pepper": salt_and_pepper,
        "knn_min": float(knn_min),
    }


# --------------------------------------------------------------------------
# Cross-rank matching and per-rank aggregation
# --------------------------------------------------------------------------

def match_previous_rank(activities_prev, activities_curr):
    """Match rank-``r`` activities against the previous rank ``r_prev < r``.

    Hungarian matching on ``|corr(A_prev, A_curr)|`` identifies the ``r_prev``
    carried-over components and marks the remaining ``r - r_prev`` unmatched
    columns as newly learned at rank ``r`` (``is_new``). Also reports each
    current component's maximum ``|r|`` against any component of the previous
    rank (``prev_max_abs_r``), distinguishing splits/unmerges of existing
    programs from brand-new orthogonal directions.
    """
    ap, valid_p = _standardize_columns(activities_prev)
    ac, valid_c = _standardize_columns(activities_curr)
    n_obs, r_prev = ap.shape
    r_curr = ac.shape[1]
    if ac.shape[0] != n_obs:
        raise ValueError(
            f"activities_prev has {n_obs} cells but activities_curr has {ac.shape[0]}"
        )
    if r_prev > r_curr:
        raise ValueError(
            f"expected previous rank ({r_prev}) <= current rank ({r_curr})"
        )
    abs_corr = np.abs((ap.T @ ac) / float(max(n_obs, 1)))
    abs_corr = np.clip(abs_corr, 0.0, 1.0)
    if not valid_p.all():
        abs_corr[~valid_p, :] = 0.0
    if not valid_c.all():
        abs_corr[:, ~valid_c] = 0.0

    row_i, col_j = linear_sum_assignment(-abs_corr)
    is_new = np.ones(r_curr, dtype=bool)
    is_new[col_j] = False
    prev_match = np.full(r_curr, -1, dtype=np.int64)
    prev_match[col_j] = row_i
    prev_match_r = np.full(r_curr, np.nan, dtype=np.float64)
    prev_match_r[col_j] = abs_corr[row_i, col_j]
    prev_max_abs_r = abs_corr.max(axis=0) if r_prev > 0 else np.full(r_curr, np.nan)
    return {
        "is_new": is_new,
        "prev_match": prev_match,
        "prev_match_r": prev_match_r,
        "prev_max_abs_r": prev_max_abs_r,
    }


def _safe_stat(arr, fn):
    arr = np.asarray(arr, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(fn(finite)) if finite.size else np.nan


def summarize_rank(per_ic, *, mask=None):
    """Collapse one rank's per-IC screen arrays (or a boolean subset ``mask``) into scalars."""
    glm_n_hits = np.asarray(per_ic["glm_n_hits"], dtype=np.int64)
    glm_pass = np.asarray(per_ic["glm_pass"], dtype=bool)
    sel = np.asarray(mask, dtype=bool) if mask is not None else None
    if sel is not None:
        glm_n_hits = glm_n_hits[sel]
        glm_pass = glm_pass[sel]

    n = int(glm_n_hits.size)
    out = {
        "rank": n,
        "n_glm_pass": int(glm_pass.sum()),
        "frac_glm_pass": float(glm_pass.mean()) if n else np.nan,
        "median_glm_hits": _safe_stat(glm_n_hits, np.median),
    }
    if "merge_effective_rank" not in per_ic:
        return out

    erank = np.asarray(per_ic["merge_effective_rank"], dtype=np.float64)
    coh = np.asarray(per_ic["loading_coherence"], dtype=np.float64)
    coh_z = np.asarray(per_ic["loading_coherence_z"], dtype=np.float64)
    split_r = np.asarray(per_ic["split_max_abs_r"], dtype=np.float64)
    partner_r = np.asarray(
        per_ic.get("split_partner_r", per_ic["split_max_abs_r"]), dtype=np.float64
    )
    split_mask = np.asarray(per_ic["split_mask"], dtype=bool)
    knn_coh = np.asarray(per_ic["knn_coherence"], dtype=np.float64)
    sap = np.asarray(per_ic["salt_and_pepper"], dtype=bool)
    if sel is not None:
        erank = erank[sel]
        coh = coh[sel]
        coh_z = coh_z[sel]
        split_r = split_r[sel]
        partner_r = partner_r[sel]
        split_mask = split_mask[sel]
        knn_coh = knn_coh[sel]
        sap = sap[sel]

    out.update({
        "mean_merge_effective_rank": _safe_stat(erank, np.mean),
        "median_merge_effective_rank": _safe_stat(erank, np.median),
        "max_merge_effective_rank": _safe_stat(erank, np.max),
        "median_loading_coherence": _safe_stat(coh, np.median),
        "median_loading_coherence_z": _safe_stat(coh_z, np.median),
        "max_split_abs_r": _safe_stat(split_r, np.max),
        "median_split_abs_r": _safe_stat(split_r, np.median),
        "median_split_partner_r": _safe_stat(partner_r, np.median),
        "n_split": int(split_mask.sum()),
        "median_knn_coherence": _safe_stat(knn_coh, np.median),
        "min_knn_coherence": _safe_stat(knn_coh, np.min),
        "n_salt_and_pepper": int(sap.sum()),
        "n_clean": int((glm_pass & ~sap & ~split_mask).sum()),
    })
    return out


def summarize_rank_step(per_ic):
    """Global summary plus ``new_*`` summaries over components newly learned at this rank."""
    out = summarize_rank(per_ic)
    if "is_new" not in per_ic:
        return out
    is_new = np.asarray(per_ic["is_new"], dtype=bool)
    sub = summarize_rank(per_ic, mask=is_new)
    out["n_new"] = sub.pop("rank")
    for key, val in sub.items():
        out[f"new_{key}"] = val
    prev_max = np.asarray(per_ic["prev_max_abs_r"], dtype=np.float64)
    prev_match_r = np.asarray(per_ic["prev_match_r"], dtype=np.float64)
    out["new_median_prev_max_r"] = _safe_stat(prev_max[is_new], np.median)
    out["carried_min_match_r"] = _safe_stat(prev_match_r[~is_new], np.min)
    return out


# --------------------------------------------------------------------------
# Cell-split cross-projection ICA
# --------------------------------------------------------------------------

def cross_project_activities(operator, components, score_to_activity):
    """Project cells in ``operator`` through another split's ICA readout filter.

    Given PCA ``components`` ``(r, n_features)`` and ICA ``score_to_activity``
    ``(r, r)`` fitted on a source cell split, forms the readout filter
    ``F = components.T @ score_to_activity`` ``(n_features, r)`` and evaluates
    ``operator.matmat(F)`` ``(n_cells_dst, r)`` without materializing any dense
    cell-by-feature residual matrix.
    """
    comps = np.asarray(components, dtype=np.float64)
    s2a = np.asarray(score_to_activity, dtype=np.float64)
    if comps.ndim != 2:
        raise ValueError(f"components must be 2-D, got shape {comps.shape}")
    if s2a.shape != (comps.shape[0], comps.shape[0]):
        raise ValueError(
            f"score_to_activity shape {s2a.shape} does not match "
            f"components rank {comps.shape[0]}"
        )
    readout = np.ascontiguousarray(comps.T @ s2a, dtype=np.float32)
    if hasattr(operator, "matmat"):
        device = getattr(operator, "device", "cpu")
        xp, _ = _backend(device)
        return np.asarray(to_host(operator.matmat(readout), xp), dtype=np.float64)
    return np.asarray(operator @ readout, dtype=np.float64)


def _abs_corr_columns(x, y):
    """Pairwise ``|corr(x[:, i], y[:, j])`` with zero-variance columns zeroed."""
    xz, valid_x = _standardize_columns(x)
    yz, valid_y = _standardize_columns(y)
    if xz.shape[0] != yz.shape[0]:
        raise ValueError(
            f"row count mismatch: {xz.shape[0]} vs {yz.shape[0]}"
        )
    n_obs = max(xz.shape[0], 1)
    corr = np.abs((xz.T @ yz) / float(n_obs))
    corr = np.clip(corr, 0.0, 1.0)
    if not valid_x.all():
        corr[~valid_x, :] = 0.0
    if not valid_y.all():
        corr[:, ~valid_y] = 0.0
    return corr


def cross_split_match(act_a, act_b, proj_b_from_a, proj_a_from_b):
    """Hungarian-match two disjoint cell-split ICA fits via cross-projection.

    Evaluates how well split A's ICA readout filter reproduces split B's
    independently fitted cell activities on split B's cells (``r_ba``), and
    symmetrically split B's filter on split A's cells (``r_ab``). Matches
    components one-to-one on the symmetrized correlation
    ``r_sym = 0.5 * (r_ba + r_ab)`` and returns results sorted descending by
    ``r_sym``.
    """
    act_a = np.asarray(act_a, dtype=np.float64)
    act_b = np.asarray(act_b, dtype=np.float64)
    proj_ba = np.asarray(proj_b_from_a, dtype=np.float64)
    proj_ab = np.asarray(proj_a_from_b, dtype=np.float64)
    if act_a.ndim != 2 or act_b.ndim != 2:
        raise ValueError("act_a and act_b must be 2-D arrays")
    r = act_a.shape[1]
    if act_b.shape[1] != r or proj_ba.shape != act_b.shape or proj_ab.shape != act_a.shape:
        raise ValueError(
            f"incompatible shapes: act_a={act_a.shape}, act_b={act_b.shape}, "
            f"proj_b_from_a={proj_ba.shape}, proj_a_from_b={proj_ab.shape}"
        )

    corr_ba = _abs_corr_columns(proj_ba, act_b)
    corr_ab = _abs_corr_columns(act_a, proj_ab)
    corr_sym = 0.5 * (corr_ba + corr_ab)
    corr_min = np.minimum(corr_ba, corr_ab)

    row_i, col_j = linear_sum_assignment(-corr_sym)
    r_sym = corr_sym[row_i, col_j]
    order = np.argsort(-r_sym, kind="stable")
    row_i = row_i[order]
    col_j = col_j[order]

    return {
        "r_sym": corr_sym[row_i, col_j],
        "r_min": corr_min[row_i, col_j],
        "r_ba": corr_ba[row_i, col_j],
        "r_ab": corr_ab[row_i, col_j],
        "pairs": np.column_stack([row_i, col_j]).astype(np.int64),
        "corr_sym": corr_sym,
        "corr_min": corr_min,
    }
