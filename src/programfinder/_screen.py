"""Numeric core for ICA rank screening.

Implements the numeric helpers shared by :func:`programfinder.tl.rank_screen`
and :mod:`programfinder.tl.joint`:

1. **Multiple-testing and count-thinning helpers** (:func:`bh_adjust`,
   :func:`binomial_count_split`) — conservative genome-wide Benjamini-Hochberg
   adjustment and entrywise Binomial count splitting (used by multi-modal
   molecular cross-validation in :func:`programfinder.tl.mcv_weight_sweep`).
2. **Cross-rank matching and per-rank aggregation**
   (:func:`match_previous_rank`, :func:`summarize_rank_step`).
3. **Cell-split cross-projection ICA** (:func:`cross_project_pca`,
   :func:`cross_split_match`) — projects held-out cell halves through the
   opposite half's PCA/ICA readout filter without materializing dense
   residuals, and Hungarian-matches components on symmetrized activity
   correlation ``r_sym``.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from ._backend import _backend, to_host

__all__ = [
    "bh_adjust",
    "binomial_count_split",
    "cross_project_pca",
    "cross_split_match",
    "match_previous_rank",
    "summarize_rank_step",
]


def _import_cuglm():
    try:
        import cuglm
    except ImportError as exc:
        raise ImportError(
            "GLM rank screening requires the optional `cuglm` package. "
            "Install `cuglm`, or pass method='cross_split' for dependency-free screening."
        ) from exc
    return cuglm


# --------------------------------------------------------------------------
# 1. Multiple-testing and count-thinning helpers
# --------------------------------------------------------------------------

def bh_adjust(pvalues, *, m=None):
    """Benjamini-Hochberg FDR adjustment, preserving NaNs.

    Pass ``m >= n_finite`` for conservative genome-wide BH when only a subset of
    hypotheses was evaluated (treating unfitted hypotheses as ``p = 1``).
    """
    p = np.asarray(pvalues, dtype=np.float64)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return out
    denom = n_valid if m is None else int(m)
    if denom < n_valid:
        raise ValueError(
            f"BH hypothesis count m={denom} < number of finite p-values {n_valid}"
        )
    pv = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order] * (denom / np.arange(1, n_valid + 1, dtype=np.float64))
    adjusted = np.clip(np.minimum.accumulate(ranked[::-1])[::-1], 0.0, 1.0)
    res = np.empty(n_valid, dtype=np.float64)
    res[order] = adjusted
    out[valid] = res
    return out


def _is_nonneg_integer(values):
    """True when every entry of ``values`` is finite, non-negative, and integral."""
    arr = np.asarray(values)
    if not arr.size:
        return True
    if np.issubdtype(arr.dtype, np.integer):
        return bool(np.all(arr >= 0))
    arr_f = np.asarray(arr, dtype=np.float64)
    return bool(
        np.all(np.isfinite(arr_f)) and np.all(arr_f >= 0) and np.all(np.floor(arr_f) == arr_f)
    )


def binomial_count_split(counts, fit_fraction=0.5, *, seed=0):
    """Split a non-negative integer count matrix ``X = X_fit + X_test`` via
    entrywise Binomial thinning ``X_fit ~ Binomial(X, fit_fraction)``.

    Under a Poisson null (``phi = 0``), ``X_fit`` and ``X_test`` are exactly
    independent (Neufeld et al. 2024). Under a Negative Binomial null with
    ``Var(X) = mu + phi * mu^2``, Binomial thinning leaves positive residual
    covariance ``p * (1 - p) * phi * mu^2`` (exact NB thinning requires
    known-dispersion Beta-Binomial splitting), so for NB counts this acts as a
    fast empirical thinning heuristic that works well at modest overdispersion.
    """
    if isinstance(fit_fraction, (bool, np.bool_)) or not isinstance(
        fit_fraction, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"fit_fraction must be a float in (0, 1), got {fit_fraction!r}")
    p = float(fit_fraction)
    if not np.isfinite(p) or not (0.0 < p < 1.0):
        raise ValueError(f"fit_fraction must lie strictly in (0, 1), got {fit_fraction!r}")
    rng = np.random.default_rng(seed)

    if sparse.issparse(counts):
        csr = counts.tocsr()
        if not _is_nonneg_integer(csr.data):
            raise ValueError("binomial_count_split requires finite non-negative integer counts")
        n_int = np.asarray(csr.data, dtype=np.int64)
        fits_i32 = not n_int.size or int(n_int.max()) <= np.iinfo(np.int32).max
        out_dtype = np.int32 if fits_i32 else np.int64
        d_fit = rng.binomial(n_int, p).astype(out_dtype)
        d_test = (n_int - d_fit).astype(out_dtype)
        x_fit = sparse.csr_matrix((d_fit, csr.indices.copy(), csr.indptr.copy()), shape=csr.shape)
        x_test = sparse.csr_matrix((d_test, csr.indices.copy(), csr.indptr.copy()), shape=csr.shape)
        x_fit.eliminate_zeros()
        x_test.eliminate_zeros()
        return x_fit, x_test

    if not _is_nonneg_integer(counts):
        raise ValueError("binomial_count_split requires finite non-negative integer counts")
    n_int = np.asarray(counts, dtype=np.int64)
    fits_i32 = not n_int.size or int(n_int.max()) <= np.iinfo(np.int32).max
    out_dtype = np.int32 if fits_i32 else np.int64
    d_fit = rng.binomial(n_int, p).astype(out_dtype)
    d_test = (n_int - d_fit).astype(out_dtype)
    return d_fit, d_test


def _standardize_columns(A):
    """Zero-mean, unit-SD columns; returns ``(A_std, valid_mask)``."""
    A = np.asarray(A, dtype=np.float64)
    centred = A - A.mean(axis=0, keepdims=True)
    sd = centred.std(axis=0)
    valid = np.isfinite(sd) & (sd > 1e-12)
    out = np.zeros_like(centred)
    if valid.any():
        out[:, valid] = centred[:, valid] / sd[valid]
    return out, valid


# --------------------------------------------------------------------------
# 2. Cross-rank matching and per-rank aggregation
# --------------------------------------------------------------------------

def _abs_corr_columns(x, y):
    """Pairwise ``|corr(x[:, i], y[:, j])`` with zero-variance columns zeroed."""
    xz, _ = _standardize_columns(x)
    yz, _ = _standardize_columns(y)
    if xz.shape[0] != yz.shape[0]:
        raise ValueError(f"row count mismatch: {xz.shape[0]} vs {yz.shape[0]}")
    return np.clip(np.abs((xz.T @ yz) / float(max(xz.shape[0], 1))), 0.0, 1.0)


def match_previous_rank(activities_prev, activities_curr):
    """Match rank-``r`` activities against the previous rank ``r_prev < r``.

    Hungarian matching on ``|corr(A_prev, A_curr)|`` identifies the ``r_prev``
    carried-over components and marks the remaining ``r - r_prev`` unmatched
    columns as newly learned at rank ``r`` (``is_new``).
    """
    abs_corr = _abs_corr_columns(activities_prev, activities_curr)
    r_prev, r_curr = abs_corr.shape
    if r_prev > r_curr:
        raise ValueError(f"expected previous rank ({r_prev}) <= current rank ({r_curr})")
    row_i, col_j = linear_sum_assignment(-abs_corr)
    is_new = np.ones(r_curr, dtype=bool)
    is_new[col_j] = False
    prev_match = np.full(r_curr, -1, dtype=np.int64)
    prev_match[col_j] = row_i
    prev_match_r = np.full(r_curr, np.nan, dtype=np.float64)
    prev_match_r[col_j] = abs_corr[row_i, col_j]
    prev_max_abs_r = abs_corr.max(axis=0)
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


def _summarize_glm_subset(hits, passed):
    n = int(hits.size)
    return {
        "n": n,
        "n_glm_pass": int(passed.sum()),
        "frac_glm_pass": float(passed.mean()) if n else np.nan,
        "median_glm_hits": _safe_stat(hits, np.median),
    }


def summarize_rank_step(per_ic):
    """Global summary plus ``new_*`` summaries over components newly learned at this rank."""
    hits = np.asarray(per_ic["glm_n_hits"], dtype=np.int64)
    passed = np.asarray(per_ic["glm_pass"], dtype=bool)
    is_new = np.asarray(per_ic["is_new"], dtype=bool)

    all_s = _summarize_glm_subset(hits, passed)
    new_s = _summarize_glm_subset(hits[is_new], passed[is_new])
    prev_max = np.asarray(per_ic["prev_max_abs_r"], dtype=np.float64)
    prev_match_r = np.asarray(per_ic["prev_match_r"], dtype=np.float64)
    return {
        "rank": all_s["n"],
        "n_glm_pass": all_s["n_glm_pass"],
        "frac_glm_pass": all_s["frac_glm_pass"],
        "median_glm_hits": all_s["median_glm_hits"],
        "n_new": new_s["n"],
        "new_n_glm_pass": new_s["n_glm_pass"],
        "new_frac_glm_pass": new_s["frac_glm_pass"],
        "new_median_glm_hits": new_s["median_glm_hits"],
        "new_median_prev_max_r": _safe_stat(prev_max[is_new], np.median),
        "carried_min_match_r": _safe_stat(prev_match_r[~is_new], np.min),
    }


# --------------------------------------------------------------------------
# 3. Cell-split cross-projection ICA
# --------------------------------------------------------------------------

def cross_project_pca(operator, components):
    """Project cells in ``operator`` onto another split's PCA basis ``(r_max, n_features)``.

    Evaluates ``operator.matmat(components.T)`` ``(n_cells_dst, r_max)`` once
    per split and direction without materializing dense residuals; rank-``r``
    cross-projected ICA activities follow cheaply as
    ``proj_pca[:, :r] @ score_to_activity``.
    """
    basis = np.ascontiguousarray(np.asarray(components, dtype=np.float32).T)
    device = getattr(operator, "device", "cpu")
    xp, _ = _backend(device)
    return np.asarray(to_host(operator.matmat(basis), xp), dtype=np.float64)


def cross_split_match(act_a, act_b, proj_b_from_a, proj_a_from_b):
    """Hungarian-match two disjoint cell-split ICA fits via cross-projection.

    Matches components one-to-one on the symmetrized correlation
    ``r_sym = 0.5 * (|r(A_hat_{B<-A}, A_B)| + |r(A_A, A_hat_{A<-B})|)`` and
    returns order-statistic arrays sorted descending by ``r_sym``.
    """
    corr_ba = _abs_corr_columns(proj_b_from_a, act_b)
    corr_ab = _abs_corr_columns(act_a, proj_a_from_b)
    corr_sym = 0.5 * (corr_ba + corr_ab)
    corr_min = np.minimum(corr_ba, corr_ab)

    row_i, col_j = linear_sum_assignment(-corr_sym)
    order = np.argsort(-corr_sym[row_i, col_j], kind="stable")
    row_i = row_i[order]
    col_j = col_j[order]

    return {
        "r_sym": corr_sym[row_i, col_j],
        "r_min": corr_min[row_i, col_j],
        "r_ba": corr_ba[row_i, col_j],
        "r_ab": corr_ab[row_i, col_j],
        "pairs": np.column_stack([row_i, col_j]).astype(np.int64),
    }
