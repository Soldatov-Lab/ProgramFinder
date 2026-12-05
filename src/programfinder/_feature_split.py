"""Numeric core for the Feature-Split Joint GLM screen (cuglm).

Tests features of a modality against IC activities reconstructed strictly from
the **other** half of that modality's features (while keeping the partner
modality's weights untouched in joint multi-modal fits):

- :func:`feature_split_activities`: exact linear activity reconstruction
  ``W`` over a residual or stacked operator, zeroing out one feature half at a
  time to build ``(activities_A, activities_B)`` and recording ``rebuilt_r``
  and split reliability ``r_ab``.
- :func:`sample_dummies`, :func:`between_sample_share`, :func:`shuffle_within`:
  within-sample design matrix helpers and shuffled-IC null generator.
- :func:`wald_pvalues`, :func:`bh_columns`, :func:`conservative_genome_bh`:
  two-sided Wald p-values, per-IC BH adjustment, and conservative genome-wide
  BH for top-union fast screening.
- :func:`fit_feature_split_glm`: chunked GPU/CPU joint GLM fitting via
  :mod:`cuglm` (NB with ``glmgampoi`` dispersion for counts; ``binomial`` with
  ``cloglog`` link for binarized ATAC).
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.stats import norm

from ._backend import _backend, resolve_device, to_host

__all__ = [
    "col_corr",
    "sample_dummies",
    "between_sample_share",
    "shuffle_within",
    "wald_pvalues",
    "bh_columns",
    "conservative_genome_bh",
    "feature_split_activities",
    "fit_feature_split_glm",
]


def col_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Column-wise Pearson correlation between matching 2-D arrays ``X`` and ``Y``."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.shape != Y.shape or X.ndim != 2:
        raise ValueError(f"X and Y must be matching 2-D arrays, got {X.shape} vs {Y.shape}")
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    denom = np.sqrt((Xc ** 2).sum(axis=0) * (Yc ** 2).sum(axis=0))
    numer = (Xc * Yc).sum(axis=0)
    out = np.where(denom > 1e-24, numer / np.where(denom > 1e-24, denom, 1.0), np.nan)
    return np.clip(out, -1.0, 1.0)


def sample_dummies(samples) -> np.ndarray:
    """Treatment-coded sample indicator matrix ``(n_obs, n_samples - 1)`` (first level = ref)."""
    arr = np.asarray(samples)
    levels, idx = np.unique(arr, return_inverse=True)
    if levels.size <= 1:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    D = np.zeros((arr.shape[0], levels.size), dtype=np.float64)
    D[np.arange(arr.shape[0]), idx] = 1.0
    return D[:, 1:]


def between_sample_share(activities: np.ndarray, samples) -> np.ndarray:
    """Fraction of each column's centered variance explained by sample means."""
    A = np.asarray(activities, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    Ac = A - A.mean(axis=0, keepdims=True)
    tot = (Ac ** 2).sum(axis=0)
    _, codes = np.unique(np.asarray(samples), return_inverse=True)
    n_groups = int(codes.max()) + 1 if codes.size else 0
    if n_groups <= 1:
        return np.zeros(A.shape[1], dtype=np.float64)
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    means = np.zeros((n_groups, A.shape[1]), dtype=np.float64)
    np.add.at(means, codes, Ac)
    means /= np.maximum(counts[:, None], 1.0)
    between = (means ** 2 * counts[:, None]).sum(axis=0)
    share = np.where(tot > 1e-24, between / np.where(tot > 1e-24, tot, 1.0), np.nan)
    return np.clip(share, 0.0, 1.0)


def shuffle_within(A: np.ndarray, samples=None, *, seed: int = 0) -> np.ndarray:
    """Permute each column of ``A`` independently within each sample (or globally)."""
    arr = np.asarray(A, dtype=np.float64)
    rng = np.random.default_rng(seed)
    out = arr.copy()
    if samples is None:
        n = arr.shape[0]
        for k in range(arr.shape[1]):
            out[:, k] = arr[rng.permutation(n), k]
        return out
    _, codes = np.unique(np.asarray(samples), return_inverse=True)
    for g in range(int(codes.max()) + 1 if codes.size else 0):
        rows = np.flatnonzero(codes == g)
        for k in range(arr.shape[1]):
            out[rows, k] = arr[rng.permutation(rows), k]
    return out


def wald_pvalues(coef: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Two-sided normal Wald p-values from ``coef`` and ``se`` (NaN-safe)."""
    c = np.asarray(coef, dtype=np.float64)
    s = np.asarray(se, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(s > 0.0, c / s, np.nan)
    p = 2.0 * norm.sf(np.abs(z))
    p = np.where(np.isfinite(z), p, np.nan)
    return p


def bh_columns(pvalues: np.ndarray) -> np.ndarray:
    """Per-column Benjamini-Hochberg FDR adjustment, keeping NaNs out of the count."""
    p = np.asarray(pvalues, dtype=np.float64)
    q = np.full_like(p, np.nan)
    for k in range(p.shape[1]):
        ok = np.flatnonzero(np.isfinite(p[:, k]))
        if ok.size == 0:
            continue
        pk = np.clip(p[ok, k], 0.0, 1.0)
        order = np.argsort(pk, kind="mergesort")
        ranks = np.arange(1, ok.size + 1, dtype=np.float64)
        ranked = pk[order] * (ok.size / ranks)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        q[ok[order], k] = np.clip(ranked, 0.0, 1.0)
    return q


def conservative_genome_bh(pvalues: np.ndarray, n_tested_genome: int) -> np.ndarray:
    """Conservative genome-wide BH q-values when only a subset of features was fitted.

    Scales each ranked p-value by ``n_tested_genome / rank`` (treating all
    unfitted genome features as having ``p = 1``), giving a valid upper bound
    on the full-genome BH q-value for every fitted feature.
    """
    n_genome = int(n_tested_genome)
    if n_genome < 1:
        raise ValueError(f"n_tested_genome must be >= 1, got {n_genome}")
    p = np.asarray(pvalues, dtype=np.float64)
    out = np.ones_like(p, dtype=np.float64)
    for k in range(p.shape[1]):
        pk = p[:, k]
        valid = np.isfinite(pk)
        if not valid.any():
            out[:, k] = np.nan
            continue
        pv = np.clip(pk[valid], 0.0, 1.0)
        order = np.argsort(pv, kind="mergesort")
        ranks = np.arange(1, pv.size + 1, dtype=np.float64)
        q_sorted = np.minimum.accumulate((pv[order] * (n_genome / ranks))[::-1])[::-1]
        q_sorted = np.clip(q_sorted, 0.0, 1.0)
        qk = np.ones_like(pv)
        qk[order] = q_sorted
        out[valid, k] = qk
        out[~valid, k] = np.nan
    return out


def feature_split_activities(
    operator,
    weights: np.ndarray,
    half_a: np.ndarray,
    *,
    feature_slice: slice | None = None,
    stored_activities: np.ndarray | None = None,
) -> dict:
    """Build full and feature-split activities ``(A, B)`` from linear readout weights ``W``.

    Parameters
    ----------
    operator : centred residual operator or :class:`StackedOperator`
    weights : ``(n_op_features, K)`` exact linear readout matrix mapping
        residual features to IC activities (``components.T @ score_to_activity``).
    half_a : boolean mask of length ``n_tested_modality_features``
    feature_slice : slice into ``weights`` rows for the tested modality.
        When testing one modality inside a :class:`StackedOperator`, features
        outside ``feature_slice`` (the partner modality) are left untouched in
        both halves because they carry no sampling noise from the tested features.
    stored_activities : optional ``(n_obs, K)`` stored activities for
        rebuilding verification ``rebuilt_r = |corr(full, stored)|``.
    """
    W = np.asarray(weights, dtype=np.float64)
    if W.ndim != 2 or W.shape[0] != operator.shape[1]:
        raise ValueError(
            f"weights shape {W.shape} does not match operator feature count {operator.shape[1]}"
        )
    sl = slice(0, W.shape[0]) if feature_slice is None else feature_slice
    n_mod = len(range(*sl.indices(W.shape[0])))
    mask_a = np.asarray(half_a, dtype=bool)
    if mask_a.shape != (n_mod,):
        raise ValueError(f"half_a shape {mask_a.shape} does not match modality size {n_mod}")
    if not mask_a.any() or mask_a.all():
        raise ValueError("half_a must contain at least one feature in each half")

    device = getattr(operator, "device", "cpu")
    xp, _ = _backend(device)

    def _proj(mat: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(mat, dtype=np.float32)
        return np.asarray(to_host(operator.matmat(arr), xp), dtype=np.float64)

    full = _proj(W)
    W_a = W.copy()
    W_a[sl][~mask_a] = 0.0
    W_b = W.copy()
    W_b[sl][mask_a] = 0.0
    act_a = _proj(W_a)
    act_b = _proj(W_b)

    rebuilt_r = (
        np.abs(col_corr(full, stored_activities))
        if stored_activities is not None
        else np.ones(W.shape[1], dtype=np.float64)
    )
    r_ab = col_corr(act_a, act_b)
    if sl == slice(0, W.shape[0]):
        r_ab_modality = r_ab.copy()
    else:
        W_mod_a = np.zeros_like(W)
        W_mod_a[sl][mask_a] = W[sl][mask_a]
        W_mod_b = np.zeros_like(W)
        W_mod_b[sl][~mask_a] = W[sl][~mask_a]
        r_ab_modality = col_corr(_proj(W_mod_a), _proj(W_mod_b))
    return {
        "full": full,
        "A": act_a,
        "B": act_b,
        "rebuilt_r": rebuilt_r,
        "r_ab": r_ab,
        "r_ab_modality": r_ab_modality,
        "half_a": mask_a,
    }


def _import_cuglm():
    try:
        import cuglm
    except ImportError as exc:
        raise ImportError(
            "feature_split_glm requires the optional `cuglm` package. "
            "Install `cuglm` to run feature-split GLM screening."
        ) from exc
    return cuglm


def _zscore_columns(Z: np.ndarray) -> np.ndarray:
    Zc = np.asarray(Z, dtype=np.float64) - np.mean(Z, axis=0, keepdims=True)
    sd = np.std(Zc, axis=0, keepdims=True)
    return Zc / np.where(sd > 1e-12, sd, 1.0)


def fit_feature_split_glm(
    Y,
    half_a: np.ndarray,
    act_a: np.ndarray,
    act_b: np.ndarray,
    *,
    depth: np.ndarray,
    tested_mask: np.ndarray,
    samples=None,
    family: str = "nb",
    link: str | None = None,
    dispersion="glmgampoi",
    chunk_features: int = 10_000,
    max_iter: int = 100,
    tol: float = 1e-8,
    device: str = "auto",
    feature_indices: np.ndarray | None = None,
    n_tested_genome: int | None = None,
    null: bool = False,
    null_seed: int = 0,
    null_max_features: int | None = None,
) -> dict:
    """Chunked joint GLM fitting of each feature half against the opposite-half activities.

    Tests half ``B`` features against ``act_a`` and half ``A`` features against
    ``act_b`` in a joint within-sample design
    ``eta = log(depth) + b_sample + sum_k beta_k * zscore(IC_k)``.

    When ``feature_indices`` is None (full-genome ``scope="all"``), fits every
    feature with ``tested_mask == True`` and computes per-half BH q-values.
    When ``feature_indices`` is provided (``scope="top_union"``), fits only
    ``feature_indices`` and computes conservative genome-wide BH q-values
    scaled by ``n_tested_genome``.
    """
    cuglm = _import_cuglm()
    dev = resolve_device(device)
    n_obs, n_feat = Y.shape
    K = act_a.shape[1]
    if act_a.shape != (n_obs, K) or act_b.shape != (n_obs, K):
        raise ValueError("act_a and act_b must have shape (n_obs, K)")
    mask_a = np.asarray(half_a, dtype=bool)
    tested = np.asarray(tested_mask, dtype=bool)
    if mask_a.shape != (n_feat,) or tested.shape != (n_feat,):
        raise ValueError("half_a and tested_mask must have length n_features")

    depth_arr = np.maximum(np.asarray(depth, dtype=np.float64).ravel(), 1e-12)
    if depth_arr.shape != (n_obs,):
        raise ValueError(f"depth length {depth_arr.shape} != n_obs {n_obs}")

    if samples is not None:
        base = np.hstack([np.ones((n_obs, 1), dtype=np.float64), sample_dummies(samples)])
    else:
        base = np.ones((n_obs, 1), dtype=np.float64)
    n_base = base.shape[1]
    cols = slice(n_base, n_base + K)

    # Prepare sparse CSC matrix on host or device (binarizing for binomial)
    Y_csc = sparse.csc_matrix(Y, dtype=np.float32)
    if family == "binomial":
        Y_csc = Y_csc.copy()
        Y_csc.data = (Y_csc.data > 0).astype(np.float32)
        Y_csc.eliminate_zeros()

    if dev == "gpu":
        import cupy as cp
        import cupyx.scipy.sparse as cusp

        Y_dev = cusp.csc_matrix(Y_csc)
    else:
        cp = None
        Y_dev = Y_csc

    use_subset = feature_indices is not None
    if use_subset:
        target_feats = np.asarray(sorted({int(f) for f in feature_indices}), dtype=np.int64)
        n_genome = int(n_tested_genome) if n_tested_genome is not None else int(tested.sum())
    else:
        target_feats = np.flatnonzero(tested).astype(np.int64)
        n_genome = int(target_feats.size)

    fam_kw: dict = {"family": family, "device": dev, "max_iter": int(max_iter), "tol": float(tol)}
    if family == "binomial":
        fam_kw["link"] = "cloglog" if link is None else link
    elif family == "nb":
        fam_kw["dispersion"] = dispersion

    rng_cap = np.random.default_rng(int(null_seed) + 1)
    step = max(1, int(chunk_features))

    out_feats = []
    out_coef = []
    out_se = []
    out_p = []
    out_q = []
    out_status = []
    out_built = []

    for built_label, act_mat in (("A", act_a), ("B", act_b)):
        # Features from the OTHER half (strictly disjoint from the activities)
        other_mask = (~mask_a[target_feats]) if built_label == "A" else mask_a[target_feats]
        feats_h = target_feats[other_mask]
        if null and null_max_features is not None and (int(null_max_features) // 2) < feats_h.size:
            take = max(1, int(null_max_features) // 2)
            feats_h = np.sort(rng_cap.choice(feats_h, size=take, replace=False))
        if feats_h.size == 0:
            continue

        Z = np.asarray(act_mat, dtype=np.float64)
        if null:
            Z = shuffle_within(Z, samples, seed=int(null_seed))
        Z = _zscore_columns(Z)
        X = np.hstack([base, Z])

        Yh = Y_dev[:, cp.asarray(feats_h)] if dev == "gpu" else Y_dev[:, feats_h]
        coef_h = np.full((feats_h.size, K), np.nan, dtype=np.float32)
        se_h = np.full((feats_h.size, K), np.nan, dtype=np.float32)
        status_h = np.zeros(feats_h.size, dtype=np.int32)

        for start in range(0, feats_h.size, step):
            stop = min(start + step, feats_h.size)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="the sparse binomial kernel")
                res = cuglm.fit(Yh[:, start:stop], X, size_factors=depth_arr, **fam_kw)
            coef_h[start:stop] = np.asarray(res.coef[:, cols], dtype=np.float32)
            se_h[start:stop] = np.asarray(res.se[:, cols], dtype=np.float32)
            status_h[start:stop] = np.asarray(res.status, dtype=np.int32)
            if dev == "gpu":
                cp.get_default_memory_pool().free_all_blocks()

        del Yh
        p_h = wald_pvalues(coef_h, se_h)
        q_h = bh_columns(p_h) if not use_subset else np.full_like(p_h, np.nan)

        out_feats.append(feats_h)
        out_coef.append(coef_h)
        out_se.append(se_h)
        out_p.append(p_h)
        out_q.append(q_h)
        out_status.append(status_h)
        out_built.append(np.full(feats_h.size, built_label, dtype="U1"))

    if dev == "gpu":
        del Y_dev
        cp.get_default_memory_pool().free_all_blocks()

    if not out_feats:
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
            "n_tested_genome": n_genome,
        }

    feats_all = np.concatenate(out_feats)
    coef_all = np.concatenate(out_coef, axis=0)
    se_all = np.concatenate(out_se, axis=0)
    p_all = np.concatenate(out_p, axis=0)
    status_all = np.concatenate(out_status)
    built_all = np.concatenate(out_built)

    order = np.argsort(feats_all, kind="mergesort")
    feats_all = feats_all[order]
    coef_all = coef_all[order]
    se_all = se_all[order]
    p_all = p_all[order]
    status_all = status_all[order]
    built_all = built_all[order]

    if use_subset:
        q_all = conservative_genome_bh(p_all, n_genome)
    else:
        q_all = np.concatenate(out_q, axis=0)[order]

    return {
        "features": feats_all,
        "coef": coef_all,
        "se": se_all,
        "pvalue": p_all,
        "qvalue": q_all,
        "status": status_all,
        "built_half": built_all,
        "n_tested_genome": n_genome,
    }
