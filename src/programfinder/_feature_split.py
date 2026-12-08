"""Numeric core for the Feature-Split Joint GLM screen (cuglm).

Tests features of a modality against IC activities reconstructed from the
opposite half of that modality's features (while keeping the partner modality's
weights intact in joint multi-modal fits):

- :func:`feature_split_activities`: single-pass linear activity reconstruction
  ``W`` over a residual or stacked operator, returning ``(full, A, B)``,
  ``rebuilt_r``, ``r_ab``, and pure within-modality ``r_ab_modality``.
- :func:`sample_dummies`, :func:`between_sample_share`, :func:`shuffle_within`:
  within-sample design matrix helpers and row-wise shuffled-IC null generator.
- :func:`wald_pvalues`, :func:`bh_columns`, :func:`conservative_genome_bh`:
  two-sided Wald p-values and per-IC BH / conservative genome-wide BH.
- :func:`fit_feature_split_glm`: chunked GPU/CPU joint GLM fitting via
  :mod:`cuglm` (NB with ``glmgampoi`` dispersion for counts; ``binomial`` with
  ``cloglog`` link for binarized ATAC), slicing chunks on host before GPU upload.
"""

from __future__ import annotations

import numbers

import numpy as np
from scipy import sparse
from scipy.stats import norm

from ._backend import _backend, resolve_device, to_host
from ._screen import _import_cuglm, _standardize_columns, bh_adjust

__all__ = [
    "between_sample_share",
    "bh_columns",
    "col_corr",
    "conservative_genome_bh",
    "feature_split_activities",
    "fit_feature_split_glm",
    "project_feature_halves",
    "sample_dummies",
    "shuffle_within",
    "wald_pvalues",
]

# cuglm.Status codes representing valid MLE fits (CONVERGED=0, SINGULAR=8;
# in SINGULAR, unidentified coefficients already carry se=NaN and drop out of Wald tests).
_VALID_CUGLM_STATUS = (0, 8)


def empty_glm_result(K: int, n_tested_genome: int) -> dict:
    """Canonical empty GLM result dictionary."""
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
        "n_tested_genome": int(n_tested_genome),
    }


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
        return np.full(A.shape[1], np.nan, dtype=np.float64)
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    means = np.zeros((n_groups, A.shape[1]), dtype=np.float64)
    np.add.at(means, codes, Ac)
    means /= np.maximum(counts[:, None], 1.0)
    between = (means ** 2 * counts[:, None]).sum(axis=0)
    share = np.where(tot > 1e-24, between / np.where(tot > 1e-24, tot, 1.0), np.nan)
    return np.clip(share, 0.0, 1.0)


def shuffle_within(A: np.ndarray, samples=None, *, seed=0) -> np.ndarray:
    """Permute whole rows of ``A`` within each sample (or globally), preserving IC covariance."""
    arr = np.asarray(A, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if samples is None:
        return arr[rng.permutation(arr.shape[0])]
    out = arr.copy()
    _, codes = np.unique(np.asarray(samples), return_inverse=True)
    for g in range(int(codes.max()) + 1 if codes.size else 0):
        rows = np.flatnonzero(codes == g)
        out[rows] = arr[rng.permutation(rows)]
    return out


def wald_pvalues(coef: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Two-sided normal Wald p-values from ``coef`` and ``se`` (NaN-safe)."""
    c = np.asarray(coef, dtype=np.float64)
    s = np.asarray(se, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(s > 0.0, c / s, np.nan)
    p = 2.0 * norm.sf(np.abs(z))
    return np.where(np.isfinite(z), p, np.nan)


def bh_columns(pvalues: np.ndarray, *, m: int | None = None) -> np.ndarray:
    """Per-column Benjamini-Hochberg FDR adjustment, keeping NaNs out of the count."""
    p = np.asarray(pvalues, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    for k in range(p.shape[1]):
        q[:, k] = bh_adjust(p[:, k], m=m)
    return q


def conservative_genome_bh(pvalues: np.ndarray, n_tested_genome: int) -> np.ndarray:
    """Conservative genome-wide BH q-values scaled by ``n_tested_genome``."""
    n_genome = int(n_tested_genome)
    if n_genome < 1:
        raise ValueError(f"n_tested_genome must be >= 1, got {n_genome}")
    return bh_columns(pvalues, m=n_genome)


def feature_split_activities(
    operator,
    weights: np.ndarray,
    half_a: np.ndarray,
    *,
    feature_slice: slice | None = None,
    stored_activities: np.ndarray | None = None,
) -> dict:
    """Build full and feature-split activities ``(A, B)`` in a single linear ``matmat`` pass.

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

    K = W.shape[1]
    device = getattr(operator, "device", "cpu")
    xp, _ = _backend(device)

    W_mod_a = np.zeros_like(W)
    W_mod_a[sl][mask_a] = W[sl][mask_a]
    W_mod_b = np.zeros_like(W)
    W_mod_b[sl][~mask_a] = W[sl][~mask_a]

    is_full = sl == slice(0, W.shape[0])
    if is_full:
        packed = np.ascontiguousarray(np.hstack((W_mod_a, W_mod_b)), dtype=np.float32)
        proj = np.asarray(to_host(operator.matmat(packed), xp), dtype=np.float64)
        mod_a, mod_b = proj[:, :K], proj[:, K:]
        act_a, act_b = mod_a, mod_b
        full = mod_a + mod_b
    else:
        W_partner = W.copy()
        W_partner[sl] = 0.0
        packed = np.ascontiguousarray(np.hstack((W_mod_a, W_mod_b, W_partner)), dtype=np.float32)
        proj = np.asarray(to_host(operator.matmat(packed), xp), dtype=np.float64)
        mod_a, mod_b, partner = proj[:, :K], proj[:, K : 2 * K], proj[:, 2 * K :]
        act_a = mod_a + partner
        act_b = mod_b + partner
        full = mod_a + mod_b + partner

    rebuilt_r = (
        np.abs(col_corr(full, stored_activities))
        if stored_activities is not None
        else np.ones(K, dtype=np.float64)
    )
    r_ab = col_corr(act_a, act_b)
    r_ab_modality = r_ab.copy() if is_full else col_corr(mod_a, mod_b)
    return {
        "full": full,
        "A": act_a,
        "B": act_b,
        "rebuilt_r": rebuilt_r,
        "r_ab": r_ab,
        "r_ab_modality": r_ab_modality,
        "half_a": mask_a,
    }


def project_feature_halves(
    operator,
    basis: np.ndarray,
    half_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project an operator once onto feature halves ``(A, B)`` of a ``(max_r, n_features)`` basis.

    Returns ``(Q_a, Q_b)``, each of shape ``(n_obs, max_r)``, such that for any
    prefix rank ``r <= max_r`` and ICA linear map ``M`` (``(r, r)``),
    ``Q_a[:, :r] @ M`` equals ``operator.matmat((basis[:r].T * mask_a[:, None]) @ M)``.
    """
    P = np.asarray(basis, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != operator.shape[1]:
        raise ValueError(
            f"basis shape {P.shape} does not match operator feature count {operator.shape[1]}"
        )
    mask_a = np.asarray(half_a, dtype=bool)
    if mask_a.shape != (P.shape[1],):
        raise ValueError(f"half_a shape {mask_a.shape} does not match feature count {P.shape[1]}")
    if not mask_a.any() or mask_a.all():
        raise ValueError("half_a must contain at least one feature in each half")

    max_r = P.shape[0]
    W_a = P.T.copy()
    W_a[~mask_a] = 0.0
    W_b = P.T.copy()
    W_b[mask_a] = 0.0

    xp, _ = _backend(getattr(operator, "device", "cpu"))
    packed = np.ascontiguousarray(np.hstack((W_a, W_b)), dtype=np.float32)
    proj = np.asarray(to_host(operator.matmat(packed), xp), dtype=np.float64)
    return proj[:, :max_r], proj[:, max_r:]


def _slice_columns_csc(Y, chunk_ids: np.ndarray) -> sparse.csc_matrix:
    """Extract ``Y[:, chunk_ids]`` as float32 CSC without converting all columns of a large CSR."""
    if sparse.isspmatrix_csc(Y):
        sub = Y[:, chunk_ids]
        return sub if sub.dtype == np.float32 else sub.astype(np.float32)
    if sparse.isspmatrix_csr(Y):
        col_map = np.full(Y.shape[1], -1, dtype=np.int32)
        col_map[chunk_ids] = np.arange(chunk_ids.size, dtype=np.int32)
        mapped = col_map[Y.indices]
        keep = mapped >= 0
        csum = np.empty(Y.indices.size + 1, dtype=np.int64)
        csum[0] = 0
        np.cumsum(keep, out=csum[1:])
        new_indptr = csum[Y.indptr]
        sub_csr = sparse.csr_matrix(
            (np.asarray(Y.data[keep], dtype=np.float32), mapped[keep], new_indptr),
            shape=(Y.shape[0], chunk_ids.size),
            dtype=np.float32,
        )
        out = sub_csr.tocsc()
        if not out.has_canonical_format:
            out.sum_duplicates()
        return out
    return sparse.csc_matrix(Y, dtype=np.float32)[:, chunk_ids]


def _dispersion_for_chunk(dispersion, chunk_ids: np.ndarray, n_feat: int):
    if dispersion is None or isinstance(dispersion, str):
        return dispersion
    if isinstance(dispersion, numbers.Real) and not isinstance(dispersion, (bool, np.bool_)):
        return float(dispersion)
    arr = np.asarray(dispersion, dtype=np.float64)
    if arr.shape != (n_feat,):
        raise ValueError(
            f"vector dispersion shape {arr.shape} does not match n_features ({n_feat},)"
        )
    return arr[chunk_ids]


def fit_feature_split_glm(
    Y,
    half_a: np.ndarray,
    act_a: np.ndarray,
    act_b: np.ndarray,
    *,
    depth: np.ndarray,
    tested_mask: np.ndarray,
    samples=None,
    covariates: np.ndarray | None = None,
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

    Note: for ``family="binomial"`` with more than 12 total design columns
    (intercept + samples + K), :mod:`cuglm` uses its dense block kernel and
    emits a notice rather than its sparse binomial kernel.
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

    base_parts = [np.ones((n_obs, 1), dtype=np.float64)]
    if samples is not None:
        base_parts.append(sample_dummies(samples))
    if covariates is not None:
        cov = np.asarray(covariates, dtype=np.float64)
        if cov.ndim == 1:
            cov = cov[:, None]
        if cov.shape[0] != n_obs:
            raise ValueError(f"covariates rows {cov.shape[0]} != n_obs {n_obs}")
        if cov.shape[1]:
            keep = np.ptp(cov, axis=0) > 0.0
            if keep.any():
                base_parts.append(cov[:, keep])
    base = np.hstack(base_parts)
    n_base = base.shape[1]
    cols = slice(n_base, n_base + K)

    # Keep Y on host without full CSC conversion when slicing a small CSR subset (e.g. top_union)
    use_subset = feature_indices is not None
    if use_subset:
        target_feats = np.asarray(sorted({int(f) for f in feature_indices}), dtype=np.int64)
        n_genome = int(n_tested_genome) if n_tested_genome is not None else int(tested.sum())
    else:
        target_feats = np.flatnonzero(tested).astype(np.int64)
        n_genome = int(target_feats.size)

    if sparse.isspmatrix_csc(Y) and Y.dtype == np.float32:
        Y_host = Y
    elif sparse.isspmatrix_csr(Y) and target_feats.size * 2 < n_feat:
        Y_host = Y
    else:
        Y_host = sparse.csc_matrix(Y, dtype=np.float32)

    cp = cusp = None
    if dev == "gpu":
        import cupy as cp
        import cupyx.scipy.sparse as cusp

    fam_kw: dict = {"family": family, "device": dev, "max_iter": int(max_iter), "tol": float(tol)}
    if family == "binomial":
        fam_kw["link"] = "cloglog" if link is None else link
    elif link is not None:
        fam_kw["link"] = link

    # Validate vector dispersion upfront before looping
    if family == "nb":
        _dispersion_for_chunk(dispersion, np.zeros(0, dtype=np.int64), n_feat)

    # Split null_max_features across halves so total fitted <= null_max_features
    cap_per_half: dict[str, int | None] = {"A": None, "B": None}
    was_capped = False
    if null and null_max_features is not None:
        cap = int(null_max_features)
        if cap < 1:
            raise ValueError(f"null_max_features must be >= 1, got {null_max_features!r}")
        cap_per_half = {"A": (cap + 1) // 2, "B": cap // 2}

    ss_cap, ss_shuf_a, ss_shuf_b = np.random.SeedSequence(int(null_seed)).spawn(3)
    rng_cap = np.random.default_rng(ss_cap)
    shuf_seeds = {"A": ss_shuf_a, "B": ss_shuf_b}
    step = max(1, int(chunk_features))

    out_feats, out_coef, out_se, out_p, out_status, out_built = [], [], [], [], [], []

    for built_label, act_mat in (("A", act_a), ("B", act_b)):
        other_mask = (~mask_a[target_feats]) if built_label == "A" else mask_a[target_feats]
        feats_h = target_feats[other_mask]
        h_cap = cap_per_half[built_label]
        if h_cap is not None and h_cap < feats_h.size:
            was_capped = True
            feats_h = (
                np.sort(rng_cap.choice(feats_h, size=h_cap, replace=False))
                if h_cap > 0
                else np.zeros(0, dtype=np.int64)
            )
        if feats_h.size == 0:
            continue

        Z = np.asarray(act_mat, dtype=np.float64)
        if null:
            Z = shuffle_within(Z, samples, seed=shuf_seeds[built_label])
        Z, _ = _standardize_columns(Z)
        X = np.hstack([base, Z])

        coef_h = np.full((feats_h.size, K), np.nan, dtype=np.float32)
        se_h = np.full((feats_h.size, K), np.nan, dtype=np.float32)
        status_h = np.zeros(feats_h.size, dtype=np.int32)

        for start in range(0, feats_h.size, step):
            stop = min(start + step, feats_h.size)
            chunk_ids = feats_h[start:stop]
            Y_chunk_host = _slice_columns_csc(Y_host, chunk_ids)
            if family == "binomial" and Y_chunk_host.nnz:
                d_min, d_max = float(Y_chunk_host.data.min()), float(Y_chunk_host.data.max())
                if d_min <= 0.0 or d_max != 1.0:
                    Y_chunk_host = Y_chunk_host.copy()
                    Y_chunk_host.data = (Y_chunk_host.data > 0).astype(np.float32)
                    Y_chunk_host.eliminate_zeros()
            Y_chunk = cusp.csc_matrix(Y_chunk_host) if dev == "gpu" else Y_chunk_host
            kw = dict(fam_kw)
            if family == "nb":
                kw["dispersion"] = _dispersion_for_chunk(dispersion, chunk_ids, n_feat)
            res = cuglm.fit(Y_chunk, X, size_factors=depth_arr, **kw)
            st = np.asarray(res.status, dtype=np.int32)
            bad = ~np.isin(st, _VALID_CUGLM_STATUS)
            cf = np.asarray(res.coef[:, cols], dtype=np.float32)
            se = np.asarray(res.se[:, cols], dtype=np.float32)
            if bad.any():
                cf = cf.copy()
                se = se.copy()
                cf[bad] = np.nan
                se[bad] = np.nan
            coef_h[start:stop] = cf
            se_h[start:stop] = se
            status_h[start:stop] = st
            if dev == "gpu":
                del Y_chunk
                cp.get_default_memory_pool().free_all_blocks()

        out_feats.append(feats_h)
        out_coef.append(coef_h)
        out_se.append(se_h)
        out_p.append(wald_pvalues(coef_h, se_h))
        out_status.append(status_h)
        out_built.append(np.full(feats_h.size, built_label, dtype="U1"))

    if not out_feats:
        return empty_glm_result(K, n_genome)

    feats_all = np.concatenate(out_feats)
    order = np.argsort(feats_all, kind="mergesort")
    feats_all = feats_all[order]
    coef_all = np.concatenate(out_coef, axis=0)[order]
    se_all = np.concatenate(out_se, axis=0)[order]
    p_all = np.concatenate(out_p, axis=0)[order]
    status_all = np.concatenate(out_status)[order]
    built_all = np.concatenate(out_built)[order]

    # Always adjust across the pooled genome family (conservative when subsetted or capped)
    q_all = (
        conservative_genome_bh(p_all, n_genome)
        if (use_subset or was_capped)
        else bh_columns(p_all)
    )
    return {
        "features": feats_all,
        "coef": coef_all,
        "se": se_all,
        "pvalue": p_all,
        "qvalue": q_all,
        "status": status_all,
        "built_half": built_all,
        "n_tested_genome": n_genome,
        "was_capped": bool(was_capped),
    }
