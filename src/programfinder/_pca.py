"""Matrix-free, explicitly centred randomized PCA of a residual operator.

A range finder
run against ``operator.matmat`` does not centre for free, and an uncentred
sketch spends its first direction on the mean vector. With column means ``mu``
and ``Zc = Z - 1 mu^T``,

    Zc @ R   = operator.matmat(R)  - 1 (mu^T R)
    Zc^T @ B = operator.rmatmat(B) - mu (1^T B)

``CentredOperator`` implements both, ``column_means`` computes ``mu`` through
the operator's own transpose product, and ``centring_residual`` measures the
fraction of the column mean left behind (0 correct, 1 if the correction is
dropped, 2 if applied on the wrong side).

The default range finder is Randomized Block Krylov (Musco & Musco 2015) with
CGS2 block re-orthogonalization, which converges exponentially faster than
subspace power iteration on flat-bulk spectra while keeping a small block width.
"""

from __future__ import annotations

import time
import warnings

import numpy as np

from ._backend import _backend, to_host

__all__ = [
    "PCA_METHODS",
    "CentredOperator",
    "column_means",
    "centring_residual",
    "randomized_pca",
    "subspace_agreement",
    "score_invariant_metrics",
    "score_invariant_frobenius",
    "warn_ritz_residuals",
    "block_probe_error",
    "materialize_feature_block",
]

PCA_METHODS = ("krylov", "power")
_KRYLOV_DROP_TOL = 1e-5


def column_means(operator, xp, n_blocks=64):
    """``mu_j = mean_i Z_ij`` through ``rmatmat``, summed in blocks.

    The two terms of ``Z^T 1`` (observed nonzeros and binned null) are each
    O(n) while their difference is small, and ``rmatmat`` works in float32.
    Summing ``n_blocks`` contiguous groups and adding those in float64 keeps
    the significant digits of the cancellation.
    """
    n_cells = operator.shape[0]
    n_blocks = int(min(max(n_blocks, 1), n_cells))
    edges = np.linspace(0, n_cells, n_blocks + 1).astype(np.int64)
    indicator = np.zeros((n_cells, n_blocks), np.float32)
    for block in range(n_blocks):
        indicator[edges[block]:edges[block + 1], block] = 1.0
    partial = np.asarray(to_host(operator.rmatmat(indicator), xp), np.float64)
    return xp.asarray(partial.sum(axis=1) / n_cells, dtype=xp.float32)


class CentredOperator:
    """``Zc = Z - 1 mu^T`` as a matrix-free operator.

    Only ``shape``, ``device``, ``matmat`` and ``rmatmat`` are provided, which
    is all the range finder touches.
    """

    def __init__(self, operator, mean=None):
        self._operator = operator
        self.device = getattr(operator, "device", "cpu")
        self.shape = operator.shape
        xp, _ = _backend(self.device)
        self._xp = xp
        self.mean = column_means(operator, xp) if mean is None else xp.asarray(mean)

    def matmat(self, right):
        xp = self._xp
        right = xp.asarray(right, dtype=xp.float32)
        out = xp.asarray(self._operator.matmat(right))
        return out - (self.mean[None, :] @ right)

    def rmatmat(self, left):
        xp = self._xp
        left = xp.asarray(left, dtype=xp.float32)
        out = xp.asarray(self._operator.rmatmat(left))
        return out - self.mean[:, None] * left.sum(axis=0)[None, :]


def centring_residual(centred, xp):
    """``||Zc^T 1|| / ||Z^T 1||``: 0 when centred, 1 without the correction."""
    ones = np.ones((centred.shape[0], 1), np.float32)
    residual = np.asarray(to_host(centred.rmatmat(ones), xp), np.float64).ravel()
    scale = float(np.linalg.norm(to_host(centred.mean, xp))) * centred.shape[0]
    return float(np.linalg.norm(residual) / max(scale, 1e-30))


def _krylov_memory_limit(xp, max_krylov_bytes):
    if max_krylov_bytes is not None:
        return int(max_krylov_bytes)
    if xp is not np and hasattr(xp, "cuda") and hasattr(xp.cuda, "runtime"):
        free_bytes = int(xp.cuda.runtime.memGetInfo()[0])
        return int(0.60 * free_bytes)
    return None


def _qr_filter(mat, scale_ref, xp, tol=_KRYLOV_DROP_TOL):
    """Reduced QR keeping only columns with ``|diag(R)|`` above ``tol * scale``."""
    q, r = xp.linalg.qr(mat, mode="reduced")
    diag_r = xp.abs(xp.diag(r))
    max_r = float(diag_r.max()) if diag_r.size else 0.0
    if max_r <= 0.0:
        return None
    thresh = tol * max(max_r, scale_ref, 1e-30)
    keep = xp.flatnonzero(diag_r > thresh)
    if int(keep.size) == 0:
        return None
    return q[:, keep]


def _block_krylov_basis(centred, block, n_power, seed, xp):
    """Orthonormal Krylov basis ``[Z_c Omega, (Z_c Z_c^T) Z_c Omega, ...]`` via CGS2."""
    n_cells, n_features = centred.shape
    max_rank = int(min(n_cells, n_features))
    total_cols = int(min((n_power + 1) * block, max_rank))
    omega = np.random.default_rng(seed).standard_normal(
        (n_features, block)
    ).astype(np.float32)
    y0 = centred.matmat(omega)
    del omega
    base_scale = float(xp.linalg.norm(y0, axis=0).max()) if y0.shape[1] else 0.0
    if base_scale <= 0.0:
        return xp.zeros((n_cells, 0), dtype=xp.float32)

    q_prev = _qr_filter(y0, base_scale, xp)
    del y0
    if q_prev is None:
        return xp.zeros((n_cells, 0), dtype=xp.float32)

    Q = xp.empty((n_cells, total_cols), dtype=xp.float32)
    take0 = min(int(q_prev.shape[1]), total_cols)
    Q[:, :take0] = q_prev[:, :take0]
    col = take0
    q_prev = q_prev[:, :take0]

    for _ in range(n_power):
        if col >= total_cols:
            break
        w_raw = centred.rmatmat(q_prev)
        w_scale = float(xp.linalg.norm(w_raw, axis=0).max()) if w_raw.shape[1] else 0.0
        if w_scale <= 0.0:
            break
        w = _qr_filter(w_raw, w_scale, xp)
        del w_raw
        if w is None:
            break

        y = centred.matmat(w)
        del w
        y_scale = max(float(xp.linalg.norm(y, axis=0).max()), base_scale * _KRYLOV_DROP_TOL)
        if y_scale <= 0.0:
            break

        # CGS2 block re-orthogonalization against accumulated Krylov basis
        Q_sofar = Q[:, :col]
        y = y - Q_sofar @ (Q_sofar.T @ y)
        y = y - Q_sofar @ (Q_sofar.T @ y)

        col_norms = xp.linalg.norm(y, axis=0)
        keep = xp.flatnonzero(col_norms > _KRYLOV_DROP_TOL * y_scale)
        if int(keep.size) == 0:
            break

        q_cur = _qr_filter(y[:, keep], y_scale, xp)
        del y
        if q_cur is None:
            break

        # Final orthogonal polish against Q_sofar to curb float32 drift in ill-conditioned blocks
        q_cur = q_cur - Q_sofar @ (Q_sofar.T @ q_cur)
        q_cur, r2 = xp.linalg.qr(q_cur, mode="reduced")
        keep2 = xp.flatnonzero(xp.abs(xp.diag(r2)) > 0.5)
        del r2
        if int(keep2.size) == 0:
            break
        q_cur = q_cur[:, keep2]

        take = min(int(q_cur.shape[1]), total_cols - col)
        Q[:, col : col + take] = q_cur[:, :take]
        col += take
        q_prev = q_cur[:, :take]

    return Q[:, :col]


def _power_basis(centred, block, n_power, seed, xp):
    """Standard Halko-Martinsson-Tropp subspace power iteration basis."""
    n_features = centred.shape[1]
    omega = np.random.default_rng(seed).standard_normal(
        (n_features, block)
    ).astype(np.float32)
    q, _ = xp.linalg.qr(centred.matmat(omega), mode="reduced")
    del omega
    for _ in range(n_power):
        z, _ = xp.linalg.qr(centred.rmatmat(q), mode="reduced")
        q, _ = xp.linalg.qr(centred.matmat(z), mode="reduced")
        del z
    return q


def randomized_pca(
    centred,
    n_components,
    oversample=20,
    n_power=10,
    seed=0,
    xp=np,
    total_variance=None,
    *,
    method="krylov",
    max_krylov_bytes=None,
):
    """Randomized PCA of a mean-centred operator.

    Parameters
    ----------
    centred : operator exposing ``shape``, ``matmat``, and ``rmatmat``
    n_components : number of leading PCs to return
    oversample : Gaussian sketch oversampling width ``p`` (default ``20``)
    n_power : number of Krylov / power iterations ``q`` (default ``10``)
    seed : RNG seed for the Gaussian starting block
    xp : array module (``numpy`` or ``cupy``)
    total_variance : optional total centred variance for ``explained_variance_ratio``
    method : ``"krylov"`` (default, Randomized Block Krylov with CGS2
        re-orthogonalization) or ``"power"`` (subspace power iteration)
    max_krylov_bytes : optional byte budget for the Krylov basis and its
        projection; on GPU defaults to 60% of free VRAM. If exceeded, falls
        back to ``method="power"`` with a ``UserWarning``.
    """
    if method not in PCA_METHODS:
        raise ValueError(f"method must be one of {PCA_METHODS}, got {method!r}")
    n_components = int(n_components)
    oversample = int(oversample)
    n_power = int(n_power)
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")
    if oversample < 0:
        raise ValueError(f"oversample must be >= 0, got {oversample}")
    if n_power < 0:
        raise ValueError(f"n_power must be >= 0, got {n_power}")

    n_cells, n_features = centred.shape
    max_rank = int(min(n_cells, n_features))
    block = int(min(n_components + oversample, max_rank))
    started = time.time()

    used_method = method
    if used_method == "krylov":
        total_cols = int(min((n_power + 1) * block, max_rank))
        est_bytes = 4 * (n_cells + 2 * n_features) * total_cols
        limit = _krylov_memory_limit(xp, max_krylov_bytes)
        if limit is not None and est_bytes > limit:
            warnings.warn(
                f"Block Krylov basis ({est_bytes / 1e9:.2f} GB for {total_cols} columns) "
                f"exceeds memory budget ({limit / 1e9:.2f} GB); falling back to method='power'.",
                UserWarning,
                stacklevel=2,
            )
            used_method = "power"

    if used_method == "krylov":
        q = _block_krylov_basis(centred, block, n_power, seed, xp)
    else:
        q = _power_basis(centred, block, n_power, seed, xp)

    basis_cols = int(q.shape[1])
    if basis_cols == 0:
        empty_s = np.zeros((n_cells, 0), dtype=np.float32)
        empty_c = np.zeros((0, n_features), dtype=np.float32)
        empty_v = np.zeros(0, dtype=np.float64)
        return {
            "scores": empty_s,
            "components": empty_c,
            "singular_values": empty_v,
            "sketch_singular_values": empty_v,
            "explained_variance": empty_v,
            "explained_variance_ratio": empty_v if total_variance else None,
            "sketch_rank": 0,
            "block_width": block,
            "method": used_method,
            "n_power_iterations": n_power,
            "seed": int(seed),
            "runtime_s": float(time.time() - started),
        }

    projected = centred.rmatmat(q)                         # (n_features, basis_cols)
    qp, r_small = xp.linalg.qr(projected, mode="reduced")
    del projected
    v_r, singular, u_rt = xp.linalg.svd(r_small, full_matrices=False)
    rank = int(min(n_components, singular.size))
    scores = (q @ u_rt.T[:, :rank]) * singular[:rank][None, :]
    components = (qp @ v_r[:, :rank]).T
    explained = np.asarray(to_host(singular[:rank], xp), np.float64) ** 2 / (n_cells - 1)
    del q, qp, v_r, u_rt, r_small
    return {
        "scores": np.ascontiguousarray(to_host(scores, xp), dtype=np.float32),
        "components": np.ascontiguousarray(to_host(components, xp), dtype=np.float32),
        "singular_values": np.asarray(to_host(singular[:rank], xp), np.float64),
        "sketch_singular_values": np.asarray(to_host(singular, xp), np.float64),
        "explained_variance": explained,
        "explained_variance_ratio": (explained / total_variance
                                     if total_variance else None),
        "sketch_rank": basis_cols,
        "block_width": block,
        "method": used_method,
        "n_power_iterations": n_power,
        "seed": int(seed),
        "runtime_s": float(time.time() - started),
    }


def _centred_unit(matrix):
    values = np.asarray(matrix, dtype=np.float64)
    values = values - values.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(values, axis=0)
    return values / np.where(norms > 0, norms, 1.0)


def subspace_agreement(a, b):
    """Principal-angle summary between two score bases.

    Both the energy statement (mean squared cosine) and the worst-rotated
    direction (smallest canonical correlation) are reported, because a sketch
    can capture 99.9% of the energy while rotating one trailing direction badly.
    """
    qa = np.linalg.qr(_centred_unit(a))[0]
    qb = np.linalg.qr(_centred_unit(b))[0]
    cosines = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0.0, 1.0)
    captured = (qb.T @ qa) ** 2
    return {
        "n": int(cosines.size),
        "mean_squared_cosine": float((cosines ** 2).mean()),
        "min_canonical_correlation": float(cosines.min()),
        "n_below_0.99": int((cosines < 0.99).sum()),
        "n_below_0.90": int((cosines < 0.90).sum()),
        "per_direction_energy_captured": captured.sum(axis=0).tolist(),
        "min_per_direction_energy_captured": float(captured.sum(axis=0).min()),
    }


def score_invariant_metrics(operator, components, scores, xp, *, mean=None):
    """Global Frobenius score invariant and exact per-PC Ritz residuals in one ``matmat``.

    For any Rayleigh-Ritz SVD ``(U, s, V)`` of ``Q^T Z_c``, ``Z_c^T u_j = s_j v_j``
    holds identically, so ``r_j = ||Z_c v_j - s_j u_j||_2 / ||Z_c v_j||_2`` is
    the exact out-of-sketch residual of PC ``j``.
    """
    loadings = np.ascontiguousarray(np.asarray(components, np.float32).T)
    expected = np.asarray(to_host(operator.matmat(loadings), xp), np.float64)
    if mean is not None:
        expected = expected - np.asarray(mean, np.float64) @ np.asarray(
            components, np.float64
        ).T
    got = np.asarray(scores, np.float64)
    diff = got - expected
    frob = float(np.linalg.norm(diff) / max(float(np.linalg.norm(expected)), 1e-30))
    col_exp = np.linalg.norm(expected, axis=0)
    col_err = np.linalg.norm(diff, axis=0)
    per_pc = np.where(col_exp > 1e-30, col_err / np.where(col_exp > 1e-30, col_exp, 1.0), 0.0)
    n_tail = max(1, (per_pc.size + 3) // 4)
    tail_med = float(np.median(per_pc[-n_tail:])) if per_pc.size else 0.0
    return {
        "score_invariant_frobenius_relative_error": frob,
        "ritz_residual_per_pc": per_pc,
        "ritz_residual_max": float(per_pc.max()) if per_pc.size else 0.0,
        "ritz_residual_tail_median": tail_med,
    }


def score_invariant_frobenius(operator, components, mean, scores, xp):
    """``||S - (Z - mean) P^T||_F / ||(Z - mean) P^T||_F`` through the operator.

    For an exact decomposition this is a pure provenance check. For a sketch it
    also carries the sketch's own inexactness, so it is a measured quantity.
    """
    return score_invariant_metrics(
        operator, components, scores, xp, mean=mean
    )["score_invariant_frobenius_relative_error"]


def warn_ritz_residuals(
    metrics, ritz_warn_tol, *, method, n_power, oversample, stacklevel=3
):
    """Emit a ``UserWarning`` when the worst per-PC Ritz residual exceeds ``ritz_warn_tol``."""
    if ritz_warn_tol is not None and metrics["ritz_residual_max"] > float(ritz_warn_tol):
        per_pc = metrics["ritz_residual_per_pc"]
        worst_j = int(np.argmax(per_pc))
        warnings.warn(
            f"PCA sketch may be under-converged: max Ritz residual is "
            f"{metrics['ritz_residual_max']:.3f} at PC {worst_j} "
            f"(tail median {metrics['ritz_residual_tail_median']:.3f}, "
            f"tol={float(ritz_warn_tol):.3f}; method={method!r}, "
            f"n_power={int(n_power)}, oversample={int(oversample)}). "
            "Consider increasing n_power or oversample, or using method='krylov'.",
            UserWarning,
            stacklevel=stacklevel,
        )


def materialize_feature_block(operator, start, stop, xp):
    """One feature block of ``Z`` built the way ``matmat`` defines it."""
    operator._require_bins("materialize_feature_block")
    groups = xp.asarray(operator.bin_index)
    null = operator._residual_null_block(start, stop, xp)[groups]
    observed = operator._weighted_counts_host[:, start:stop].toarray()
    return xp.asarray(observed, dtype=xp.float32) - null


def block_probe_error(operator, xp, n_blocks=4, width=2048, n_probes=8, seed=0):
    """Provenance probe on feature blocks that fit in memory.

    ``Z[:, block] @ R_block`` equals ``operator.matmat(R_full)`` when ``R_full``
    is zero outside the block, so this checks that the matrix handed to the
    decomposition is the matrix the operator defines.
    """
    rng = np.random.default_rng(seed)
    n_features = operator.shape[1]
    width = int(min(width, n_features))
    starts = sorted(rng.choice(max(n_features - width, 1),
                               size=min(n_blocks, max(n_features // width, 1)),
                               replace=False).tolist())
    errors = []
    for start in starts:
        stop = min(start + width, n_features)
        block = materialize_feature_block(operator, start, stop, xp)
        probe = rng.standard_normal((stop - start, n_probes)).astype(np.float32)
        padded = np.zeros((n_features, n_probes), np.float32)
        padded[start:stop] = probe
        reference = np.asarray(to_host(operator.matmat(padded), xp), np.float64)
        got = np.asarray(to_host(block @ xp.asarray(probe), xp), np.float64)
        scale = max(float(np.abs(reference).max()), 1e-30)
        errors.append({"start": int(start), "stop": int(stop),
                       "relative_error": float(np.abs(got - reference).max() / scale)})
        del block
    return errors
