"""Matrix-free Pearson-residual operators backed by sparse count matrices.

Two nulls are provided:

``NBResidualOperator``
    feature-wise negative-binomial null, ``(X - s r) / sqrt(mu + phi mu^2)``,
    for UMI counts;
``BernoulliResidualOperator``
    depth-adjusted Bernoulli null on detections, ``(x - p) / sqrt(p (1 - p))``
    with ``p_ij = 1 - (1 - q_j)^{d_i}``, for accessibility-like data.

Both expose ``matmat`` / ``rmatmat`` / ``column_sumsq`` so a randomized PCA can
run without ever materialising the cells x features matrix.
"""

from __future__ import annotations

import numbers
import warnings

import numpy as np
from scipy import sparse

from ._backend import _backend, to_host

__all__ = ["NBResidualOperator", "BernoulliResidualOperator", "RESIDUALS"]

RESIDUALS = ("pearson", "deviance")
DEFAULT_DEVIANCE_DISPERSION = 0.01


# --------------------------------------------------------------------------
# sparse method-of-moments NB null
# --------------------------------------------------------------------------

def _split_mask(rows, columns, seed, validation_fraction, xp):
    """Stateless entry split, materialized for one feature block only."""
    r = xp.arange(rows, dtype=xp.uint64)[:, None]
    c = xp.asarray(columns, dtype=xp.uint64)[None, :]
    value = (r * xp.uint64(0x9E3779B185EBCA87) + c * xp.uint64(0xC2B2AE3D27D4EB4F)
             + xp.uint64(seed + 1) * xp.uint64(0x165667B19E3779F9))
    value ^= value >> xp.uint64(29)
    threshold = int(validation_fraction * (2**32 - 1))
    return (value & xp.uint64(0xFFFFFFFF)) <= xp.uint64(threshold)


def _blocks(X, block_size):
    Xc = X.tocsc()
    for start in range(0, X.shape[1], block_size):
        stop = min(start + block_size, X.shape[1])
        yield start, stop, Xc[:, start:stop].toarray()


def _as_canonical_csr_f32(counts, *, binarize=False):
    """Return a canonical float32 CSR matrix without mutating caller buffers.

    When ``counts`` is already a canonical float32 CSR matrix with no explicit
    zeros (and all ones when ``binarize=True``), it is returned without
    copying. Otherwise a fresh sanitized copy is built.
    """
    if (
        sparse.isspmatrix_csr(counts)
        and counts.dtype == np.float32
        and counts.has_canonical_format
        and counts.data.size == counts.nnz
        and counts.indices.size == counts.nnz
    ):
        if counts.nnz == 0:
            return counts, False, None
        if binarize:
            d_min = float(counts.data.min())
            d_max = float(counts.data.max())
            if d_min == 1.0 and d_max == 1.0:
                return counts, False, None
        elif bool((counts.data != 0).all()):
            return counts, False, None

    mat = sparse.csr_matrix(counts, dtype=np.float32, copy=True)
    mat.sum_duplicates()
    mat.eliminate_zeros()
    if not binarize:
        return mat, False, None
    raw_row_sums = np.asarray(mat.sum(axis=1)).ravel()
    binarized = bool(mat.nnz and (mat.data > 1).any())
    mat.data = (mat.data > 0).astype(np.float32)
    mat.eliminate_zeros()
    return mat, binarized, raw_row_sums


def _csr_row_chunks(csr, nnz_chunk=1 << 24):
    """Yield row-aligned ``(first_row, last_row, first_nnz, last_nnz)`` spans."""
    if csr.nnz == 0:
        return
    indptr = csr.indptr
    edges = np.unique(np.r_[
        np.searchsorted(indptr, np.arange(0, csr.nnz, nnz_chunk), side="right") - 1,
        csr.shape[0],
    ])
    for first_row, last_row in zip(edges[:-1], edges[1:]):
        first, last = int(indptr[first_row]), int(indptr[last_row])
        if last > first:
            yield int(first_row), int(last_row), first, last


def _null_parameters(X, size_factors, *, seed=None, validation_fraction=0.0,
                     block_size=512, nnz_chunk=1 << 24):
    """Sparse method-of-moments null without a cells-by-features allocation."""
    s = np.asarray(size_factors, dtype=np.float64)
    if seed is None or validation_fraction == 0:
        csr = X if sparse.isspmatrix_csr(X) else X.tocsr()
        if not csr.has_canonical_format:
            csr = csr.copy() if csr is X else csr
            csr.sum_duplicates()
        n_features = csr.shape[1]
        sums = np.zeros(n_features, dtype=np.float64)
        x2 = np.zeros(n_features, dtype=np.float64)
        sx = np.zeros(n_features, dtype=np.float64)
        for first_row, last_row, first, last in _csr_row_chunks(csr, nnz_chunk):
            cols = csr.indices[first:last]
            vals = csr.data[first:last].astype(np.float64)
            row_s = np.repeat(
                s[first_row:last_row],
                np.diff(csr.indptr[first_row:last_row + 1]),
            )
            sums += np.bincount(cols, weights=vals, minlength=n_features)
            x2 += np.bincount(cols, weights=vals * vals, minlength=n_features)
            sx += np.bincount(cols, weights=vals * row_s, minlength=n_features)
        denominator_s = np.full(n_features, s.sum())
        sum_s2 = np.full(n_features, np.square(s).sum())
    else:
        sums = np.empty(X.shape[1]); denominator_s = np.empty(X.shape[1])
        x2 = np.empty(X.shape[1]); sx = np.empty(X.shape[1])
        sum_s2 = np.empty(X.shape[1])
        for start, stop, xb in _blocks(X, block_size):
            train = ~_split_mask(X.shape[0], np.arange(start, stop), seed,
                                validation_fraction, np)
            observed = xb * train
            sums[start:stop] = observed.sum(axis=0)
            denominator_s[start:stop] = (train * s[:, None]).sum(axis=0)
            x2[start:stop] = (np.square(xb) * train).sum(axis=0)
            sx[start:stop] = (observed * s[:, None]).sum(axis=0)
            sum_s2[start:stop] = (train * np.square(s)[:, None]).sum(axis=0)
    rate = np.maximum(sums / np.maximum(denominator_s, 1e-12), 1e-10)
    # sum_i mask*((x_i-s_i*r)^2-s_i*r), from blockwise sufficient statistics.
    numerator = x2 - 2 * rate * sx + rate**2 * sum_s2 - rate * denominator_s
    denominator = rate**2 * sum_s2
    phi = np.clip(numerator / np.maximum(denominator, 1e-12), 1e-4, 1e3)
    return np.log(rate), phi


# --------------------------------------------------------------------------
# operators
# --------------------------------------------------------------------------

def _warn_wide_feature_ratio(shape, stacklevel=3):
    if shape[1] > 2 * shape[0]:
        warnings.warn(
            f"n_features/n_cells = {shape[1] / shape[0]:.1f}. "
            "Empirically, program-count selection degrades above ~2 and "
            "fails around ~10 on planted-truth simulations, so the returned "
            "program count may be unreliable in this regime. This is an "
            "empirical regime warning, not a validity boundary.",
            RuntimeWarning, stacklevel=stacklevel,
        )


def _positive_int(value, name):
    """Coerce ``value`` to a positive int, rejecting bools and non-integral input.

    ``True`` is an ``int`` in Python, and a silently accepted ``block_size=True``
    would block over one feature at a time for the life of the operator, so it
    is rejected rather than coerced.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        coerced = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from None
    if coerced != value or coerced <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return coerced


def _validate_depth_bins(value):
    """``None`` for the exact blockwise mode, else a positive bin count."""
    return None if value is None else _positive_int(value, "depth_bins")


def _baseline_only(X, size_factors):
    """Sparse log-rate baseline ``log(sum_i x_ij / sum_i s_i)`` without MoM dispersion."""
    s = np.asarray(size_factors, dtype=np.float64)
    sums = np.asarray(X.sum(axis=0)).ravel()
    rate = np.maximum(sums / np.maximum(float(s.sum()), 1e-12), 1e-10)
    return np.log(rate)


def _validate_residual(value):
    if value not in RESIDUALS:
        raise ValueError(f"residual must be one of {RESIDUALS}, got {value!r}")
    return value


def _log1p_over_x(t, xp):
    """Evaluate ``log(1 + t) / t`` accurately down to ``t = 0`` (including ``t = 0``)."""
    small = xp.abs(t) <= 1e-5
    safe_t = xp.where(small, 1.0, t)
    exact = xp.log1p(xp.where(small, 0.0, t)) / safe_t
    series = 1.0 - t * (0.5 - t * (1.0 / 3.0 - 0.25 * t))
    return xp.where(small, series, exact)


def _nb_deviance_null(mean, phi, xp):
    """``-Z_dev`` at a zero count: ``sqrt((2 / phi) * log(1 + phi * mean))`` (exact at 0)."""
    mean64 = xp.asarray(mean, dtype=xp.float64)
    phi64 = xp.asarray(phi, dtype=xp.float64)
    d0 = 2.0 * mean64 * _log1p_over_x(phi64 * mean64, xp)
    return xp.sqrt(xp.maximum(d0, 0.0))


def _nb_deviance_residual(counts, mean, phi, xp):
    """Signed NB deviance residual, smoothly reducing to Poisson deviance at ``phi = 0``."""
    x = xp.asarray(counts, dtype=xp.float64)
    mu = xp.maximum(xp.asarray(mean, dtype=xp.float64), 1e-12)
    phi64 = xp.asarray(phi, dtype=xp.float64)
    denom = 1.0 + phi64 * mu
    diff = x - mu
    t = phi64 * diff / denom
    log_ratio = xp.log1p(t)
    pos = x > 0
    x_safe = xp.where(pos, x, 1.0)
    term_x = xp.where(pos, x * (xp.log(x_safe / mu) - log_ratio), 0.0)
    term_invphi = (diff / denom) * _log1p_over_x(t, xp)
    d = 2.0 * (term_x - term_invphi)
    return xp.sign(diff) * xp.sqrt(xp.maximum(d, 0.0))


def _bernoulli_deviance_null(p, xp):
    """``-Z_dev`` at a zero detection: ``sqrt(-2 * log(1 - p))``."""
    usable = p * (1.0 - p) > 0
    safe_p = xp.where(usable, p, 0.0)
    return xp.where(usable, xp.sqrt(xp.maximum(-2.0 * xp.log1p(-safe_p), 0.0)), 0.0)


def _bernoulli_deviance_pos(p, xp):
    """``+Z_dev`` at a positive detection: ``sqrt(-2 * log(p))``."""
    usable = p * (1.0 - p) > 0
    safe_p = xp.where(usable, p, 1.0)
    return xp.where(usable, xp.sqrt(xp.maximum(-2.0 * xp.log(safe_p), 0.0)), 0.0)


def _validate_clip(value, n_cells=None):
    """``None`` (no clipping), ``"auto"``, or a positive, finite bound on ``|Z|``.

    ``"auto"`` resolves to ``clip(sqrt(n_cells / 12), 10.0, 50.0)`` — matching
    the active-cell MoM-NB residual scale ``sqrt(N / m_min)`` for a minimum
    population of ~12 cells while flooring at 10 and capping at 50 for large
    atlases.
    """
    if value is None:
        return None
    if isinstance(value, str) and value == "auto":
        if n_cells is None or n_cells <= 0:
            raise ValueError("clip='auto' requires n_cells > 0")
        return float(np.clip(np.sqrt(float(n_cells) / 12.0), 10.0, 50.0))
    # Real scalars only: other strings, bools (np.bool_ is not a bool subclass)
    # or arrays are caller mistakes, not bounds.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"clip must be a positive number, 'auto', or None, got {value!r}")
    coerced = float(value)
    if not np.isfinite(coerced) or coerced <= 0:
        raise ValueError(f"clip must be a positive number, 'auto', or None, got {value!r}")
    return coerced


def _equal_count_bins(values, n_bins):
    """Equal-count bins over ``values``, returned as a per-cell bin index."""
    n_cells = values.shape[0]
    order = np.argsort(values, kind="stable")
    bin_index = np.empty(n_cells, dtype=np.int32)
    bin_index[order] = np.minimum(
        np.arange(n_cells) * n_bins // n_cells, n_bins - 1
    )
    return bin_index


def _validate_bin_assignment(assignment, n_cells):
    """Check an externally supplied ``(bin_index, bin_size_factors)`` pair.

    Exists so a fit on a *subset of the cells* can keep the depth-binned null of
    the full data. Re-deriving equal-count bins inside the subset moves every
    bin boundary, which perturbs ``Z`` by the per-bin step in ``log s``; passing
    the parent's assignment instead makes the subset's residual matrix exactly
    the parent's rows. Empty bins are allowed and cost nothing: ``bin_counts``
    is zero there and every bin-indexed contraction skips them.
    """
    bin_index, bin_size_factors = assignment
    bin_index = np.asarray(bin_index, dtype=np.int32)
    bin_size_factors = np.asarray(bin_size_factors, dtype=np.float64)
    if bin_index.shape != (n_cells,):
        raise ValueError("bin_assignment[0] must contain one bin per cell; got "
                         f"{bin_index.shape} for {n_cells} cells")
    if bin_size_factors.ndim != 1 or bin_size_factors.size == 0:
        raise ValueError("bin_assignment[1] must be a non-empty 1-D array of "
                         "per-bin size factors")
    if bin_index.size and (bin_index.min() < 0
                           or bin_index.max() >= bin_size_factors.size):
        raise ValueError("bin_assignment[0] indexes outside "
                         f"bin_assignment[1] ({bin_size_factors.size} bins)")
    if not np.all(bin_size_factors > 0):
        raise ValueError("bin_assignment[1] must be positive")
    return bin_index, bin_size_factors


class _ImplicitResidualOperator:
    """Matrix-free algebra shared by the feature-wise residual operators.

    A subclass supplies a sparse observation matrix and seven hooks; every
    product below is written once in terms of them:

    ``_residual_block``
        the exact residual for one feature block, from densified observations;
    ``_residual_null_block``
        the dense part of ``Z`` over depth bins -- that is, ``-Z`` at a zero
        observation;
    ``_residual_null_at``
        the same dense part, evaluated at given ``(bin, feature)`` pairs, so a
        pass over the nonzeros never has to slice a feature block;
    ``weight_block``
        the Fisher weight ``w`` of the null, over depth bins;
    ``_root_weight_block``
        ``sqrt(w)``;
    ``_root_weighted_null_block``
        the dense part of ``sqrt(w) * Z`` over depth bins;
    ``_host_residual_null_block``
        the dense null evaluated on the host, for the clip validation only.

    The three null-side hooks are kept separate on purpose. Which of them
    coincide is a property of the null model, not of this algebra:

    ===========  =====================  ==============  ======================
    null         residual null          Fisher weight   root-weighted null
    ===========  =====================  ==============  ======================
    NB           ``sqrt(w)``            ``w``           ``w``
    Bernoulli    ``sqrt(p/(1-p))``      ``p(1-p)``      ``p``
    ===========  =====================  ==============  ======================

    For the NB null the first and third columns collapse onto ``sqrt(w)`` and
    ``w``; for the Bernoulli null neither collapse holds, so reusing an NB
    identity would silently fit the wrong model.

    Clipping
    --------
    With ``clip=c`` the operator is ``clip(Z, -c, c)`` instead of ``Z``. In
    the depth-binned mode a zero observation has residual ``-null``, so as
    long as every ``null`` is below ``c`` only stored nonzeros can exceed the
    bound. The clip is then folded into the cached nonzeros once: each
    observed value ``v`` (with ``Z = v - null`` there) becomes
    ``clip(v - null) + null``, and every product, ``column_sumsq``,
    ``dense_binned`` and the root-weighted products see the clipped matrix
    with no extra work per iteration. The root-weighted products then carry
    ``sqrt(w) * clip(Z)``, so a weighted fit on a clipped operator is a
    winsorized fit. Only bins that hold cells are checked. If a zero
    observation's residual exceeds ``c`` there, construction fails: clipping
    the dense null as well is possible but not implemented (it would separate
    the NB residual null from ``sqrt(w)``), and it matters mainly for
    near-ubiquitous Bernoulli features. In the exact blockwise mode each
    densified block is clipped as a whole, and ``n_clipped`` is ``None``
    (not counted).
    """

    #: set by the subclass: sparse CSR observations, cells x features
    _observations = None
    _observations_csc = None
    _weighted_counts = None
    _root_weighted_counts = None
    _root_weighted_counts_host_cache = None
    #: bound on ``|Z|``, or ``None``; set by the subclass from its ``clip`` argument
    clip = None
    #: stored nonzeros whose residual the clip changed; ``None`` in the exact
    #: blockwise mode, where entries are clipped per product and not counted
    n_clipped = 0

    #: chunk size (in stored nonzeros) for binned residual construction
    nnz_chunk = 1 << 24

    def _validate_clip_zero_null(self):
        """Reject a clip bound that zero-observation residuals already exceed."""
        if self.clip is None:
            return
        by_feature = self._residual_null_max_by_feature()
        offending = np.flatnonzero(by_feature > self.clip)
        if offending.size:
            worst = offending[np.argsort(-by_feature[offending], kind="stable")][:5]
            listed = ", ".join(f"{j} ({by_feature[j]:.3g})" for j in worst)
            raise ValueError(
                f"zero-observation residuals exceed clip {self.clip:g} in "
                f"{offending.size} feature(s), worst: {listed}. Only observed entries "
                "can be clipped in the depth-binned mode; raise clip, drop those "
                "features, or use the exact blockwise mode (depth_bins=None).")

    def _clip_chunk(self, observed, null, null_f32, xp):
        """Apply ``self.clip`` to one chunk of observed nonzeros on ``xp``."""
        represented = (observed.astype(xp.float32) - null_f32).astype(xp.float64)
        changed = xp.abs(represented) > self.clip
        n_changed = int(xp.count_nonzero(changed))
        if n_changed == 0:
            return observed, 0
        clipped = xp.where(
            changed, xp.clip(observed - null, -self.clip, self.clip) + null, observed
        )
        return clipped, n_changed

    def _residual_null_max_by_feature(self):
        """Per feature, the largest ``-Z`` at a zero observation over the bins
        that hold cells. Blockwise, so no bins x features temporary."""
        out = np.zeros(self.shape[1], dtype=np.float64)
        active = np.asarray(self.bin_counts) > 0
        if not active.any():
            return out
        for start, stop in self._null_feature_blocks():
            out[start:stop] = self._host_residual_null_block(start, stop)[active].max(axis=0)
        return out

    def _host_residual_null_block(self, start, stop):
        """``_residual_null_block`` evaluated on the host, without touching any
        device cache."""
        raise NotImplementedError

    def _max_residual_null(self):
        """Largest ``-Z`` at a zero observation over populated bins and features."""
        by_feature = self._residual_null_max_by_feature()
        return float(by_feature.max()) if by_feature.size else 0.0

    def _clipped_block(self, block, xp):
        """A densified residual block, clipped when ``clip`` is set."""
        if self.clip is None:
            return block
        return xp.clip(block, -self.clip, self.clip)

    def _iter_csr_chunks(self, csr, xp, *, with_rows=False, with_bins=True, nnz_chunk=None):
        """Yield ``(first, last, rows, bins, cols)`` on ``xp`` for row-aligned CSR chunks."""
        chunk = self.nnz_chunk if nnz_chunk is None else nnz_chunk
        row_dtype = np.int32 if self.shape[0] <= np.iinfo(np.int32).max else np.int64
        bin_idx_dev = (
            xp.asarray(self.bin_index, dtype=xp.int32) if (with_rows and with_bins) else None
        )
        for first_row, last_row, first, last in _csr_row_chunks(csr, chunk):
            counts = np.diff(csr.indptr[first_row:last_row + 1])
            if with_rows:
                rows = xp.asarray(
                    np.repeat(np.arange(first_row, last_row, dtype=row_dtype), counts)
                )
                bins = bin_idx_dev[rows] if with_bins else None
            else:
                rows = None
                bins = (
                    xp.asarray(np.repeat(self.bin_index[first_row:last_row], counts))
                    if with_bins else None
                )
            cols = xp.asarray(csr.indices[first:last])
            yield first, last, rows, bins, cols

    def _cache_weighted_observations(self, csr, weighted_data):
        """Store the observed nonzeros of ``Z`` sharing ``csr``'s index buffers.

        ``_root_weighted_counts_host`` is built lazily on first access so
        ``pp.residual_null`` and ``tl.pca``/``tl.joint_pca`` never pay for it.
        """
        self._weighted_counts_host = sparse.csr_matrix(
            (np.asarray(weighted_data, dtype=np.float32), csr.indices, csr.indptr),
            shape=self.shape,
            copy=False,
        )
        self._weighted_counts_host.has_canonical_format = True
        self._root_weighted_counts_host_cache = None
        self._weighted_counts = None
        self._root_weighted_counts = None

    @property
    def _root_weighted_counts_host(self):
        if self._root_weighted_counts_host_cache is None:
            w = self._weighted_counts_host
            root_data = self._build_root_weighted_data()
            cache = sparse.csr_matrix(
                (root_data, w.indices, w.indptr),
                shape=self.shape,
                copy=False,
            )
            cache.has_canonical_format = True
            self._root_weighted_counts_host_cache = cache
        return self._root_weighted_counts_host_cache

    def _build_root_weighted_data(self):
        raise NotImplementedError

    # -- hooks ---------------------------------------------------------------

    def _residual_block(self, start, stop, observations, xp):
        raise NotImplementedError

    def _residual_null_block(self, start, stop, xp):
        raise NotImplementedError

    def _residual_null_at(self, bins, columns, xp):
        raise NotImplementedError

    def weight_block(self, start, stop, xp):
        raise NotImplementedError

    def _root_weight_block(self, start, stop, xp):
        raise NotImplementedError

    def _root_weighted_null_block(self, start, stop, xp):
        raise NotImplementedError

    # -- shared machinery ----------------------------------------------------

    def _require_bins(self, what):
        if self.depth_bins is None:
            raise ValueError(
                f"{what} needs the depth-binned representation: the design "
                "weight varies with cell depth, and the binning is what keeps "
                "it matrix-free. Construct the operator with depth_bins set."
            )

    def _device_weighted_counts(self, xp):
        if self._weighted_counts is None:
            if self.device in ("gpu", "cuda"):
                from cupyx.scipy import sparse as cupy_sparse
                self._weighted_counts = cupy_sparse.csr_matrix(self._weighted_counts_host)
            else:
                self._weighted_counts = self._weighted_counts_host
        return self._weighted_counts

    def _device_root_weighted_counts(self, xp):
        if self._root_weighted_counts is None:
            if self.device in ("gpu", "cuda"):
                from cupyx.scipy import sparse as cupy_sparse
                self._root_weighted_counts = cupy_sparse.csr_matrix(
                    self._root_weighted_counts_host
                )
            else:
                self._root_weighted_counts = self._root_weighted_counts_host
        return self._root_weighted_counts

    def _bin_aggregate(self, left, xp):
        """Sum the rows of ``left`` within each depth bin."""
        out = xp.zeros((self.n_bins, left.shape[1]), dtype=xp.float32)
        xp.add.at(out, xp.asarray(self.bin_index), left)
        return out

    def _to_numpy(self, array):
        xp, _ = _backend(self.device)
        return xp.asnumpy(array) if self.device in ("gpu", "cuda") else np.asarray(array)

    def _blocks(self):
        if self._observations_csc is None:
            obs = self._observations
            self._observations_csc = obs if sparse.isspmatrix_csc(obs) else obs.tocsc()
        obs = self._observations_csc
        for start in range(0, self.shape[1], self.block_size):
            stop = min(start + self.block_size, self.shape[1])
            yield start, stop, obs[:, start:stop].toarray()

    def _feature_blocks(self):
        for start in range(0, self.shape[1], self.block_size):
            yield start, min(start + self.block_size, self.shape[1])

    #: elements (bins x features) of one block of a dense null term
    null_block_elements = 1 << 22

    def _null_feature_blocks(self):
        """Feature spans for the dense null terms over depth bins.

        ``block_size`` bounds a cells x features densification, which these
        terms never make: their blocks are bins x features. Spans of
        ``block_size`` features are launch-bound on a GPU, so they are sized
        by ``null_block_elements`` instead.
        """
        width = max(self.block_size, self.null_block_elements // self.n_bins)
        for start in range(0, self.shape[1], width):
            yield start, min(start + width, self.shape[1])

    def root_weighted_rmatmat(self, left):
        """Return ``(sqrt(w) * Z).T @ left`` without constructing either matrix.

        The observed term rides on the precomputed nonzeros and the dense null
        term collapses onto the depth bins exactly as it does for ``Z`` itself.
        """
        self._require_bins("root_weighted_rmatmat")
        xp, _ = _backend(self.device)
        left = xp.asarray(left, dtype=xp.float32)
        if left.ndim != 2 or left.shape[0] != self.shape[0]:
            raise ValueError("left must have shape (n_cells, rank)")
        out = self._device_root_weighted_counts(xp).T @ left
        aggregate = self._bin_aggregate(left, xp)
        for start, stop in self._null_feature_blocks():
            out[start:stop] -= self._root_weighted_null_block(start, stop, xp).T @ aggregate
        return out

    def root_weighted_matmat(self, right):
        """Return ``(sqrt(w) * Z) @ right`` without constructing either matrix."""
        self._require_bins("root_weighted_matmat")
        xp, _ = _backend(self.device)
        right = xp.asarray(right, dtype=xp.float32)
        if right.ndim != 2 or right.shape[0] != self.shape[1]:
            raise ValueError("right must have shape (n_features, rank)")
        out = self._device_root_weighted_counts(xp) @ right
        null_by_bin = xp.zeros((self.n_bins, right.shape[1]), dtype=xp.float32)
        for start, stop in self._null_feature_blocks():
            null_by_bin += self._root_weighted_null_block(start, stop, xp) @ right[start:stop]
        return out - null_by_bin[xp.asarray(self.bin_index)]

    def dense_binned(self):
        """``(Z, sqrt(w))`` as dense arrays. Tests and small references only."""
        self._require_bins("dense_binned")
        xp, _ = _backend(self.device)
        root_weight = xp.empty(self.shape, dtype=xp.float32)
        residual_null = xp.empty(self.shape, dtype=xp.float32)
        groups = xp.asarray(self.bin_index)
        for start, stop in self._feature_blocks():
            root_weight[:, start:stop] = self._root_weight_block(start, stop, xp)[groups]
            residual_null[:, start:stop] = self._residual_null_block(start, stop, xp)[groups]
        observed = self._device_weighted_counts(xp)
        residual = xp.asarray(observed.toarray(), dtype=xp.float32) - residual_null
        return self._to_numpy(residual), self._to_numpy(root_weight)

    def matmat(self, right):
        """Return ``Z @ right`` without constructing ``Z``."""
        xp, _ = _backend(self.device)
        right = xp.asarray(right, dtype=xp.float32)
        if right.ndim != 2 or right.shape[0] != self.shape[1]:
            raise ValueError("right must have shape (n_features, rank)")
        if self.depth_bins is not None:
            out = self._device_weighted_counts(xp) @ right
            null_by_bin = xp.zeros((self.n_bins, right.shape[1]), dtype=xp.float32)
            for start, stop in self._null_feature_blocks():
                null_by_bin += self._residual_null_block(start, stop, xp) @ right[start:stop]
            return out - null_by_bin[xp.asarray(self.bin_index)]
        out = xp.zeros((self.shape[0], right.shape[1]), dtype=xp.float32)
        for start, stop, observations in self._blocks():
            residual = self._clipped_block(
                self._residual_block(start, stop, observations, xp), xp)
            out += residual @ right[start:stop]
        return out

    def rmatmat(self, left):
        """Return ``Z.T @ left`` without constructing ``Z``."""
        xp, _ = _backend(self.device)
        left = xp.asarray(left, dtype=xp.float32)
        if left.ndim != 2 or left.shape[0] != self.shape[0]:
            raise ValueError("left must have shape (n_cells, rank)")
        if self.depth_bins is not None:
            out = self._device_weighted_counts(xp).T @ left
            aggregate = self._bin_aggregate(left, xp)
            for start, stop in self._null_feature_blocks():
                out[start:stop] -= self._residual_null_block(start, stop, xp).T @ aggregate
            return out
        out = xp.empty((self.shape[1], left.shape[1]), dtype=xp.float32)
        for start, stop, observations in self._blocks():
            residual = self._clipped_block(
                self._residual_block(start, stop, observations, xp), xp)
            out[start:stop] = residual.T @ left
        return out

    def column_sumsq(self, nnz_chunk=None):
        """Return ``sum_i Z_ij**2`` with one feature block of work memory."""
        xp, _ = _backend(self.device)
        if self.depth_bins is not None:
            # With v the observed nonzeros and n the null over depth bins,
            # sum_i Z_ij^2 = sum_b n_b null_bj^2 + sum_nnz (v^2 - 2 v null).
            # The dense term needs no observations; the sparse one is a single
            # pass over the cached CSR nonzeros, so no column is ever sliced.
            chunk = self.nnz_chunk if nnz_chunk is None else nnz_chunk
            out = xp.empty(self.shape[1], dtype=xp.float64)
            bin_counts = xp.asarray(self.bin_counts)[:, None]
            for start, stop in self._null_feature_blocks():
                null = self._residual_null_block(start, stop, xp)
                out[start:stop] = (bin_counts * null**2).sum(axis=0)
            weighted = self._device_weighted_counts(xp)
            groups = xp.asarray(self.bin_index)
            for first_row, last_row, first, last in _csr_row_chunks(
                self._weighted_counts_host, nnz_chunk=chunk
            ):
                if xp is np:
                    bins = np.repeat(
                        self.bin_index[first_row:last_row],
                        np.diff(self._weighted_counts_host.indptr[first_row:last_row + 1]),
                    )
                else:
                    # cupy.repeat takes no per-element counts
                    rows = xp.searchsorted(
                        weighted.indptr, xp.arange(first, last), side="right"
                    ) - 1
                    bins = groups[rows]
                columns = weighted.indices[first:last]
                values = weighted.data[first:last]
                null = self._residual_null_at(bins, columns, xp)
                out += xp.bincount(columns, weights=values**2 - 2 * values * null,
                                   minlength=self.shape[1])
            return out.astype(xp.float32)
        out = xp.empty(self.shape[1], dtype=xp.float32)
        for start, stop, observations in self._blocks():
            residual = self._clipped_block(
                self._residual_block(start, stop, observations, xp), xp)
            out[start:stop] = xp.square(residual).sum(axis=0)
        return out

    def toarray(self):
        """Materialize for tests and small reference benchmarks only."""
        xp, _ = _backend(self.device)
        out = xp.empty(self.shape, dtype=xp.float32)
        for start, stop, observations in self._blocks():
            out[:, start:stop] = self._clipped_block(
                self._residual_block(start, stop, observations, xp), xp)
        return self._to_numpy(out)


class NBResidualOperator(_ImplicitResidualOperator):
    """Matrix-free Pearson or deviance residuals under a feature-wise NB null model.

    With ``residual="pearson"`` (default), the conceptual matrix is
    ``(X - s * rate) / sqrt(mu + phi * mu**2)``. With ``residual="deviance"``,
    it is the signed NB deviance residual (reducing smoothly to Poisson
    deviance at ``phi = 0``), which compresses rare-gene single-cell spikes as
    ``O(sqrt(x * log(x / mu)))`` without needing a hard clip.

    Counts stay sparse on the host and only one feature block is densified on
    the selected compute device. Canonical ``float32`` CSR inputs with no
    explicit zeros are held by reference and share their index buffers with the
    binned caches; do not mutate ``counts`` in place while the operator lives.

    ``dispersion`` controls the NB overdispersion ``phi`` when ``baseline`` is
    not supplied: ``"mom"`` fits per-feature method-of-moments dispersion (the
    default for Pearson residuals), while a non-negative float fixes a uniform
    dispersion across features (``0.01``, i.e. ``theta = 100``, is the default
    for deviance residuals so program variance is not absorbed into ``phi``;
    ``0.0`` gives exact Poisson deviance).

    ``clip`` bounds the residual at ``+-clip`` (``None``: no clipping). The
    null parameters are fitted on the raw counts either way.
    """

    def __init__(self, counts, size_factors=None, *, block_size=512,
                 depth_bins=256, device="gpu", baseline=None, dispersion=None,
                 bin_assignment=None, clip=None, residual="pearson"):
        self.counts, _, _ = _as_canonical_csr_f32(counts, binarize=False)
        self._observations = self.counts
        self.shape = self.counts.shape
        _warn_wide_feature_ratio(self.shape)
        depth = np.asarray(self.counts.sum(axis=1)).ravel().astype(np.float64)
        self.size_factors = (depth / depth.mean() if size_factors is None
                             else np.asarray(size_factors, dtype=np.float64))
        if self.size_factors.shape != (self.shape[0],):
            raise ValueError("size_factors must contain one value per cell")
        # validate the cheap arguments before the null fit
        self.block_size = _positive_int(block_size, "block_size")
        self.depth_bins = _validate_depth_bins(depth_bins)
        self.clip = _validate_clip(clip, self.shape[0])
        self.residual = _validate_residual(residual)
        if baseline is None:
            if dispersion is None:
                dispersion = "mom" if self.residual == "pearson" else DEFAULT_DEVIANCE_DISPERSION
            if isinstance(dispersion, str) and dispersion == "mom":
                self.baseline, self.dispersion = _null_parameters(
                    self.counts, self.size_factors
                )
            elif isinstance(dispersion, numbers.Real) and not isinstance(
                dispersion, (bool, np.bool_)
            ):
                phi_scalar = float(dispersion)
                if not np.isfinite(phi_scalar) or phi_scalar < 0:
                    raise ValueError(
                        f"dispersion must be finite and non-negative, got {dispersion!r}"
                    )
                self.baseline = _baseline_only(self.counts, self.size_factors)
                self.dispersion = np.full(self.shape[1], phi_scalar, dtype=np.float64)
            else:
                raise ValueError(
                    "supply baseline and dispersion together, or pass dispersion=None, "
                    "'mom', or a non-negative scalar"
                )
        else:
            if dispersion is None or (isinstance(dispersion, str) and dispersion == "mom"):
                raise ValueError("supply baseline and dispersion together, or neither")
            self.baseline = np.asarray(baseline, dtype=np.float64)
            self.dispersion = (
                np.full(self.shape[1], float(dispersion), dtype=np.float64)
                if isinstance(dispersion, numbers.Real)
                and not isinstance(dispersion, (bool, np.bool_))
                else np.asarray(dispersion, dtype=np.float64)
            )
            if self.baseline.shape != (self.shape[1],) or self.dispersion.shape != (self.shape[1],):
                raise ValueError("baseline and dispersion need one value per feature")
            if not np.all(np.isfinite(self.dispersion)) or np.any(self.dispersion < 0):
                raise ValueError("dispersion must be finite and non-negative")
        self.rate = np.exp(self.baseline)
        self.effect_link = "log"
        self.device = device
        if self.depth_bins is not None:
            self._prepare_binned_null(self.depth_bins, bin_assignment)
        elif bin_assignment is not None:
            raise ValueError("bin_assignment needs depth_bins; the exact "
                             "blockwise mode has no bins to assign")
        elif self.clip is not None:
            self.n_clipped = None

    @property
    def n_bins(self):
        return len(self.bin_size_factors)

    def _prepare_binned_null(self, n_bins, assignment=None):
        """Cache sparse observed terms and a compact depth-binned null model.

        ``assignment`` overrides the equal-count binning with a supplied
        ``(bin_index, bin_size_factors)`` pair -- see
        :func:`_validate_bin_assignment` for why a cell subset wants its
        parent's bins rather than its own.
        """
        if assignment is None:
            log_s = np.log(self.size_factors)
            n_actual = min(n_bins, self.shape[0])
            self.bin_index = _equal_count_bins(log_s, n_actual)
            self.bin_size_factors = np.asarray(
                [np.exp(log_s[self.bin_index == group].mean())
                 for group in range(n_actual)]
            )
        else:
            self.bin_index, self.bin_size_factors = _validate_bin_assignment(
                assignment, self.shape[0])
            n_actual = self.bin_size_factors.size
        self.bin_counts = np.bincount(self.bin_index, minlength=n_actual).astype(np.float32)

        self._validate_clip_zero_null()
        self.n_clipped = 0
        csr = self._observations
        weighted_data = np.empty(csr.nnz, dtype=np.float32)
        xp, _ = _backend(self.device)
        need_bins = self.residual != "pearson" or self.clip is not None
        sf_dev = xp.asarray(self.size_factors, dtype=xp.float64)
        rate_dev = xp.asarray(self.rate, dtype=xp.float64)
        phi_dev = xp.asarray(self.dispersion, dtype=xp.float64)
        if need_bins:
            bin_sf_dev = xp.asarray(self.bin_size_factors, dtype=xp.float64)
        if self.clip is not None and self.residual == "pearson":
            bin_sf_f32 = xp.asarray(self.bin_size_factors, dtype=xp.float32)
            rate_f32 = xp.asarray(self.rate, dtype=xp.float32)
            phi_f32 = xp.asarray(self.dispersion, dtype=xp.float32)
        for first, last, rows, bins, cols in self._iter_csr_chunks(
            csr, xp, with_rows=True, with_bins=need_bins
        ):
            vals = xp.asarray(csr.data[first:last]).astype(xp.float64)
            mean = sf_dev[rows] * rate_dev[cols]
            phi = phi_dev[cols]
            if self.residual == "pearson":
                inv_sd = 1.0 / xp.sqrt(xp.maximum(mean + phi * mean**2, 1e-8))
                chunk = vals * inv_sd
                if self.clip is not None:
                    bin_mean = bin_sf_dev[bins] * rate_dev[cols]
                    null_at_nz = xp.sqrt(bin_mean / xp.maximum(1.0 + phi * bin_mean, 1e-8))
                    m32 = bin_sf_f32[bins] * rate_f32[cols]
                    null_f32 = xp.sqrt(
                        m32 / xp.maximum(1 + phi_f32[cols] * m32, 1e-8)
                    ).astype(xp.float32)
            else:
                bin_mean = bin_sf_dev[bins] * rate_dev[cols]
                null_at_nz = _nb_deviance_null(bin_mean, phi, xp)
                chunk = _nb_deviance_residual(vals, mean, phi, xp) + null_at_nz
                if self.clip is not None:
                    null_f32 = null_at_nz.astype(xp.float32)
            if self.clip is not None:
                chunk, n_ch = self._clip_chunk(chunk, null_at_nz, null_f32, xp)
                self.n_clipped += n_ch
            weighted_data[first:last] = to_host(chunk.astype(xp.float32), xp)
        self._cache_weighted_observations(csr, weighted_data)

    def _build_root_weighted_data(self):
        w = self._weighted_counts_host
        root_data = np.empty(w.nnz, dtype=np.float32)
        xp, _ = _backend(self.device)
        rate_dev = xp.asarray(self.rate, dtype=xp.float64)
        phi_dev = xp.asarray(self.dispersion, dtype=xp.float64)
        bin_sf_dev = xp.asarray(self.bin_size_factors, dtype=xp.float64)
        for first, last, _, bins, cols in self._iter_csr_chunks(w, xp):
            vals = xp.asarray(w.data[first:last]).astype(xp.float64)
            bin_mean = bin_sf_dev[bins] * rate_dev[cols]
            rw = xp.sqrt(bin_mean / xp.maximum(1.0 + phi_dev[cols] * bin_mean, 1e-8))
            root_data[first:last] = to_host((vals * rw).astype(xp.float32), xp)
        return root_data

    def _host_residual_null_block(self, start, stop):
        return self._residual_null_block(start, stop, np)

    def _root_weight_block(self, start, stop, xp):
        """Fisher root-weight ``sqrt(w) = sqrt(m / (1 + phi * m))`` over depth bins."""
        s = xp.asarray(self.bin_size_factors, dtype=xp.float32)[:, None]
        rate = xp.asarray(self.rate[start:stop], dtype=xp.float32)[None, :]
        phi = xp.asarray(self.dispersion[start:stop], dtype=xp.float32)[None, :]
        mean = s * rate
        return xp.sqrt(mean / xp.maximum(1 + phi * mean, 1e-8))

    def _residual_null_block(self, start, stop, xp):
        """``-Z`` at a zero count over depth bins."""
        if self.residual == "pearson":
            return self._root_weight_block(start, stop, xp)
        s = xp.asarray(self.bin_size_factors, dtype=xp.float64)[:, None]
        rate = xp.asarray(self.rate[start:stop], dtype=xp.float64)[None, :]
        phi = xp.asarray(self.dispersion[start:stop], dtype=xp.float64)[None, :]
        return _nb_deviance_null(s * rate, phi, xp).astype(xp.float32)

    def _residual_null_at(self, bins, columns, xp):
        """:meth:`_residual_null_block` at ``(bins[k], columns[k])`` pairs."""
        dtype = xp.float32 if self.residual == "pearson" else xp.float64
        s = xp.asarray(self.bin_size_factors, dtype=dtype)[bins]
        rate = xp.asarray(self.rate, dtype=dtype)[columns]
        phi = xp.asarray(self.dispersion, dtype=dtype)[columns]
        mean = s * rate
        if self.residual == "pearson":
            return xp.sqrt(mean / xp.maximum(1 + phi * mean, 1e-8))
        return _nb_deviance_null(mean, phi, xp).astype(xp.float32)

    #: retained name for the residual null block
    _null_block = _residual_null_block

    def weight_block(self, start, stop, xp):
        """Fisher weights ``w`` for one feature block, over depth bins."""
        return xp.square(self._root_weight_block(start, stop, xp))

    def _root_weighted_null_block(self, start, stop, xp):
        """``-sqrt(w) * Z`` at a zero count (``w`` for Pearson, ``sqrt(w) * null`` for deviance)."""
        if self.residual == "pearson":
            return self.weight_block(start, stop, xp)
        return self._root_weight_block(start, stop, xp) * self._residual_null_block(start, stop, xp)

    def _residual_block(self, start, stop, counts, xp):
        dtype = xp.float32 if self.residual == "pearson" else xp.float64
        s = xp.asarray(self.size_factors, dtype=dtype)[:, None]
        rate = xp.asarray(self.rate[start:stop], dtype=dtype)[None, :]
        phi = xp.asarray(self.dispersion[start:stop], dtype=dtype)[None, :]
        mean = s * rate
        if self.residual == "pearson":
            scale = xp.sqrt(xp.maximum(mean + phi * mean**2, 1e-8))
            return (xp.asarray(counts, dtype=xp.float32) - mean) / scale
        return _nb_deviance_residual(counts, mean, phi, xp).astype(xp.float32)

def _fit_detection_rates(depths, detection_totals, block_size, xp=np, n_iter=40):
    """Per-feature detection rate ``q_j`` of the depth-adjusted Bernoulli null.

    Solves ``sum_i [1 - (1 - q_j)^d_i] = D_j`` -- the moment condition that
    makes the expected number of detections equal the observed one -- by
    bisection on the geometric midpoint of ``[1e-12, 1]``, which is the same
    bracket and the same update rule Hotspot's Bernoulli model uses. The
    left-hand side is increasing in ``q_j``, so the bracket is valid throughout.

    Probabilities are evaluated as ``-expm1(d * log1p(-q))`` rather than
    ``1 - (1 - q)**d`` so that the tiny-``q`` regime -- where ``(1 - q)**d``
    rounds to one -- keeps full relative precision. Work is blocked over
    features, so the transient is ``n_cells x block_size`` and never
    ``n_cells x n_features``.

    Features with no detections get ``q_j = 0``. Features detected in every
    positive-depth cell drive ``q_j`` to the top of the bracket, where the
    fitted probability is one and the null has no variance left; those columns
    are neutralized downstream rather than here.
    """
    depths = xp.asarray(depths, dtype=xp.float64)
    detection_totals = xp.asarray(detection_totals, dtype=xp.float64)
    n_features = int(detection_totals.shape[0])
    rate = xp.zeros(n_features, dtype=xp.float64)
    for start in range(0, n_features, block_size):
        stop = min(start + block_size, n_features)
        target = detection_totals[start:stop]
        low = xp.full(stop - start, 1e-12, dtype=xp.float64)
        high = xp.ones(stop - start, dtype=xp.float64)
        for _ in range(n_iter):
            mid = xp.sqrt(low * high)
            total = (-xp.expm1(depths[:, None] * xp.log1p(-mid)[None, :])).sum(axis=0)
            go_low = total > target
            high = xp.where(go_low, mid, high)
            low = xp.where(go_low, low, mid)
        # Clamp strictly below one so `log1p(-q)` stays finite: an always-detected
        # feature is handled by the zero-variance mask, not by an infinity.
        rate[start:stop] = xp.minimum(xp.sqrt(low * high), 1.0 - 1e-12)
    rate = xp.where(detection_totals == 0, 0.0, rate)
    return np.asarray(rate) if xp is np else xp.asnumpy(rate)


class BernoulliResidualOperator(_ImplicitResidualOperator):
    """Matrix-free Pearson or deviance residuals under a depth-adjusted Bernoulli null.

    Raw counts are binarized to detections ``x_ij in {0, 1}``. Each feature gets
    a rate ``q_j`` fitted so the expected detection total matches the observed
    one, the per-cell detection probability is ``p_ij = 1 - (1 - q_j)^{d_i}``,
    and the conceptual matrix is ``(x - p) / sqrt(p (1 - p))``. This is the
    model Hotspot uses for accessibility-like data, where what a fragment count
    carries is mostly whether the region was seen at all.

    The sparse decomposition is ``Z = x / sqrt(p(1-p)) - sqrt(p/(1-p))``. Note
    that the dense null term is **not** ``sqrt(w)`` for the Fisher weight
    ``w = p(1-p)``, unlike the NB case -- see :class:`_ImplicitResidualOperator`.
    Under root weighting the identity is much simpler: ``sqrt(w) * Z = x - p``,
    so every observed nonzero of the root-weighted residual is exactly one and
    the dense term is ``p`` itself.

    Parameters
    ----------
    counts : sparse or dense array, cells x features
        Raw counts. Anything strictly positive counts as a detection; zeros and
        non-positive entries do not. Canonical ``float32`` CSR inputs whose
        stored nonzeros are all ``1.0`` are held by reference and share their
        index buffers with the binned caches; do not mutate ``counts`` in place
        while the operator lives.
    depths : array of shape (n_cells,), optional
        Per-cell sequencing depth of *this modality*, the ``d_i`` above. Supply
        it explicitly: for ATAC this should be the cell's fragment (or total
        insertion) depth, which is generally computed over all peaks and is not
        recoverable from a filtered peak submatrix. The default -- row sums of
        the counts passed in -- is a convenience for the case where the matrix
        already is the whole modality.
    detection_rate : array of shape (n_features,), optional
        Pre-fitted ``q_j``. Skips the bisection.
    depth_bins : int or None
        ``None`` evaluates ``p`` exactly, one feature block at a time. An
        integer caches a ``depth_bins x n_features`` table of binned
        probabilities, which is what makes the design-side products
        matrix-free.
    clip : float or None
        Bound on ``|Z|``. A detection of a rare feature in a shallow cell has
        residual ``sqrt((1-p)/p)``; see :class:`_ImplicitResidualOperator` for
        how the clip stays sparse. Construction fails if a zero detection's
        residual ``-sqrt(p/(1-p))`` exceeds the bound in a bin that holds
        cells, which a near-ubiquitous feature does at any practical bound.
    """

    def __init__(self, counts, depths=None, *, block_size=512, depth_bins=256,
                 device="gpu", detection_rate=None, n_bisection_iterations=40,
                 clip=None, residual="pearson"):
        detections, binarized, raw_row_sums = _as_canonical_csr_f32(counts, binarize=True)
        self.shape = detections.shape
        _warn_wide_feature_ratio(self.shape)
        self.detections = detections
        self._observations = detections
        self.binarized = binarized

        if depths is None:
            depths = (
                raw_row_sums if raw_row_sums is not None
                else np.asarray(detections.sum(axis=1)).ravel()
            )
        self.depths = np.asarray(depths, dtype=np.float64).ravel()
        if self.depths.shape != (self.shape[0],):
            raise ValueError("depths must contain one value per cell")
        if not np.all(np.isfinite(self.depths)):
            raise ValueError("depths must be finite")
        if np.any(self.depths < 0):
            raise ValueError("depths must be non-negative")
        zero_depth = self.depths == 0
        if zero_depth.any():
            # p_ij is identically zero at d_i = 0, so a detection there is not
            # merely unlikely under the null -- it has zero probability, and the
            # moment condition for q_j has no solution.
            offending = detections[zero_depth].nnz
            if offending:
                raise ValueError(
                    f"{offending} detection(s) fall in cells with zero depth. A "
                    "zero-depth cell cannot detect anything under this null; the "
                    "depths supplied do not describe the matrix passed in."
                )

        self.detection_totals = np.asarray(detections.sum(axis=0)).ravel().astype(np.float64)
        # Fisher weighting here is the logit link's, so the weighted fit's
        # effects are not log fold changes and must not be reported as such.
        self.effect_link = "logit"
        self.block_size = _positive_int(block_size, "block_size")
        self.depth_bins = _validate_depth_bins(depth_bins)
        self.clip = _validate_clip(clip, self.shape[0])
        self.residual = _validate_residual(residual)
        self.device = device
        self.n_bisection_iterations = _positive_int(
            n_bisection_iterations, "n_bisection_iterations"
        )
        self._bin_p_device = None
        if detection_rate is None:
            xp, _ = _backend(device)
            self.detection_rate = _fit_detection_rates(
                self.depths, self.detection_totals, self.block_size, xp,
                self.n_bisection_iterations,
            )
        else:
            self.detection_rate = np.asarray(detection_rate, dtype=np.float64).ravel()
            if self.detection_rate.shape != (self.shape[1],):
                raise ValueError("detection_rate needs one value per feature")
            if not np.all(np.isfinite(self.detection_rate)):
                raise ValueError("detection_rate must be finite")
            # Order matters: NaN compares False against both bounds, so the
            # finiteness check has to come first for this one to mean anything.
            if np.any(self.detection_rate < 0) or np.any(self.detection_rate >= 1):
                raise ValueError("detection_rate must lie in [0, 1)")
            impossible = (self.detection_rate == 0) & (self.detection_totals > 0)
            if impossible.any():
                raise ValueError(
                    f"{int(impossible.sum())} feature(s) have detection_rate 0 but a "
                    "non-zero detection total. That null assigns probability zero to "
                    "observations that did occur, so the residual is undefined rather "
                    "than merely large. detection_rate 0 is only meaningful for a "
                    "feature detected nowhere."
                )
        if self.depth_bins is not None:
            self._prepare_binned_null(self.depth_bins)
        elif self.clip is not None:
            self.n_clipped = None

    @property
    def n_bins(self):
        return self.bin_p.shape[0]

    def _detection_probability(self, start, stop, xp=np, depths=None):
        """``p_ij = 1 - (1 - q_j)^{d_i}`` for one feature block, in float64."""
        log1m_q = xp.asarray(np.log1p(-self.detection_rate[start:stop]), dtype=xp.float64)
        if depths is None:
            depths = xp.asarray(self.depths, dtype=xp.float64)[:, None]
        return -xp.expm1(depths * log1m_q[None, :])

    def _prepare_binned_null(self, n_bins):
        """Cache the observed nonzeros and a depth-binned probability table."""
        n_actual = min(n_bins, self.shape[0])
        zero_depth = self.depths == 0
        if zero_depth.any() and not zero_depth.all():
            # Zero-depth cells get a bin to themselves. They detect nothing under
            # this null, and pooling them with shallow cells would hand them a
            # non-zero binned probability and so a spurious residual.
            positive = ~zero_depth
            n_positive = max(1, min(n_actual - 1, int(positive.sum())))
            self.bin_index = np.zeros(self.shape[0], dtype=np.int32)
            self.bin_index[positive] = 1 + _equal_count_bins(
                self.depths[positive], n_positive
            )
        elif zero_depth.all():
            self.bin_index = np.zeros(self.shape[0], dtype=np.int32)
        else:
            self.bin_index = _equal_count_bins(self.depths, n_actual)
        counts_per_bin = np.bincount(self.bin_index)
        self.bin_counts = counts_per_bin.astype(np.float32)
        n_actual = counts_per_bin.shape[0]
        # Average the *exact* p_ij inside each bin rather than re-evaluating the
        # null at a representative depth. p is concave in depth, so the latter
        # would bias the binned expected detection total away from D_j; this way
        # sum_b n_b * pbar_bj is still exactly D_j, which is what q_j was fitted
        # to. Sum with 0/1 weights before dividing by bin size so a saturated
        # bin (p_ij == 1) stays exact 1.0 instead of rounding below 1 via
        # n_b * (1 / n_b) on GPU.
        summer = sparse.csr_matrix(
            (np.ones(self.shape[0], dtype=np.float64),
             (self.bin_index, np.arange(self.shape[0]))),
            shape=(n_actual, self.shape[0]),
        )
        # float64, and not negotiable: p sits arbitrarily close to one for a
        # near-ubiquitous feature, and float32 rounds 1 - 2**-26 to exactly 1.
        # That turns a Pearson residual of -8192 at a zero observation into a
        # silent 0, because every derived quantity goes through 1 - p. Storage
        # is 8 bytes per (bin, feature); at the 256-bin default that is 2 KB per
        # feature, which is the price of the design-side products being
        # matrix-free at all.
        self.bin_p = np.empty((n_actual, self.shape[1]), dtype=np.float64)
        xp, _ = _backend(self.device)
        if xp is np:
            summer_dev = summer
        else:
            from cupyx.scipy import sparse as cupy_sparse
            summer_dev = cupy_sparse.csr_matrix(summer)
        counts_dev = xp.asarray(counts_per_bin, dtype=xp.float64)[:, None]
        depths_dev = xp.asarray(self.depths, dtype=xp.float64)[:, None]
        for start, stop in self._feature_blocks():
            p_blk = self._detection_probability(start, stop, xp=xp, depths=depths_dev)
            self.bin_p[:, start:stop] = to_host((summer_dev @ p_blk) / counts_dev, xp)
        np.clip(self.bin_p, 0.0, 1.0, out=self.bin_p)

        self._validate_clip_zero_null()
        self.n_clipped = 0
        csr = self._observations
        weighted_data = np.empty(csr.nnz, dtype=np.float32)
        bin_p_dev = self._device_bin_p(xp)
        for first, last, _, bins, cols in self._iter_csr_chunks(csr, xp):
            p = bin_p_dev[bins, cols]
            variance = p * (1.0 - p)
            usable = variance > 0
            safe_variance = xp.where(usable, variance, 1.0)
            if self.residual == "pearson":
                # Every stored nonzero in detections is 1.0.
                observed = xp.where(usable, 1.0 / xp.sqrt(safe_variance), 0.0)
                null = self._null_from_p(p, xp) if self.clip is not None else None
            else:
                null = self._null_from_p(p, xp)
                observed = xp.where(usable, _bernoulli_deviance_pos(p, xp) + null, 0.0)
            if self.clip is not None:
                observed, n_ch = self._clip_chunk(
                    observed, null, null.astype(xp.float32), xp
                )
                self.n_clipped += n_ch
            weighted_data[first:last] = to_host(observed.astype(xp.float32), xp)
        self._cache_weighted_observations(csr, weighted_data)

    def _build_root_weighted_data(self):
        w = self._weighted_counts_host
        root_data = np.empty(w.nnz, dtype=np.float32)
        xp, _ = _backend(self.device)
        bin_p_dev = self._device_bin_p(xp)
        pearson_exact_one = self.residual == "pearson" and not self.n_clipped
        for first, last, _, bins, cols in self._iter_csr_chunks(w, xp):
            p = bin_p_dev[bins, cols]
            variance = p * (1.0 - p)
            usable = variance > 0
            if pearson_exact_one:
                chunk = xp.where(usable, 1.0, 0.0)
            else:
                vals_f32 = xp.asarray(w.data[first:last], dtype=xp.float32)
                sd = xp.sqrt(xp.where(usable, variance, 1.0))
                chunk = xp.where(usable, vals_f32.astype(xp.float64) * sd, 0.0)
                if self.residual == "pearson":
                    expected_f32 = xp.where(usable, 1.0 / sd, 0.0).astype(xp.float32)
                    chunk = xp.where(usable & (vals_f32 == expected_f32), 1.0, chunk)
            root_data[first:last] = to_host(chunk.astype(xp.float32), xp)
        return root_data

    def _null_from_p(self, p, xp):
        """``-Z`` at a zero detection from probability ``p``, in float64."""
        if self.residual == "pearson":
            usable = p * (1.0 - p) > 0
            return xp.where(usable, xp.sqrt(p / xp.where(usable, 1.0 - p, 1.0)), 0.0)
        return _bernoulli_deviance_null(p, xp)

    def _host_residual_null_block(self, start, stop):
        return self._null_from_p(self.bin_p[:, start:stop], np)

    def _device_bin_p(self, xp):
        if self._bin_p_device is None:
            self._bin_p_device = xp.asarray(self.bin_p, dtype=xp.float64)
        return self._bin_p_device

    def _binned_p(self, start, stop, xp):
        """Binned ``p`` for one feature block, in float64.

        Every hook below derives from this in float64 and casts only its own
        result. The cast is safe because each result is a value rather than a
        difference of near-equal ones: ``sqrt(p/(1-p))`` and ``p(1-p)`` are the
        quantities that carry the information near ``p = 1``, and both stay
        comfortably inside float32 range once evaluated.
        """
        return self._device_bin_p(xp)[:, start:stop]

    def weight_block(self, start, stop, xp):
        """Fisher weights of the logit link, ``w = p (1 - p)``, over depth bins."""
        p = self._binned_p(start, stop, xp)
        return (p * (1 - p)).astype(xp.float32)

    def _root_weight_block(self, start, stop, xp):
        p = self._binned_p(start, stop, xp)
        return xp.sqrt(p * (1 - p)).astype(xp.float32)

    def _residual_null_block(self, start, stop, xp):
        """``-Z`` at a zero detection: ``sqrt(p/(1-p))`` (Pearson) or ``sqrt(-2 log(1-p))``."""
        return self._null_from_p(self._binned_p(start, stop, xp), xp).astype(xp.float32)

    def _residual_null_at(self, bins, columns, xp):
        """:meth:`_residual_null_block` at ``(bins[k], columns[k])`` pairs."""
        return self._null_from_p(self._device_bin_p(xp)[bins, columns], xp).astype(xp.float32)

    def _root_weighted_null_block(self, start, stop, xp):
        """``-sqrt(w) * Z`` at a zero detection (``p`` for Pearson, else ``sqrt(w) * null``)."""
        if self.residual == "pearson":
            p = self._binned_p(start, stop, xp)
            return xp.where(p * (1 - p) > 0, p, 0).astype(xp.float32)
        return self._root_weight_block(start, stop, xp) * self._residual_null_block(start, stop, xp)

    def _residual_block(self, start, stop, detections, xp):
        p = self._detection_probability(start, stop, xp)
        x = xp.asarray(detections, dtype=xp.float64)
        if self.residual == "pearson":
            variance = p * (1 - p)
            usable = variance > 0
            residual = xp.where(
                usable, (x - p) / xp.sqrt(xp.where(usable, variance, 1.0)), 0.0
            )
            return residual.astype(xp.float32)
        pos = _bernoulli_deviance_pos(p, xp)
        null = _bernoulli_deviance_null(p, xp)
        return xp.where(x > 0, pos, -null).astype(xp.float32)

