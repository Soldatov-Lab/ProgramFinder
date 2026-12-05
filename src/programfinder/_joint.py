"""Numeric core for weighted joint multi-modal PCA, MCV weight sweep, and rank scan.

Implements the matrix-free multi-modal primitives shared by
:mod:`programfinder.tl.joint`:

- :class:`StackedOperator`: horizontal concatenation ``[w_1 B_1, w_2 B_2, ...]``
  of centred residual operators over aligned cells, supporting matrix-free
  ``matmat`` and ``rmatmat`` on GPU or CPU.
- :func:`estimate_noise_energy` and :func:`estimate_frobenius_sq`: bulk noise
  energy via random unit cell directions orthogonal to leading PC spans and
  sample indicators, plus exact (or Hutchinson) Frobenius energy.
- :func:`weight_to_alpha`, :func:`alpha_to_weight`, and
  :func:`resolve_joint_weights`: unified parameterization between noise-unit
  weight ``w in [0, 1]`` and power-law exponent ``alpha``
  (``noise_m ** (-alpha / 2)``).
- :func:`find_pareto_knee`: Utopia Euclidean distance, geometric-mean, and
  min-retention knees along a two-modality held-out Pareto frontier.
- :func:`stratified_kfold_splits`, :func:`group_center`, :func:`spline_expand`,
  :func:`prepare_feature_half_qr`, :func:`prefix_cca_spectra`, and
  :func:`select_rank_plateau`: held-out feature-half prefix CCA vs. permutation
  null rank selection.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import svdvals

from ._backend import _backend, to_host

__all__ = [
    "StackedOperator",
    "weight_to_alpha",
    "alpha_to_weight",
    "resolve_joint_weights",
    "orthonormal_basis",
    "project_out_and_orth",
    "sample_indicator_basis",
    "estimate_noise_energy",
    "estimate_frobenius_sq",
    "find_pareto_knee",
    "stratified_kfold_splits",
    "group_center",
    "spline_expand",
    "prepare_feature_half_qr",
    "prefix_cca_spectra",
    "select_rank_plateau",
]


class StackedOperator:
    """Matrix-free horizontal stack ``[w_1 B_1, w_2 B_2, ...]`` over aligned cells.

    Each block must expose ``shape``, ``device``, ``matmat``, and ``rmatmat``
    (for example :class:`programfinder.CentredOperator` instances wrapping
    :class:`NBResidualOperator` and :class:`BernoulliResidualOperator`).
    """

    def __init__(self, blocks, weights=None, *, names=None):
        blocks = tuple(blocks)
        if not blocks:
            raise ValueError("StackedOperator requires at least one block")
        n_obs = blocks[0].shape[0]
        device = getattr(blocks[0], "device", "cpu")
        for idx, block in enumerate(blocks[1:], start=1):
            if block.shape[0] != n_obs:
                raise ValueError(
                    f"block {idx} has {block.shape[0]} cells, expected {n_obs}"
                )
            bdev = getattr(block, "device", "cpu")
            if bdev != device:
                raise ValueError(
                    f"block {idx} is on device {bdev!r}, expected {device!r}"
                )

        if weights is None:
            weights_t = tuple(1.0 for _ in blocks)
        else:
            weights_t = tuple(float(w) for w in weights)
            if len(weights_t) != len(blocks):
                raise ValueError(
                    f"got {len(weights_t)} weights for {len(blocks)} blocks"
                )
            if any(not np.isfinite(w) or w < 0.0 for w in weights_t):
                raise ValueError(f"weights must be finite and non-negative, got {weights_t!r}")

        if names is None:
            names_t = tuple(f"mod{i}" for i in range(len(blocks)))
        else:
            names_t = tuple(str(n) for n in names)
            if len(names_t) != len(blocks):
                raise ValueError(f"got {len(names_t)} names for {len(blocks)} blocks")
            if len(set(names_t)) != len(names_t):
                raise ValueError(f"modality names must be unique, got {names_t!r}")

        self.blocks = blocks
        self.weights = weights_t
        self.names = names_t
        self.device = device
        self.edges = np.cumsum([0] + [int(b.shape[1]) for b in blocks], dtype=np.int64)
        self.slices = {
            name: slice(int(lo), int(hi))
            for name, lo, hi in zip(self.names, self.edges[:-1], self.edges[1:], strict=True)
        }
        self.shape = (int(n_obs), int(self.edges[-1]))
        self._xp, _ = _backend(self.device)

    def matmat(self, right):
        xp = self._xp
        right = xp.asarray(right, dtype=xp.float32)
        acc = None
        for block, weight, lo, hi in zip(
            self.blocks, self.weights, self.edges[:-1], self.edges[1:], strict=True
        ):
            if weight == 0.0:
                continue
            part = xp.float32(weight) * block.matmat(right[int(lo):int(hi)])
            acc = part if acc is None else acc + part
        if acc is None:
            return xp.zeros((self.shape[0], right.shape[1]), dtype=xp.float32)
        return acc

    def rmatmat(self, left):
        xp = self._xp
        left = xp.asarray(left, dtype=xp.float32)
        parts = []
        for block, weight in zip(self.blocks, self.weights, strict=True):
            if weight == 0.0:
                parts.append(xp.zeros((block.shape[1], left.shape[1]), dtype=xp.float32))
            else:
                parts.append(xp.float32(weight) * block.rmatmat(left))
        return xp.vstack(parts)


# --------------------------------------------------------------------------
# Unified weight parameterization: w in [0, 1] <-> alpha
# --------------------------------------------------------------------------

def weight_to_alpha(w: float, noise_0: float, noise_1: float) -> float | None:
    """Map noise-normalized second-modality weight ``w in (0, 1)`` to power-law ``alpha``.

    With ``X_tilde_m = X_m / sqrt(noise_m)`` stacked as
    ``[sqrt(1 - w) * X_tilde_0, sqrt(w) * X_tilde_1]``, the relative block
    weighting matches ``[noise_0 ** (-alpha / 2) * X_0, noise_1 ** (-alpha / 2) * X_1]``
    when ``w / (1 - w) = (noise_1 / noise_0) ** (1 - alpha)``.
    """
    w = float(w)
    noise_0 = float(noise_0)
    noise_1 = float(noise_1)
    if noise_0 <= 0.0 or noise_1 <= 0.0:
        raise ValueError("noise energies must be strictly positive")
    if w <= 0.0 or w >= 1.0:
        return None
    ratio = noise_1 / noise_0
    if abs(np.log(ratio)) < 1e-12:
        return 1.0 if abs(w - 0.5) < 1e-12 else None
    return float(1.0 - np.log(w / (1.0 - w)) / np.log(ratio))


def alpha_to_weight(alpha: float, noise_0: float, noise_1: float) -> float:
    """Map power-law exponent ``alpha`` to noise-normalized second-modality weight ``w``."""
    alpha = float(alpha)
    noise_0 = float(noise_0)
    noise_1 = float(noise_1)
    if noise_0 <= 0.0 or noise_1 <= 0.0:
        raise ValueError("noise energies must be strictly positive")
    log_ratio = (1.0 - alpha) * np.log(noise_1 / noise_0)
    # Numerically stable logistic: exp(log_ratio) / (1 + exp(log_ratio))
    if log_ratio >= 0.0:
        z = np.exp(-log_ratio)
        return float(1.0 / (1.0 + z))
    z = np.exp(log_ratio)
    return float(z / (1.0 + z))


def resolve_joint_weights(
    noise_energies: dict[str, float],
    *,
    w: float | None = None,
    alpha: float | None = None,
    weights=None,
) -> dict:
    """Resolve per-modality block multipliers from ``w``, ``alpha``, or explicit ``weights``.

    Parameters
    ----------
    noise_energies : mapping ``{modality: noise_energy}`` in stack order
    w : float in ``[0, 1]``, optional
        For 2 modalities ``(m0, m1)``, weight on modality ``m1`` after dividing
        each block by ``sqrt(noise_m)``:
        ``block_weights = [sqrt(1 - w) / sqrt(noise_0), sqrt(w) / sqrt(noise_1)]``.
    alpha : float, optional
        Power-law exponent scaling block ``m`` by ``noise_m ** (-alpha / 2)``
        (``alpha = 0`` raw unscaled residuals, ``alpha = 1`` equal noise-unit
        variance).
    weights : sequence or mapping, optional
        Explicit per-block scalar multipliers applied directly to each block.

    Defaults to ``w = 0.5`` (``alpha = 1.0``, equal bulk-noise weighting) when
    none of ``w``, ``alpha``, or ``weights`` is provided.
    """
    names = list(noise_energies.keys())
    if len(names) < 2:
        raise ValueError(f"joint weighting requires at least 2 modalities, got {names!r}")
    for m in names:
        val = float(noise_energies[m])
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(f"noise energy for {m!r} must be positive and finite, got {val!r}")

    n_spec = sum(x is not None for x in (w, alpha, weights))
    if n_spec > 1:
        raise ValueError("specify at most one of w, alpha, or weights")

    if weights is not None:
        if isinstance(weights, dict):
            w_map = {m: float(weights[m]) for m in names}
        else:
            vals = [float(v) for v in weights]
            if len(vals) != len(names):
                raise ValueError(f"expected {len(names)} weights, got {len(vals)}")
            w_map = dict(zip(names, vals, strict=True))
        if any(not np.isfinite(v) or v < 0.0 for v in w_map.values()):
            raise ValueError(f"weights must be finite and non-negative, got {w_map!r}")
        w_out, alpha_out = None, None
        if len(names) == 2:
            e0 = (w_map[names[0]] ** 2) * float(noise_energies[names[0]])
            e1 = (w_map[names[1]] ** 2) * float(noise_energies[names[1]])
            tot = e0 + e1
            if tot > 0.0:
                w_out = float(e1 / tot)
                alpha_out = weight_to_alpha(
                    w_out, noise_energies[names[0]], noise_energies[names[1]]
                )
        return {"block_weights": w_map, "w": w_out, "alpha": alpha_out}

    if w is not None:
        if len(names) != 2:
            raise ValueError(f"scalar w applies only to 2 modalities, got {len(names)}")
        w_val = float(w)
        if not np.isfinite(w_val) or not (0.0 <= w_val <= 1.0):
            raise ValueError(f"w must lie in [0, 1], got {w!r}")
        n0, n1 = float(noise_energies[names[0]]), float(noise_energies[names[1]])
        w_map = {
            names[0]: float(np.sqrt(1.0 - w_val) / np.sqrt(n0)),
            names[1]: float(np.sqrt(w_val) / np.sqrt(n1)),
        }
        return {
            "block_weights": w_map,
            "w": w_val,
            "alpha": weight_to_alpha(w_val, n0, n1),
        }

    if alpha is not None:
        a_val = float(alpha)
        if not np.isfinite(a_val):
            raise ValueError(f"alpha must be finite, got {alpha!r}")
        w_map = {m: float(float(noise_energies[m]) ** (-a_val / 2.0)) for m in names}
        w_out = (
            alpha_to_weight(a_val, noise_energies[names[0]], noise_energies[names[1]])
            if len(names) == 2
            else None
        )
        return {"block_weights": w_map, "w": w_out, "alpha": a_val}

    # Default: noise-unit equal weighting (w = 0.5, alpha = 1.0)
    if len(names) == 2:
        n0, n1 = float(noise_energies[names[0]]), float(noise_energies[names[1]])
        return {
            "block_weights": {
                names[0]: float(np.sqrt(0.5) / np.sqrt(n0)),
                names[1]: float(np.sqrt(0.5) / np.sqrt(n1)),
            },
            "w": 0.5,
            "alpha": 1.0,
        }
    return {
        "block_weights": {
            m: float((1.0 / len(names)) ** 0.5 / np.sqrt(float(noise_energies[m])))
            for m in names
        },
        "w": None,
        "alpha": 1.0,
    }


# --------------------------------------------------------------------------
# Linear-algebra, bulk noise energy, and Frobenius energy helpers
# --------------------------------------------------------------------------

def orthonormal_basis(X: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Return an orthonormal column basis of ``X`` via SVD."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.size == 0 or X.shape[1] == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    return U[:, s > s[0] * tol]


def project_out_and_orth(Q: np.ndarray, Z: np.ndarray | None, tol: float = 1e-7) -> np.ndarray:
    """Project columns of ``Q`` orthogonal to orthonormal ``Z``, then orthonormalize."""
    Q = np.asarray(Q, dtype=np.float64)
    if Z is None or Z.shape[1] == 0:
        return orthonormal_basis(Q, tol=tol)
    R = Q - Z @ (Z.T @ Q)
    return orthonormal_basis(R, tol=tol)


def sample_indicator_basis(labels) -> np.ndarray:
    """Orthonormal sample/library indicator basis ``(n_obs, n_groups)``."""
    _, codes = np.unique(np.asarray(labels), return_inverse=True)
    n_obs = codes.size
    n_groups = int(codes.max()) + 1 if n_obs else 0
    Z = np.zeros((n_obs, n_groups), dtype=np.float64)
    if n_obs:
        Z[np.arange(n_obs), codes] = 1.0
        norms = np.linalg.norm(Z, axis=0, keepdims=True)
        Z /= np.maximum(norms, 1e-30)
    return Z


def estimate_noise_energy(
    operator,
    avoid_basis: np.ndarray | None = None,
    *,
    n_noise: int = 64,
    seed: int = 0,
) -> tuple[float, float]:
    """Estimate bulk noise energy ``E[||X^T q||^2]`` over random unit cell directions ``q``.

    Directions are projected orthogonal to ``avoid_basis`` (e.g., leading
    unimodal PC spans and sample indicators) before unit-normalising.
    Returns ``(mean, std)``.
    """
    n_obs = int(operator.shape[0])
    n_noise = int(n_noise)
    if n_noise < 1:
        raise ValueError(f"n_noise must be >= 1, got {n_noise}")
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((n_obs, n_noise))
    if avoid_basis is not None and avoid_basis.shape[1] > 0:
        R = R - avoid_basis @ (avoid_basis.T @ R)
    norms = np.linalg.norm(R, axis=0, keepdims=True)
    valid = norms.ravel() > 1e-12
    if not valid.any():
        raise ValueError("avoid_basis spans the entire cell space; cannot estimate bulk noise")
    R = R[:, valid] / norms[:, valid]
    device = getattr(operator, "device", "cpu")
    xp, _ = _backend(device)
    Y = np.asarray(to_host(operator.rmatmat(R.astype(np.float32)), xp), dtype=np.float64)
    energies = (Y ** 2).sum(axis=0)
    return float(energies.mean()), float(energies.std())


def estimate_frobenius_sq(
    operator,
    *,
    n_probes: int = 96,
    seed: int = 123,
    exact: bool = True,
) -> float:
    """Compute ``||X||_F^2`` exactly via ``column_sumsq`` when available, else Hutchinson probes."""
    device = getattr(operator, "device", "cpu")
    xp, _ = _backend(device)
    if exact and hasattr(operator, "_operator") and hasattr(operator, "mean"):
        raw = operator._operator
        if hasattr(raw, "column_sumsq") and getattr(raw, "depth_bins", None) is not None:
            col_ss = np.asarray(to_host(raw.column_sumsq(), xp), dtype=np.float64)
            mu = np.asarray(to_host(operator.mean, xp), dtype=np.float64)
            return float(max(col_ss.sum() - operator.shape[0] * np.dot(mu, mu), 0.0))

    rng = np.random.default_rng(seed)
    R = rng.choice([-1.0, 1.0], size=(operator.shape[0], int(n_probes))).astype(np.float32)
    Y = np.asarray(to_host(operator.rmatmat(R), xp), dtype=np.float64)
    return float((Y ** 2).sum(axis=0).mean())


# --------------------------------------------------------------------------
# Pareto frontier knee selection
# --------------------------------------------------------------------------

def find_pareto_knee(w: np.ndarray, val_0: np.ndarray, val_1: np.ndarray) -> dict:
    """Compute Utopia, geometric-mean, and min-retention knees on a 2-modality sweep.

    ``w`` is assumed sorted ascending from ``0.0`` (modality 0 only) to ``1.0``
    (modality 1 only). Retention percentages are normalized to each modality's
    unimodal endpoint (``val_0[0]`` and ``val_1[-1]``), while Utopia distance
    uses min-max normalized axes ``[0, 1]`` with Utopia at ``(1, 1)``.
    """
    w = np.asarray(w, dtype=np.float64)
    v0 = np.asarray(val_0, dtype=np.float64)
    v1 = np.asarray(val_1, dtype=np.float64)
    if w.ndim != 1 or w.size < 2 or v0.shape != w.shape or v1.shape != w.shape:
        raise ValueError("w, val_0, and val_1 must be 1-D arrays of equal length >= 2")
    order = np.argsort(w)
    w, v0, v1 = w[order], v0[order], v1[order]

    max_0 = float(v0[0])
    max_1 = float(v1[-1])
    pct_0 = v0 / max_0 if abs(max_0) > 1e-12 else np.full_like(v0, np.nan)
    pct_1 = v1 / max_1 if abs(max_1) > 1e-12 else np.full_like(v1, np.nan)

    span_0 = max(float(v0.max() - v0.min()), 1e-12)
    span_1 = max(float(v1.max() - v1.min()), 1e-12)
    mm_0 = (v0 - v0.min()) / span_0
    mm_1 = (v1 - v1.min()) / span_1

    dist_utopia = np.sqrt((1.0 - mm_0) ** 2 + (1.0 - mm_1) ** 2)
    geom_mean = np.sqrt(np.maximum(pct_0, 0.0) * np.maximum(pct_1, 0.0))
    min_retention = np.minimum(pct_0, pct_1)

    i_utopia = int(np.argmin(dist_utopia))
    i_geom = int(np.argmax(np.nan_to_num(geom_mean, nan=-np.inf)))
    i_min = int(np.argmax(np.nan_to_num(min_retention, nan=-np.inf)))
    return {
        "w_utopia": float(w[i_utopia]),
        "rna_pct_at_utopia": float(100.0 * pct_0[i_utopia]),
        "atac_pct_at_utopia": float(100.0 * pct_1[i_utopia]),
        "w_geom": float(w[i_geom]),
        "rna_pct_at_geom": float(100.0 * pct_0[i_geom]),
        "atac_pct_at_geom": float(100.0 * pct_1[i_geom]),
        "w_min_retention": float(w[i_min]),
        "rna_pct_at_min": float(100.0 * pct_0[i_min]),
        "atac_pct_at_min": float(100.0 * pct_1[i_min]),
        "rna_unimodal_val": max_0,
        "atac_unimodal_val": max_1,
        "rna_peak_w": float(w[int(np.argmax(v0))]),
        "rna_peak_pct": float(100.0 * v0.max() / max_0) if abs(max_0) > 1e-12 else np.nan,
        "atac_peak_w": float(w[int(np.argmax(v1))]),
        "atac_peak_pct": float(100.0 * v1.max() / max_1) if abs(max_1) > 1e-12 else np.nan,
    }


# --------------------------------------------------------------------------
# Joint PCA rank selection: stratified CV, QC splines, prefix CCA, plateau
# --------------------------------------------------------------------------

def stratified_kfold_splits(
    labels, n_folds: int, *, seed: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold splits (or random K-fold if ``labels`` is None).

    Parameters
    ----------
    labels : 1-D array of group labels (length ``n_obs``), or an integer ``n_obs``
        when unstratified random folds are desired.
    n_folds : int >= 2
    seed : int
    """
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    rng = np.random.default_rng(seed)

    if isinstance(labels, (int, np.integer)):
        n_obs = int(labels)
        perm = rng.permutation(n_obs)
        fold_ids = np.empty(n_obs, dtype=np.int64)
        fold_ids[perm] = np.arange(n_obs) % n_folds
    else:
        arr = np.asarray(labels)
        n_obs = arr.shape[0]
        _, codes = np.unique(arr, return_inverse=True)
        fold_ids = np.empty(n_obs, dtype=np.int64)
        n_groups = int(codes.max()) + 1 if n_obs else 0
        offset = 0
        for g in range(n_groups):
            idx = np.flatnonzero(codes == g)
            idx = rng.permutation(idx)
            assign = (np.arange(idx.size) + offset) % n_folds
            fold_ids[idx] = assign
            offset = (offset + idx.size) % n_folds

    splits = []
    all_idx = np.arange(n_obs, dtype=np.int64)
    for f in range(n_folds):
        test = all_idx[fold_ids == f]
        train = all_idx[fold_ids != f]
        if train.size == 0 or test.size == 0:
            raise ValueError(f"fold {f} is empty for n_obs={n_obs}, n_folds={n_folds}")
        splits.append((train, test))
    return splits


def group_center(X: np.ndarray, groups=None) -> np.ndarray:
    """Subtract per-group column means (or global column means if ``groups`` is None)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if groups is None:
        return arr - arr.mean(axis=0, keepdims=True)
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(codes.max()) + 1 if codes.size else 0
    if n_groups <= 1:
        return arr - arr.mean(axis=0, keepdims=True)
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    means = np.zeros((n_groups, arr.shape[1]), dtype=np.float64)
    np.add.at(means, codes, arr)
    means /= np.maximum(counts[:, None], 1.0)
    return arr - means[codes]


def spline_expand(X: np.ndarray, *, n_knots: int = 5, degree: int = 3) -> np.ndarray:
    """Cubic B-spline basis expansion per numeric column (binary columns kept as-is).

    Matches ``SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False)``
    using SciPy's :class:`scipy.interpolate.BSpline` without requiring scikit-learn.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.shape[1] == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    n_knots = int(n_knots)
    degree = int(degree)
    if n_knots < 2:
        raise ValueError(f"n_knots must be >= 2, got {n_knots}")
    parts = []
    for j in range(arr.shape[1]):
        col = arr[:, j]
        uniq = np.unique(col)
        if uniq.size <= 2:
            parts.append(col[:, None])
            continue
        lo, hi = float(uniq[0]), float(uniq[-1])
        interior = np.linspace(lo, hi, n_knots)
        t = np.concatenate([np.repeat(lo, degree), interior, np.repeat(hi, degree)])
        basis = BSpline.design_matrix(col, t, degree).toarray()
        parts.append(basis[:, 1:])
    return np.hstack(parts)


def prepare_feature_half_qr(
    za: np.ndarray,
    zb: np.ndarray,
    *,
    qc: np.ndarray | None = None,
    library=None,
    scope: str = "pooled",
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Center, project out library-centered QC covariates, and compute reduced QR per half.

    Parameters
    ----------
    za, zb : (n_test, max_rank) held-out feature-half score matrices
    qc : (n_test, p_qc) spline-expanded QC covariates, optional
    library : (n_test,) library/sample labels, optional
    scope : ``"pooled"`` or ``"within_library"``

    Returns ``(qa, qb, group_indices)`` where ``group_indices`` is a list of
    index arrays partitioning ``0..n_test-1`` for within-scope row permutations.
    """
    if scope not in ("pooled", "within_library"):
        raise ValueError(f"scope must be 'pooled' or 'within_library', got {scope!r}")
    za = np.asarray(za, dtype=np.float64)
    zb = np.asarray(zb, dtype=np.float64)
    if za.shape != zb.shape or za.ndim != 2:
        raise ValueError(f"za and zb must be matching 2-D arrays, got {za.shape} vs {zb.shape}")
    n_test = za.shape[0]

    if library is None:
        lib_arr = np.zeros(n_test, dtype=np.int64)
    else:
        lib_arr = np.asarray(library)
        if lib_arr.shape != (n_test,):
            raise ValueError(f"library length {lib_arr.shape} != n_test {n_test}")

    groups = lib_arr if scope == "within_library" else np.zeros(n_test, dtype=np.int64)

    basis = None
    if qc is not None:
        qc_arr = np.asarray(qc, dtype=np.float64)
        if qc_arr.ndim == 1:
            qc_arr = qc_arr[:, None]
        if qc_arr.shape[0] != n_test:
            raise ValueError(f"qc row count {qc_arr.shape[0]} != n_test {n_test}")
        if qc_arr.shape[1] > 0:
            basis = orthonormal_basis(group_center(qc_arr, lib_arr))

    factors = []
    for z in (za, zb):
        zc = group_center(z, groups)
        if basis is not None and basis.shape[1] > 0:
            zc = zc - basis @ (basis.T @ zc)
        q, r = np.linalg.qr(zc, mode="reduced")
        tol = np.finfo(zc.dtype).eps * max(zc.shape) * np.linalg.norm(r)
        if (np.abs(np.diag(r)) < tol).any():
            raise ValueError("feature-half projections must have full column rank")
        factors.append(q)

    _, gcodes = np.unique(groups, return_inverse=True)
    n_groups = int(gcodes.max()) + 1 if n_test else 0
    group_indices = [np.flatnonzero(gcodes == g) for g in range(n_groups)]
    return factors[0], factors[1], group_indices


def prefix_cca_spectra(
    qa: np.ndarray,
    qb: np.ndarray,
    group_indices: list[np.ndarray],
    candidates,
    *,
    n_permutations: int = 20,
    seed=0,
) -> list[dict]:
    """Prefix CCA canonical correlations vs. row-permutation null from one QR pair."""
    candidates = [int(k) for k in candidates]
    max_k = max(candidates)
    if qa.shape != qb.shape or qa.shape[1] < max_k:
        raise ValueError(
            f"qa/qb shape {qa.shape}/{qb.shape} incompatible with max candidate {max_k}"
        )
    n_permutations = int(n_permutations)
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")

    cross = qa.T @ qb
    rng = np.random.default_rng(seed)
    null = np.zeros((n_permutations, len(candidates)), dtype=np.float64)
    n_obs = qb.shape[0]
    for rep in range(n_permutations):
        perm = np.arange(n_obs, dtype=np.int64)
        for idx in group_indices:
            perm[idx] = rng.permutation(idx)
        permuted = qa.T @ qb[perm]
        null[rep] = [svdvals(permuted[:k, :k], check_finite=False)[0] for k in candidates]

    cutoffs = null.max(axis=0)
    out = []
    for k, cutoff in zip(candidates, cutoffs, strict=True):
        rho = svdvals(cross[:k, :k], check_finite=False)
        above = rho > cutoff
        out.append({
            "pca_rank": int(k),
            "canonical_r": rho,
            "above_null": above,
            "reproducible": int(above.sum()),
            "null_max_r": float(cutoff),
            "min_passing_r": float(rho[above][-1]) if above.any() else np.nan,
        })
    return out


def select_rank_plateau(
    ranks,
    mean_reproducible,
    *,
    plateau_gain: float = 1.0,
) -> dict:
    """Select rank at the first candidate whose gain to the next is ``< plateau_gain``."""
    ranks_arr = np.asarray(ranks, dtype=np.int64)
    means_arr = np.asarray(mean_reproducible, dtype=np.float64)
    if ranks_arr.ndim != 1 or ranks_arr.size == 0 or ranks_arr.shape != means_arr.shape:
        raise ValueError("ranks and mean_reproducible must be non-empty 1-D arrays of equal length")
    order = np.argsort(ranks_arr)
    ranks_arr = ranks_arr[order]
    means_arr = means_arr[order]

    gains = np.diff(means_arr)
    small = np.flatnonzero(gains < float(plateau_gain))
    if small.size:
        idx = int(small[0])
        plateau_found = True
    else:
        idx = int(ranks_arr.size - 1)
        plateau_found = False

    mean_val = float(means_arr[idx])
    return {
        "plateau_found": plateau_found,
        "scan_pca_rank": int(ranks_arr[idx]),
        "mean_reproducible": mean_val,
        "inferred_rank": int(np.floor(mean_val)),
    }
