"""Reliability of feature-ICA components: schedules, bootstraps, split halves.

JADE has no random initialisation, so the optimiser-restart check used with
tanh ICA (``restart_stability``, the reliability check for
``contrast="picard"``) is replaced by three data-side checks:

``schedule_stability``
    re-diagonalise the SAME cumulant stack under permuted Jacobi pair
    orderings. Components that move are stationary points the data cannot
    rank, not optimisation failures.
``feature_bootstrap_stability``
    refit (whitening included) on features resampled with replacement.
``cell_bootstrap_stability``
    resample cells with replacement, refit the residual null, centred PCA, and
    gICA per draw, and project the full cohort onto each bootstrap's loadings.
``split_half_stability``
    fix the whitening on all features, fit each half of a feature partition
    separately (best of several schedules by the JADE criterion), and read the
    per-axis agreement of both halves with the full fit. Alternating genomic
    blocks (``alternating_blocks``) are the appropriate partition for ATAC
    peaks; a random feature split is appropriate for genes.
``effective_support``
    inverse participation ratio of a component's cell activities: how many
    cells actually carry it. A component reproducible across schedules can
    still be a single-cell spike.
``group_recovery``
    for groups of components (e.g. connected components from the IC kNN /
    Leiden / ForceAtlas2 stability map), how well the group's joint span comes
    back across refits: the smallest canonical correlation between the
    reference and the matched refit columns, on the same scale as an axis's
    matched |r|. An axis that moves inside a group whose span comes back is
    unidentified, not unreliable.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ._basis import (
    balanced_cumulant_stack,
    jade_rotation,
    picard_rotation,
    whiten_loadings,
)
from ._backend import array_module

__all__ = ["matched_columns", "effective_support", "schedule_stability",
           "restart_stability", "feature_bootstrap_stability",
           "cell_bootstrap_stability", "alternating_blocks",
           "split_half_stability", "group_recovery"]


def matched_columns(a, b):
    """Hungarian match of columns on |correlation|; returns ``(i, j, |r|)``."""
    a = np.asarray(a, np.float64) - np.asarray(a, np.float64).mean(0)
    b = np.asarray(b, np.float64) - np.asarray(b, np.float64).mean(0)
    a = a / np.maximum(np.linalg.norm(a, axis=0), 1e-300)
    b = b / np.maximum(np.linalg.norm(b, axis=0), 1e-300)
    corr = np.abs(a.T @ b)
    i, j = linear_sum_assignment(-corr)
    return i, j, corr[i, j]


def effective_support(activities):
    """Inverse participation ratio of each activity column, in cells."""
    weight = np.asarray(activities, np.float64) ** 2
    share = weight / np.maximum(weight.sum(0, keepdims=True), 1e-300)
    denom = (share ** 2).sum(0)
    return np.where(denom == 0.0, 0.0, 1.0 / np.where(denom == 0.0, 1.0, denom))


def _activities(scores_c, K_inv, W):
    return scores_c @ K_inv @ W.T


def _jade_with_objective(z, *, modality_slices=None, objective_weights=None, stack=None,
                         use_gpu=True, max_sweeps=600, threshold=None, schedule_seed=None):
    if stack is None and modality_slices is not None:
        xp, _ = array_module(use_gpu)
        stack, _, _ = balanced_cumulant_stack(z, modality_slices, objective_weights, xp=xp)
    return jade_rotation(
        z, stack=stack, schedule_seed=schedule_seed, use_gpu=use_gpu,
        max_sweeps=max_sweeps, threshold=threshold,
    )


def _selector_indices(sel, n_features):
    if isinstance(sel, slice):
        return np.arange(*sel.indices(n_features), dtype=np.int64)
    arr = np.asarray(sel)
    if arr.dtype == bool:
        return np.flatnonzero(arr)
    return arr.astype(np.int64)


def schedule_stability(scores, components, *, seeds=(1, 2, 3, 4, 5), use_gpu=True,
                       max_sweeps=600, threshold=None, modality_slices=None,
                       objective_weights=None, reference=None):
    """Worst matched |r| of each base component over permuted Jacobi schedules.

    The cumulant stack is built once (using the modality-balanced objective
    when ``modality_slices`` is provided); each schedule only re-runs the
    Jacobi stage. Matching is on cell activities, which is what downstream
    analyses consume.
    """
    P = np.asarray(components, np.float64)
    Zc = np.asarray(scores, np.float64)
    Zc = Zc - Zc.mean(0)
    white = whiten_loadings(P)
    z = white["K"] @ white["x"]
    W0, base_diag, stack = _jade_with_objective(
        z, modality_slices=modality_slices, objective_weights=objective_weights,
        use_gpu=use_gpu, max_sweeps=max_sweeps, threshold=threshold,
    )
    base = (
        np.asarray(reference, np.float64)
        if reference is not None
        else _activities(Zc, white["K_inv"], W0)
    )
    r = P.shape[0]
    worst = np.full(r, np.inf)
    records = []
    for seed in seeds:
        W, diag, _ = jade_rotation(z, stack=stack, schedule_seed=seed, use_gpu=use_gpu,
                                   max_sweeps=max_sweeps, threshold=threshold)
        alt = _activities(Zc, white["K_inv"], W)
        i, _, corr = matched_columns(base, alt)
        worst[i] = np.minimum(worst[i], corr)
        records.append({"schedule_seed": int(seed), "criterion": diag["criterion"],
                        "sweeps": diag["sweeps"], "converged": diag["converged"],
                        "median_matched_abs_r": float(np.median(corr))})
    return {"worst_abs_r": worst, "base_criterion": base_diag["criterion"],
            "schedules": records, "n_unstable_0.99": int((worst <= 0.99).sum())}


def restart_stability(scores, components, *, seeds=(1, 2, 3, 4), base_seed=0,
                      max_iter=1000, tol=1e-7, **unused):
    """Worst matched |r| of each base component over Picard optimiser restarts.

    The Picard analogue of :func:`schedule_stability`: the whitening and the
    feasible source set are fixed, only the random start moves. A component
    that moves is a second stationary point of the tanh likelihood, so the
    criterion of each restart is reported beside the agreement -- a restart
    that scores HIGHER than the base fit means the stored basis is not the
    best one found. ``unused`` swallows the JADE-only knobs so the caller can
    pass one common kwargs dict.
    """
    P = np.asarray(components, np.float64)
    Zc = np.asarray(scores, np.float64)
    Zc = Zc - Zc.mean(0)
    white = whiten_loadings(P)
    z = white["K"] @ white["x"]
    W0, base_diag = picard_rotation(z, seed=base_seed, max_iter=max_iter, tol=tol)
    base = _activities(Zc, white["K_inv"], W0)
    worst = np.full(P.shape[0], np.inf)
    records = []
    for seed in seeds:
        W, diag = picard_rotation(z, seed=seed, max_iter=max_iter, tol=tol)
        alt = _activities(Zc, white["K_inv"], W)
        i, _, corr = matched_columns(base, alt)
        worst[i] = np.minimum(worst[i], corr)
        records.append({"seed": int(seed), "criterion": diag["criterion"],
                        "n_iter": diag["n_iter"], "converged": diag["converged"],
                        "median_matched_abs_r": float(np.median(corr))})
    return {"worst_abs_r": worst, "base_criterion": base_diag["criterion"],
            "base_seed": int(base_seed), "restarts": records,
            "n_unstable_0.99": int((worst <= 0.99).sum()),
            "best_criterion_is_base": all(
                entry["criterion"] <= base_diag["criterion"] + 1e-9 for entry in records)}


def feature_bootstrap_stability(scores, components, *, n_bootstraps=10, seed=0,
                                use_gpu=True, max_sweeps=600, threshold=None,
                                reference=None, return_activities=False, out=None,
                                modality_slices=None, objective_weights=None):
    """Worst matched |r| of each component over feature-resampled refits.

    Refit ``b`` draws ``rng.integers(0, N, N)`` feature columns from
    ``np.random.default_rng(seed)`` (stratified per modality when
    ``modality_slices`` is provided, preserving the balanced-JADE objective),
    so ``n_bootstraps`` refits are the first ``n_bootstraps`` of one fixed
    sequence and a longer run extends a shorter one.

    ``reference`` (n, r) is what refits are matched against; by default the
    base fit on all features (same columns as ``tl.gica``). Pass the stored
    activities to match against them.

    ``return_activities`` also returns ``refit_activities`` (B, n, r) float32:
    refit ``b``'s column matched to reference column ``k`` sits at ``[b, :, k]``,
    standardised to unit SD and signed to correlate positively with it. ``out``
    (a path, or a writable (B, n, r) array) receives them instead of RAM; a
    path is opened as a ``.npy`` memmap. Also returned: ``matched_abs_r``
    (B, r) and ``matched_column`` (B, r), the refit column placed at slot ``k``.
    """
    P = np.asarray(components, np.float64)
    Zc = np.asarray(scores, np.float64)
    Zc = Zc - Zc.mean(0)
    if reference is None:
        white = whiten_loadings(P)
        W0, _, _ = _jade_with_objective(
            white["K"] @ white["x"], modality_slices=modality_slices,
            objective_weights=objective_weights, use_gpu=use_gpu,
            max_sweeps=max_sweeps, threshold=threshold,
        )
        reference = _activities(Zc, white["K_inv"], W0)
    reference = np.asarray(reference, np.float64)
    r, n_features = P.shape
    mod_idx = None
    boot_slices = None
    if modality_slices is not None:
        mod_idx = {m: _selector_indices(sel, n_features) for m, sel in modality_slices.items()}
        boot_slices = {}
        offset = 0
        for m, idx in mod_idx.items():
            boot_slices[m] = slice(offset, offset + idx.size)
            offset += idx.size
    keep = return_activities or out is not None
    store = None
    if keep:
        shape = (int(n_bootstraps), Zc.shape[0], r)
        if out is None:
            store = np.empty(shape, np.float32)
        elif isinstance(out, (str, bytes)) or hasattr(out, "__fspath__"):
            store = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=shape)
        else:
            store = out
            if tuple(store.shape) != shape:
                raise ValueError(f"out has shape {tuple(store.shape)}, expected {shape}")
    ref_c = reference - reference.mean(0)
    rng = np.random.default_rng(seed)
    worst = np.full(r, np.inf)
    medians, matched_r, matched_col = [], [], []
    for b in range(n_bootstraps):
        if mod_idx is not None:
            cols = np.concatenate([
                idx[rng.integers(0, idx.size, idx.size)] for idx in mod_idx.values()
            ])
        else:
            cols = rng.integers(0, n_features, n_features)
        w = whiten_loadings(P[:, cols])
        W, _, _ = _jade_with_objective(
            w["K"] @ w["x"], modality_slices=boot_slices,
            objective_weights=objective_weights, use_gpu=use_gpu,
            max_sweeps=max_sweeps, threshold=threshold,
        )
        alt = _activities(Zc, w["K_inv"], W)
        i, j, corr = matched_columns(reference, alt)
        worst[i] = np.minimum(worst[i], corr)
        medians.append(float(np.median(corr)))
        slot = np.empty(r, np.int64); slot[i] = j
        rr = np.empty(r); rr[i] = corr
        matched_r.append(rr); matched_col.append(slot)
        if keep:
            a = alt[:, slot] - alt[:, slot].mean(0)
            a /= np.maximum(a.std(0), 1e-300)
            a *= np.where((a * ref_c).sum(0) < 0, -1.0, 1.0)
            store[b] = a.astype(np.float32)
    result = {"worst_abs_r": worst, "bootstrap_median_abs_r": medians,
              "n_bootstraps": int(n_bootstraps), "seed": int(seed),
              "axis": "features",
              "matched_abs_r": np.array(matched_r).reshape(-1, r),
              "matched_column": np.array(matched_col, dtype=np.int64).reshape(-1, r)}
    if keep:
        if hasattr(store, "flush"):
            store.flush()
        result["refit_activities"] = store
    return result


def cell_bootstrap_stability(
    refit_fn,
    reference,
    *,
    n_bootstraps=10,
    seed=0,
    return_activities=False,
    out=None,
):
    """Worst matched |r| of each component over cell-resampled full-pipeline refits.

    Parameters
    ----------
    refit_fn : callable
        ``refit_fn(cell_idx, draw_seed)`` returns ``(n_cells, r)`` activities of
        the *original* cohort projected through the bootstrap-fitted basis
        learned on ``cell_idx``.
    reference : ndarray of shape ``(n_cells, r)``
        Stored gICA activities to match each bootstrap refit against.
    """
    reference = np.asarray(reference, dtype=np.float64)
    n_cells, r = reference.shape
    keep = return_activities or out is not None
    store = None
    if keep:
        shape = (int(n_bootstraps), n_cells, r)
        if out is None:
            store = np.empty(shape, np.float32)
        elif isinstance(out, (str, bytes)) or hasattr(out, "__fspath__"):
            store = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=shape)
        else:
            store = out
            if tuple(store.shape) != shape:
                raise ValueError(f"out has shape {tuple(store.shape)}, expected {shape}")
    ref_c = reference - reference.mean(0)
    rng = np.random.default_rng(int(seed))
    worst = np.full(r, np.inf)
    medians, matched_r, matched_col = [], [], []
    for b in range(int(n_bootstraps)):
        cell_idx = rng.integers(0, n_cells, size=n_cells)
        alt = np.asarray(refit_fn(cell_idx, int(seed) + b + 1), dtype=np.float64)
        if alt.shape != reference.shape:
            raise RuntimeError(
                f"cell bootstrap draw {b} returned activities of shape {alt.shape}, "
                f"expected {reference.shape} (rank-deficient PCA/ICA draw)"
            )
        i, j, corr = matched_columns(reference, alt)
        worst[i] = np.minimum(worst[i], corr)
        medians.append(float(np.median(corr)))
        slot = np.empty(r, np.int64)
        slot[i] = j
        rr = np.empty(r)
        rr[i] = corr
        matched_r.append(rr)
        matched_col.append(slot)
        if keep:
            a = alt[:, slot] - alt[:, slot].mean(0)
            a /= np.maximum(a.std(0), 1e-300)
            a *= np.where((a * ref_c).sum(0) < 0, -1.0, 1.0)
            store[b] = a.astype(np.float32)
    result = {
        "worst_abs_r": worst,
        "bootstrap_median_abs_r": medians,
        "n_bootstraps": int(n_bootstraps),
        "seed": int(seed),
        "axis": "cells",
        "matched_abs_r": np.array(matched_r).reshape(-1, r),
        "matched_column": np.array(matched_col, dtype=np.int64).reshape(-1, r),
    }
    if keep:
        if hasattr(store, "flush"):
            store.flush()
        result["refit_activities"] = store
    return result


def _orthonormal(x, xp):
    q, _ = xp.linalg.qr(x - x.mean(-2, keepdims=True))
    return q


def group_recovery(reference, refit_activities, groups, *, gate=0.9, use_gpu=True):
    """Recovery of each group's joint span over refits.

    ``refit_activities`` (B, n, r) with columns matched to ``reference`` (n, r),
    as returned by :func:`feature_bootstrap_stability`. For group ``g`` and
    refit ``b`` the statistic is the smallest canonical correlation between
    ``reference[:, g]`` and ``refit_activities[b][:, g]``: the group's worst
    direction. It equals the axis |r| for a single component, so a group and
    its members are read on one scale. Refits are processed one at a time on
    the device, so a memmapped stack is never loaded whole.

    Returns one record per group: ``members``, ``per_refit``, ``worst``,
    ``median``, ``below_gate`` (refits under ``gate``).
    """
    xp, _ = array_module(use_gpu)
    r = np.asarray(reference).shape[1]
    groups = [list(map(int, g)) for g in groups]
    for g in groups:
        if len(g) == 0:
            raise ValueError("each group must contain at least one component index")
        if len(set(g)) != len(g):
            raise ValueError(f"group {g!r} contains duplicate component indices")
        if min(g) < 0 or max(g) >= r:
            raise IndexError(f"group {g!r} out of range for r={r}")
    ref = xp.asarray(np.asarray(reference, np.float64))
    uniq_keys = list(dict.fromkeys(tuple(g) for g in groups))
    q_ref = {key: _orthonormal(ref[:, list(key)], xp) for key in uniq_keys}
    values = {key: [] for key in uniq_keys}
    for b in range(len(refit_activities)):
        alt = xp.asarray(np.asarray(refit_activities[b], np.float64))
        for key in uniq_keys:
            qb = _orthonormal(alt[:, list(key)], xp)
            sv = xp.linalg.svd(q_ref[key].T @ qb, compute_uv=False)
            values[key].append(float(sv.min()))
    records = []
    for g in groups:
        v = np.asarray(values[tuple(g)])
        records.append({"members": g, "per_refit": v, "worst": float(v.min()),
                        "median": float(np.median(v)), "below_gate": int((v < gate).sum())})
    return records


def alternating_blocks(position, block_size, group=None):
    """Boolean half-mask: alternating ``block_size`` windows of ``position``.

    ``group`` (e.g. chromosome) offsets the alternation so the parity does not
    line up across groups. Adjacent features land in the same half, so a
    spatially smooth signal (copy number along the genome) is present in both
    halves while local noise is not shared.
    """
    position = np.asarray(position, np.int64)
    code = np.zeros(position.shape[0], np.int64)
    if group is not None:
        _, code = np.unique(np.asarray(group), return_inverse=True)
    return ((position // int(block_size)) + code) % 2 == 0


def _best_of_schedules(z_half, schedules, use_gpu, max_sweeps, threshold,
                       modality_slices=None, objective_weights=None):
    """Fit one feature half under several schedules; keep the best criterion."""
    stack = None
    best_W, best_crit = None, -np.inf
    for seed in schedules:
        W, diag, stack = _jade_with_objective(
            z_half, modality_slices=modality_slices, objective_weights=objective_weights,
            schedule_seed=seed, use_gpu=use_gpu, max_sweeps=max_sweeps,
            threshold=threshold, stack=stack,
        )
        if diag["criterion"] > best_crit:
            best_W, best_crit = W, diag["criterion"]
    return best_W, best_crit


def split_half_stability(scores, components, mask, *, schedules=(None, 1, 2), use_gpu=True,
                         max_sweeps=600, threshold=None, modality_slices=None,
                         objective_weights=None, reference_W=None, reference_K=None,
                         reference_mean=None):
    """Per-axis agreement of two half-feature fits with the full fit.

    Whitening is fixed from all features (or from ``reference_K`` /
    ``reference_mean`` when matching against a stored fit), so the halves live
    in the same coordinates as the base fit and the source correlation between
    two fits is exactly ``W_a @ W_b.T``. Each half is fitted under several
    schedules (using the modality-balanced objective when ``modality_slices``
    is provided) and the fit with the largest JADE criterion is kept. Returned
    per base axis: the matched |cos| against half A, against half B, and their
    minimum; plus the direct A-vs-B agreement. Pass ``reference_W`` alongside
    ``reference_K`` / ``reference_mean`` to anchor alignment to the exact
    stored rotation (preserving component ordering across non-default
    schedules and feature reorderings).
    """
    mask = np.asarray(mask, bool)
    P = np.asarray(components, np.float64)
    n_features = P.shape[1]
    if mask.shape != (n_features,):
        raise ValueError("mask needs one boolean per feature")
    if reference_K is not None:
        K = np.asarray(reference_K, np.float64)
        mean = (
            np.asarray(reference_mean, np.float64)
            if reference_mean is not None
            else P.mean(1)
        )
        z = K @ (P - mean[:, None])
    else:
        white = whiten_loadings(P)
        z = white["K"] @ white["x"]
    if reference_W is not None:
        W0 = np.asarray(reference_W, np.float64)
    else:
        W0, _, _ = _jade_with_objective(
            z, modality_slices=modality_slices, objective_weights=objective_weights,
            use_gpu=use_gpu, max_sweeps=max_sweeps, threshold=threshold,
        )
    mod_masks = None
    if modality_slices is not None:
        mod_masks = {}
        for m, sel in modality_slices.items():
            mm = np.zeros(n_features, dtype=bool)
            mm[_selector_indices(sel, n_features)] = True
            mod_masks[m] = mm
    out = {"n_half_a": int(mask.sum()), "n_half_b": int((~mask).sum())}
    halves = {}
    for name, half in (("a", mask), ("b", ~mask)):
        half_slices = (
            {m: mm[half] for m, mm in mod_masks.items()} if mod_masks is not None else None
        )
        W, crit = _best_of_schedules(
            z[:, half], schedules, use_gpu, max_sweeps, threshold,
            modality_slices=half_slices, objective_weights=objective_weights,
        )
        Q = np.abs(W0 @ W.T)                       # base sources x half sources
        i, j = linear_sum_assignment(-Q)
        cos = np.empty(P.shape[0])
        cos[i] = Q[i, j]
        halves[name] = (W, cos)
        out[f"abs_cos_{name}"] = cos
        out[f"criterion_{name}"] = crit
    out["abs_cos_min"] = np.minimum(halves["a"][1], halves["b"][1])
    Qab = np.abs(halves["a"][0] @ halves["b"][0].T)
    i, j = linear_sum_assignment(-Qab)
    out["abs_cos_a_vs_b_matched"] = Qab[i, j]
    return out
