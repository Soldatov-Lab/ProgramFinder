"""Residual PCA, feature-space ICA and its reliability, on AnnData.

    pf.pp.residual_null(adata, model="bernoulli", depth_key="n_unique")
    pf.tl.pca(adata, n_comps=100)
    pf.tl.gica(adata, n_comps=50, contrast="jade")
    pf.tl.gica_stability(adata, schedules=range(1, 6), bootstraps=20)
    pf.pl.stability_map(adata)

Results follow the scanpy layout: cell-side matrices in ``.obsm``, feature-side
matrices in ``.varm`` (features x components), parameters and diagnostics in
``.uns``.
"""

from __future__ import annotations

import time

import numpy as np

from .. import _ic_map, _joint, _pca, _stability
from .._backend import _backend, resolve_device, to_host
from .._basis import CONTRASTS, feature_ica
from ..pp import residual_operator

__all__ = ["pca", "gica", "gica_stability"]


# --------------------------------------------------------------------------
# residual PCA
# --------------------------------------------------------------------------

def pca(adata, n_comps=50, *, oversample=20, n_power=10, method="krylov",
        ritz_warn_tol=0.05, seed=0, use_key="pf_residual", key_added="pf_pca",
        device="auto", probe_blocks=4, probe_width=2048, check_seed=None,
        centring_tol=1e-3, copy=False):
    """Matrix-free centred randomized PCA of the recorded residual.

    Uses Randomized Block Krylov (``method="krylov"``, default) with CGS2 block
    re-orthogonalization or subspace power iteration (``method="power"``).

    Stores
    ------
    - ``adata.obsm[f"X_{key_added}"]``: ``(cells, rank)`` scores (up to ``n_comps``)
    - ``adata.varm[f"{key_added}_components"]``: ``(features, rank)`` loadings
    - ``adata.var[f"{key_added}_mean"]``: column means of the residual
    - ``adata.uns[key_added]``: ``variance``, ``variance_ratio``,
      ``singular_values``, ``params`` and ``provenance`` (centring residual,
      feature-block probe errors, global score invariant, per-PC Ritz
      residuals ``ritz_residual_per_pc`` / ``ritz_residual_max`` /
      ``ritz_residual_tail_median`` over the trailing quarter of returned PCs,
      and agreement between two independent sketches when ``check_seed`` is given)

    ``probe_blocks=0`` skips the feature-block provenance probe (it needs the
    depth-binned null). ``check_seed`` runs a second sketch with another
    Gaussian seed and records how well the two agree, which bounds the sketch
    variance; the first sketch is the one stored. If ``ritz_warn_tol`` is not
    ``None`` (set ``None`` to disable) and ``ritz_residual_max > ritz_warn_tol``,
    emits a ``UserWarning``.
    """
    _pca.validate_method(method)
    _pca.validate_ritz_warn_tol(ritz_warn_tol)
    adata = adata.copy() if copy else adata
    started = time.time()
    device = resolve_device(device)
    operator = residual_operator(adata, key=use_key, device=device)
    xp, _ = _backend(operator.device)
    n_cells = operator.shape[0]

    total_sumsq = float(np.asarray(to_host(operator.column_sumsq(), xp), np.float64).sum())
    centred = _pca.CentredOperator(operator)
    mean = np.asarray(to_host(centred.mean, xp), np.float64)
    total_variance = (total_sumsq - n_cells * float((mean ** 2).sum())) / (n_cells - 1)
    centring = _pca.centring_residual(centred, xp)
    if centring > centring_tol:
        raise FloatingPointError(
            f"explicit mean-centring left {centring:.2e} of the column mean behind; the "
            "PCA would spend a direction on the mean")
    provenance = {"centring_residual": centring, "total_centred_variance": total_variance}

    if probe_blocks and getattr(operator, "depth_bins", None) is not None:
        blocks = _pca.block_probe_error(operator, xp, n_blocks=probe_blocks,
                                        width=probe_width, seed=seed)
        provenance["block_probe_worst_relative_error"] = max(
            entry["relative_error"] for entry in blocks)
        provenance["block_probes"] = blocks

    result = _pca.randomized_pca(centred, n_comps, oversample=oversample, n_power=n_power,
                                 seed=seed, xp=xp, total_variance=total_variance,
                                 method=method)
    if check_seed is not None:
        other = _pca.randomized_pca(centred, n_comps, oversample=oversample,
                                    n_power=n_power, seed=check_seed, xp=xp,
                                    total_variance=total_variance, method=result["method"])
        provenance["independent_sketch_agreement"] = {
            "method": other["method"],
            **_pca.subspace_agreement(result["scores"], other["scores"]),
        }
        del other
    ritz = _pca.score_invariant_metrics(
        operator, result["components"], result["scores"], xp, mean=mean
    )
    provenance.update(ritz)
    _pca.warn_ritz_residuals(
        ritz, ritz_warn_tol, method=result["method"], n_power=n_power, oversample=oversample
    )

    adata.obsm[f"X_{key_added}"] = result["scores"]
    adata.varm[f"{key_added}_components"] = np.ascontiguousarray(result["components"].T)
    adata.var[f"{key_added}_mean"] = mean
    adata.uns[key_added] = {
        "variance": result["explained_variance"],
        "variance_ratio": result["explained_variance_ratio"],
        "singular_values": result["singular_values"],
        "sketch_singular_values": result["sketch_singular_values"],
        "params": {"n_comps": int(result["scores"].shape[1]), "oversample": int(oversample),
                   "sketch_rank": result["sketch_rank"], "n_power": int(n_power),
                   "pca_method": result["method"],
                   "seed": int(seed), "use_key": use_key, "device": operator.device,
                   "residual": getattr(operator, "residual", "pearson"),
                   "clip": operator.clip, "n_clipped": operator.n_clipped,
                   "method": "matrix-free randomized PCA, explicit mean-centring"},
        "provenance": provenance,
        "runtime_s": round(time.time() - started, 2),
    }
    if hasattr(xp, "get_default_memory_pool"):
        xp.get_default_memory_pool().free_all_blocks()
    return adata if copy else None


# --------------------------------------------------------------------------
# feature-space ICA
# --------------------------------------------------------------------------

def _span(adata, use_key, n_comps):
    scores_key = f"X_{use_key}"
    if scores_key not in adata.obsm or f"{use_key}_components" not in adata.varm:
        raise KeyError(f"no PCA under {use_key!r}; run tl.pca first")
    scores = np.asarray(adata.obsm[scores_key], np.float64)
    components = np.asarray(adata.varm[f"{use_key}_components"], np.float64).T
    available = scores.shape[1]
    n_comps = available if n_comps is None else int(n_comps)
    if n_comps > available:
        raise ValueError(f"n_comps={n_comps} exceeds the {available} stored components")
    return scores[:, :n_comps], components[:n_comps]


def _resolve_modality_slices(adata, use_key, modality_weights):
    if modality_weights is None:
        return None, None
    if use_key not in adata.uns:
        raise KeyError(
            f"modality_weights requires adata.uns[{use_key!r}]; run tl.joint_pca first"
        )
    jp = adata.uns[use_key]
    if "modality" in adata.var:
        mods = np.asarray(adata.var["modality"], dtype=str)
        names = (
            [str(m) for m in jp["modalities"]]
            if "modalities" in jp
            else list(dict.fromkeys(mods.tolist()))
        )
        slices = {m: mods == m for m in names}
        unknown = set(mods.tolist()) - set(names)
        if unknown:
            raise ValueError(
                f"adata.var['modality'] contains unexpected modalities {sorted(unknown)!r}"
            )
    elif "feature_offsets" in jp:
        offsets = jp["feature_offsets"]
        slices = {str(m): slice(int(bounds[0]), int(bounds[1])) for m, bounds in offsets.items()}
    else:
        raise KeyError(
            f"modality_weights requires var['modality'] or feature_offsets under "
            f"adata.uns[{use_key!r}]; run tl.joint_pca first"
        )
    if modality_weights == "balanced":
        obj_w = {m: 1.0 / len(slices) for m in slices}
    elif isinstance(modality_weights, dict):
        missing = [m for m in slices if m not in modality_weights]
        if missing:
            raise ValueError(f"modality_weights missing modalities {missing!r}")
        obj_w = {m: float(modality_weights[m]) for m in slices}
    else:
        raise ValueError(
            "modality_weights must be None, 'balanced', or a dict of positive weights summing to 1"
        )
    return slices, obj_w


def gica(adata, n_comps=None, *, contrast="jade", use_key="pf_pca", key_added="pf_gica",
         modality_weights=None, device="auto", max_sweeps=600, threshold=None,
         schedule_seed=None, seed=0, max_iter=1000, tol=1e-7, copy=False):
    """Feature-space ICA of the leading ``n_comps`` residual PCs.

    For an exact ordered decomposition the leading prefix of a rank-100 PCA is
    the rank-``n_comps`` PCA, so one ``tl.pca`` at the largest rank serves a
    whole rank sweep. For the randomized path that nesting is a property of the
    sketch; check it with ``check_seed`` in ``tl.pca`` before relying on it.

    On a joint multi-modal PCA (``tl.joint_pca``), pass
    ``modality_weights="balanced"`` (or ``{"rna": 0.5, "atac": 0.5}``) to run
    modality-balanced JADE, which normalizes each modality's fourth-order
    cumulant stack to unit Frobenius norm before joint diagonalisation on the
    shared whitening ``K``.

    Stores
    ------
    - ``adata.obsm[f"X_{key_added}"]``: ``(cells, r)`` activities, unit SD, positive skew
    - ``adata.varm[f"{key_added}_loadings"]``: ``(features, r)`` loadings
    - ``adata.uns[key_added]``: ``contrast``, ``W``, ``K``, ``K_inv``,
      ``score_to_activity``, ``feature_to_source``, ``scale``, ``sign``,
      ``excess_kurtosis``, ``diagnostics``, ``params``
    """
    if contrast not in CONTRASTS:
        raise ValueError(f"contrast must be one of {CONTRASTS}, got {contrast!r}")
    adata = adata.copy() if copy else adata
    device = resolve_device(device)
    scores, components = _span(adata, use_key, n_comps)
    mod_slices, obj_weights = _resolve_modality_slices(adata, use_key, modality_weights)
    fit = feature_ica(scores, components, contrast=contrast, use_gpu=(device == "gpu"),
                      max_sweeps=max_sweeps, threshold=threshold,
                      schedule_seed=schedule_seed, seed=seed, max_iter=max_iter, tol=tol,
                      modality_slices=mod_slices, objective_weights=obj_weights)
    adata.obsm[f"X_{key_added}"] = fit["activities"].astype(np.float32)
    adata.varm[f"{key_added}_loadings"] = np.ascontiguousarray(
        fit["loadings"].T.astype(np.float32))
    adata.uns[key_added] = {
        "contrast": contrast,
        "W": fit["W"], "K": fit["K"], "K_inv": fit["K_inv"],
        "feature_mean": fit["feature_mean"],
        "whitening_eigenvalues": fit["whitening_eigenvalues"],
        "scale": fit["scale"], "sign": fit["sign"],
        "score_to_activity": fit["score_to_activity"],
        "feature_to_source": fit["feature_to_source"],
        "excess_kurtosis": fit["excess_kurtosis"],
        "reconstruction_relative_error": fit["reconstruction_relative_error"],
        "diagnostics": fit["diagnostics"],
        "params": {"n_comps": int(components.shape[0]), "use_key": use_key,
                   "modality_weights": obj_weights,
                   "max_sweeps": int(max_sweeps), "threshold": threshold,
                   "schedule_seed": schedule_seed, "seed": int(seed),
                   "max_iter": int(max_iter), "tol": float(tol),
                   "device": "cpu" if contrast == "picard" else device},
    }
    return adata if copy else None


def _make_cell_bootstrap_refit_fn(
    adata, *, spec, use_key, n_comps, contrast, mod_slices, obj_weights, adatas, device
):
    """Build ``refit_fn(cell_idx, draw_seed) -> (n_cells, r)`` for cell bootstrapping."""
    from .joint import _fit_centred_operator, _resolve_modality_spec, _validate_aligned_adatas

    xp, _ = _backend(device)
    use_gpu = device == "gpu"
    gica_params = spec["params"]
    ica_kw = dict(
        contrast=contrast,
        use_gpu=use_gpu,
        max_sweeps=int(gica_params["max_sweeps"]),
        threshold=gica_params["threshold"],
        schedule_seed=gica_params.get("schedule_seed"),
        max_iter=int(gica_params["max_iter"]),
        tol=float(gica_params["tol"]),
        modality_slices=mod_slices,
        objective_weights=obj_weights,
    )

    pca_spec = adata.uns.get(use_key, {})
    pca_params = pca_spec.get("params", {})
    oversample = int(pca_params.get("oversample", 20))
    n_power = int(pca_params.get("n_power", 10))
    pca_method = str(pca_params.get("pca_method", "krylov"))

    is_joint = "modalities" in pca_spec
    if is_joint:
        if adatas is None:
            raise ValueError(
                "bootstrap_axis='cells' on a joint PCA/gICA fit requires passing "
                "adatas={modality: AnnData, ...} with the raw counts for each modality"
            )
        names = [str(m) for m in pca_spec["modalities"]]
        missing = [m for m in names if m not in adatas]
        if missing:
            raise KeyError(f"adatas missing modalities {missing!r} from {use_key!r}")
        _validate_aligned_adatas({m: adatas[m] for m in names})
        rk_map = pca_params.get("residual_key", {})
        if isinstance(rk_map, str):
            rk_map = {m: rk_map for m in names}
        mod_specs = {
            m: _resolve_modality_spec(adatas[m], residual_key=rk_map.get(m, "pf_residual"))
            for m in names
        }
        block_weights = {m: float(pca_spec["weights"][m]) for m in names}
        full_blocks = [
            _pca.CentredOperator(
                residual_operator(adatas[m], key=rk_map.get(m, "pf_residual"), device=device)
            )
            for m in names
        ]
        full_op = _joint.StackedOperator(
            full_blocks, [block_weights[m] for m in names], names=names
        )

        def refit_fn(cell_idx, draw_seed):
            boot_blocks = []
            for m in names:
                ms = mod_specs[m]
                boot_blocks.append(
                    _fit_centred_operator(
                        ms["counts"][cell_idx],
                        ms["depth"][cell_idx],
                        model=ms["model"],
                        residual=ms["residual"],
                        clip=ms["clip"],
                        depth_bins=ms["depth_bins"],
                        block_size=ms["block_size"],
                        dispersion=ms["dispersion"],
                        device=device,
                    )
                )
            boot_stack = _joint.StackedOperator(
                boot_blocks, [block_weights[m] for m in names], names=names
            )
            pca_b = _pca.randomized_pca(
                boot_stack,
                n_comps,
                oversample=oversample,
                n_power=n_power,
                seed=draw_seed,
                xp=xp,
                method=pca_method,
            )
            P_b = np.asarray(pca_b["components"], dtype=np.float64)
            V = xp.asarray(P_b.T, dtype=xp.float32)
            Z_orig = np.asarray(to_host(full_op.matmat(V), xp), dtype=np.float64)
            fit_b = feature_ica(Z_orig, P_b, seed=draw_seed, **ica_kw)
            return fit_b["activities"]

        return refit_fn

    # Unimodal cell bootstrap
    res_key = str(pca_params.get("use_key", "pf_residual"))
    ms = _resolve_modality_spec(adata, residual_key=res_key)
    full_op = _pca.CentredOperator(residual_operator(adata, key=res_key, device=device))

    def refit_fn(cell_idx, draw_seed):
        boot_op = _fit_centred_operator(
            ms["counts"][cell_idx],
            ms["depth"][cell_idx],
            model=ms["model"],
            residual=ms["residual"],
            clip=ms["clip"],
            depth_bins=ms["depth_bins"],
            block_size=ms["block_size"],
            dispersion=ms["dispersion"],
            device=device,
        )
        pca_b = _pca.randomized_pca(
            boot_op,
            n_comps,
            oversample=oversample,
            n_power=n_power,
            seed=draw_seed,
            xp=xp,
            method=pca_method,
        )
        P_b = np.asarray(pca_b["components"], dtype=np.float64)
        V = xp.asarray(P_b.T, dtype=xp.float32)
        Z_orig = np.asarray(to_host(full_op.matmat(V), xp), dtype=np.float64)
        fit_b = feature_ica(Z_orig, P_b, seed=draw_seed, **ica_kw)
        return fit_b["activities"]

    return refit_fn


def gica_stability(
    adata,
    *,
    key="pf_gica",
    adatas=None,
    schedules=(1, 2, 3, 4, 5),
    bootstraps=0,
    bootstrap_axis="features",
    split_mask=None,
    split_schedules=(None, 1, 2),
    seed=0,
    device="auto",
    min_support=100,
    stable_r=0.99,
    build_map=True,
    n_neighbors=15,
    leiden_resolution=1.0,
    bridge_min_edges=None,
    fa2_max_iter=200,
    fa2_backend="auto",
    groups=None,
    group_gate=0.9,
    max_below_fraction=0.10,
    keep_refits=None,
    copy=False,
):
    """Reliability of stored gICA components and IC stability map; results in ``uns[key]["stability"]``.

    Combines effective cell support (IPR), optimiser checks (permuted Jacobi
    ``schedules`` for JADE or random ``restarts`` for Picard), optional
    fixed-whitening feature ``split_mask`` checks, and **bootstrap refits**
    along either features or cells:

    - ``bootstrap_axis="features"`` (default, fast, JADE): resamples features
      with replacement on the fixed PCA span (stratified per modality for
      modality-balanced multiome fits) and refits whitening + JADE.
    - ``bootstrap_axis="cells"`` (JADE or Picard, unimodal or multiome):
      resamples cells with replacement, refits residual null + centred PCA +
      gICA per draw, and projects the full cohort through each refit's
      loadings (pass ``adatas={"rna": rna, "atac": atac}`` for joint fits).

    When ``bootstraps > 0`` and ``build_map=True`` (default), constructs the
    **IC stability map** across all ``bootstraps * r`` refit ICs:

    1. Undirected union ``k``-NN graph weighted by ``|Pearson r|`` of cell activities.
    2. Deterministic Leiden clustering (``igraph`` + ``leidenalg``, with a
       pure-NumPy greedy modularity fallback when those packages are absent).
    3. Connected components of clusters joined by at least ``bridge_min_edges``
       inter-cluster bridge edges (plus multi-program merged/ring clusters),
       scored for joint subspace recovery against ``group_gate`` to assign
       each component a ``verdict`` (``"axis"``, ``"group"``, ``"unresolved"``,
       or ``"low support"``).
    4. 2-D **ForceAtlas2** embedding (``cugraph`` on GPU when RAPIDS is
       installed, or the built-in vectorized NumPy / CuPy ForceAtlas2 solver),
       plotted with :func:`programfinder.pl.stability_map`.

    Passing an explicit ``groups`` list of index lists scores those custom
    groups in place of the automatic connected-component groups.
    ``keep_refits`` (a ``.npy`` path) saves the matched refit activities
    ``(bootstraps, cells, components)`` on disk instead of discarding them.
    """
    if bootstrap_axis not in ("features", "cells"):
        raise ValueError(
            f"bootstrap_axis must be 'features' or 'cells', got {bootstrap_axis!r}"
        )
    adata = adata.copy() if copy else adata
    if key not in adata.uns:
        raise KeyError(f"adata.uns[{key!r}] not found; run tl.gica first")
    spec = adata.uns[key]
    contrast = spec["contrast"]
    if contrast not in CONTRASTS:
        raise ValueError(f"unknown stored contrast {contrast!r}")
    if isinstance(groups, str):
        raise ValueError(
            f"groups={groups!r} is no longer supported (tl.gica_dependence was replaced "
            "by the bootstrap IC kNN / Leiden / ForceAtlas2 connected-component map). "
            "Pass bootstraps > 0 with build_map=True (default), or pass an explicit "
            "list of component-index lists."
        )
    if groups is not None and not bootstraps:
        raise ValueError("groups are scored on bootstrap refits; pass bootstraps > 0")

    device = resolve_device(device)
    use_gpu = device == "gpu"
    params = spec["params"]
    scores, components = _span(adata, params["use_key"], params["n_comps"])
    mod_slices, obj_weights = _resolve_modality_slices(
        adata, params["use_key"], params.get("modality_weights")
    )
    common = dict(
        use_gpu=use_gpu,
        max_sweeps=int(params["max_sweeps"]),
        threshold=params["threshold"],
    )
    bal_kw = dict(modality_slices=mod_slices, objective_weights=obj_weights)
    activities = np.asarray(adata.obsm[f"X_{key}"], np.float64)
    out = {
        "effective_support": _stability.effective_support(activities),
        "min_support": int(min_support),
        "stable_r": float(stable_r),
        "contrast": contrast,
    }
    stable = out["effective_support"] >= min_support

    if schedules:
        if contrast == "jade":
            sched = _stability.schedule_stability(
                scores, components, seeds=tuple(schedules),
                reference=activities, **common, **bal_kw,
            )
            out["schedule"] = sched
        else:
            sched = _stability.restart_stability(
                scores, components, seeds=tuple(schedules),
                base_seed=int(params.get("seed", 0)),
                max_iter=int(params.get("max_iter", 1000)),
                tol=float(params.get("tol", 1e-7)),
            )
            out["restart"] = sched
        stable &= sched["worst_abs_r"] > stable_r

    if split_mask is not None and contrast != "jade":
        raise NotImplementedError(
            "the split-half check is defined for the jade contrast only. "
            f"Pass split_mask=None for contrast={contrast!r}."
        )
    if bootstraps and bootstrap_axis == "features" and contrast != "jade":
        raise NotImplementedError(
            "feature bootstrapping is defined for contrast='jade' only; use "
            "bootstrap_axis='cells' for contrast='picard'."
        )

    if bootstraps:
        need_refits = bool(build_map) or groups is not None
        if bootstrap_axis == "features":
            boot = _stability.feature_bootstrap_stability(
                scores, components, n_bootstraps=int(bootstraps), seed=seed,
                reference=activities, return_activities=need_refits,
                out=keep_refits, **common, **bal_kw,
            )
        else:
            refit_fn = _make_cell_bootstrap_refit_fn(
                adata,
                spec=spec,
                use_key=params["use_key"],
                n_comps=int(params["n_comps"]),
                contrast=contrast,
                mod_slices=mod_slices,
                obj_weights=obj_weights,
                adatas=adatas,
                device=device,
            )
            boot = _stability.cell_bootstrap_stability(
                refit_fn,
                activities,
                n_bootstraps=int(bootstraps),
                seed=seed,
                return_activities=need_refits,
                out=keep_refits,
            )
        refits = boot.pop("refit_activities", None)
        if keep_refits is not None:
            boot["refit_activities_path"] = str(keep_refits)
        out["bootstrap"] = boot
        if bootstrap_axis == "features":
            out["feature_bootstrap"] = boot
        else:
            out["cell_bootstrap"] = boot

        if build_map:
            ic_map, cc_groups = _ic_map.build_ic_map(
                refits,
                activities,
                out["effective_support"],
                boot["matched_abs_r"],
                n_neighbors=n_neighbors,
                leiden_resolution=leiden_resolution,
                bridge_min_edges=bridge_min_edges,
                fa2_max_iter=fa2_max_iter,
                fa2_backend=fa2_backend,
                min_support=min_support,
                group_gate=group_gate,
                max_below_fraction=max_below_fraction,
                seed=seed,
                use_gpu=use_gpu,
            )
            out["ic_map"] = ic_map
            if groups is None:
                out["groups"] = cc_groups

        if groups is not None:
            out["groups"] = _score_custom_groups(
                activities,
                refits,
                boot["matched_abs_r"],
                out["effective_support"] >= min_support,
                groups,
                group_gate,
                max_below_fraction,
                use_gpu,
            )

    if split_mask is not None:
        out["split_half"] = _stability.split_half_stability(
            scores, components, split_mask, schedules=tuple(split_schedules),
            reference_W=spec.get("W"), reference_K=spec.get("K"),
            reference_mean=spec.get("feature_mean"), **common, **bal_kw,
        )

    out["stable"] = stable
    adata.uns[key]["stability"] = out
    return adata if copy else None


def _score_custom_groups(
    activities, refits, matched_abs_r, supported, groups, gate, max_below_fraction, use_gpu
):
    r = activities.shape[1]
    B = int(refits.shape[0])
    max_below = float(max_below_fraction) * B + 1e-12
    axis_below = (np.asarray(matched_abs_r, dtype=np.float64) < gate).sum(axis=0)
    gs = [list(map(int, g)) for g in groups]
    chosen = [None] * r
    records = []
    for rec in (_stability.group_recovery(activities, refits, gs, gate=gate, use_gpu=use_gpu) if gs else []):
        records.append(rec)
        for c in rec["members"]:
            if chosen[c] is None or rec["worst"] > chosen[c]["worst"]:
                chosen[c] = rec
    verdict = []
    for c in range(r):
        if not supported[c]:
            verdict.append("low support")
        elif axis_below[c] <= max_below:
            verdict.append("axis")
        elif chosen[c] is not None and chosen[c]["below_gate"] <= max_below:
            verdict.append("group")
        else:
            verdict.append("unresolved")
    return {
        "mode": "given",
        "gate": float(gate),
        "max_below_fraction": float(max_below_fraction),
        "n_runs": B,
        "records": records,
        "group_of": [None if g is None else list(g["members"]) for g in chosen],
        "group_worst": np.array([np.nan if g is None else g["worst"] for g in chosen]),
        "group_below_gate": np.array([-1 if g is None else g["below_gate"] for g in chosen]),
        "verdict": np.array(verdict, dtype=object),
    }
