"""CPU numeric core for component tail geometry, orientation, and pole classification."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ._feature_split import between_sample_share

__all__ = [
    "align_pole_table", "aligned_feature_loadings", "bootstrap_activity_tails",
    "classify_architecture", "default_reach_cut", "loading_sd", "loadings_for_glm",
    "mad_tail_reach", "parse_component_index", "pole_feature_support", "primary_sign",
    "resolve_glm_for_poles", "sample_tail_dominance", "within_sample_scale",
]

_MAD_SCALE = 1.4826
_DEFAULT_REACH_MARGIN = 0.174  # gives 2.50 at tail_q=0.01 (norm.ppf(0.99) = 2.326)


def default_reach_cut(tail_q: float = 0.01) -> float:
    """Default cell-only tail reach cutoff in MAD-``z`` units (``2.50`` at ``tail_q=0.01``)."""
    return float(norm.ppf(1.0 - float(tail_q))) + _DEFAULT_REACH_MARGIN


def parse_component_index(component, K: int) -> int:
    """Parse ``7`` or ``"c7"`` into a validated component index in ``0 .. K-1``."""
    if isinstance(component, str) and component.startswith("c") and component[1:].isdigit():
        k = int(component[1:])
    else:
        k = int(component)
    if not (0 <= k < K):
        raise IndexError(f"component {component!r} out of range for K={K}")
    return k


def align_pole_table(table, K: int):
    """Reindex a precomputed ``pole_table`` to canonical ``c0..c{K-1}`` row order."""
    expected = [f"c{k}" for k in range(K)]
    if list(table.index) == expected:
        return table
    missing = [cid for cid in expected if cid not in table.index]
    if missing:
        raise KeyError(f"pole_table is missing components: {missing[:5]}")
    return table.loc[expected]


def _mad_center_scale(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.median(A, axis=0, keepdims=True)
    scale = _MAD_SCALE * np.median(np.abs(A - med), axis=0, keepdims=True)
    zero_mad = scale <= 1e-12
    if np.any(zero_mad):
        scale = np.where(zero_mad, np.maximum(np.std(A, axis=0, keepdims=True), 1e-12), scale)
    return med, scale


def _reach_from_quantiles(
    A: np.ndarray, q: float, med: np.ndarray, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    q_lo, q_hi = np.quantile(A, [q, 1.0 - q], axis=0)
    return (
        np.maximum((q_hi - med[0]) / scale[0], 0.0),
        np.maximum((med[0] - q_lo) / scale[0], 0.0),
    )


def mad_tail_reach(
    activities: np.ndarray, *, tail_q: float = 0.01
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One-sided MAD-standardized quantile reach ``r_+ = max(Q_{1-q}(z), 0)``,
    ``r_- = max(-Q_q(z), 0)``, symmetry ratio ``min/max``, and ``z_mad``."""
    A = np.asarray(activities, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] == 0:
        raise ValueError(f"activities must be a non-empty 2-D array, got shape {A.shape}")
    q = float(tail_q)
    if not (0.0 < q < 0.5):
        raise ValueError(f"tail_q must lie strictly in (0, 0.5), got {tail_q!r}")

    med, scale = _mad_center_scale(A)
    tp, tn = _reach_from_quantiles(A, q, med, scale)
    hi, lo = np.maximum(tp, tn), np.minimum(tp, tn)
    tsym = np.where(hi > 1e-6, lo / np.where(hi > 1e-6, hi, 1.0), 0.0)
    return tp, tn, np.clip(tsym, 0.0, 1.0), (A - med) / scale


def bootstrap_activity_tails(
    activities: np.ndarray,
    *,
    tail_q: float = 0.01,
    n_boot: int = 200,
    seed: int = 0,
    ci: float = 0.95,
) -> dict[str, np.ndarray]:
    """Cell-level bootstrap orientation (``{+1, 0, -1}``) and MAD-``z`` tail reach."""
    n_b = int(n_boot)
    if n_b < 0:
        raise ValueError(f"n_boot must be >= 0, got {n_boot!r}")

    A = np.asarray(activities, dtype=np.float64)
    tp, tn, tsym, z_mad = mad_tail_reach(A, tail_q=tail_q)
    n_obs, K = A.shape

    if n_b == 0:
        orient = np.where(tp > tn, 1, np.where(tn > tp, -1, 0)).astype(np.int8)
    else:
        alpha_half = 0.5 * (1.0 - float(ci))
        if not (0.0 < alpha_half < 0.5):
            raise ValueError(f"ci must lie strictly in (0, 1), got {ci!r}")
        q = float(tail_q)
        rng = np.random.default_rng(int(seed))
        diff_b = np.empty((n_b, K), dtype=np.float64)
        for b in range(n_b):
            Ab = A[rng.integers(0, n_obs, size=n_obs)]
            med_b, scale_b = _mad_center_scale(Ab)
            rp_b, rn_b = _reach_from_quantiles(Ab, q, med_b, scale_b)
            diff_b[b] = rp_b - rn_b
        diff_lo, diff_hi = np.quantile(diff_b, [alpha_half, 1.0 - alpha_half], axis=0)
        orient = np.where(diff_lo > 0.0, 1, np.where(diff_hi < 0.0, -1, 0)).astype(np.int8)

    return {
        "tail_pos": tp,
        "tail_neg": tn,
        "tail_symmetry": tsym,
        "orientation": orient,
        "z_mad": z_mad,
    }


def sample_tail_dominance(
    activities: np.ndarray,
    z_mad: np.ndarray,
    samples,
    orientation: np.ndarray,
    *,
    z_thresh: float = 3.0,
) -> dict[str, np.ndarray]:
    """Compute ``between_sample_share`` and top-sample share of tail cells
    (active tail when ``orientation != 0``, two-sided ``|z| > z_thresh`` when ``0``)."""
    z_cut = float(z_thresh)
    if z_cut <= 0.0:
        raise ValueError(f"z_thresh must be > 0, got {z_thresh!r}")

    K = activities.shape[1]
    empty = {
        "between_sample_share": np.full(K, np.nan, dtype=np.float64),
        "top_sample": np.full(K, "", dtype=str),
        "top_sample_tail_share": np.full(K, np.nan, dtype=np.float64),
    }
    if samples is None:
        return empty
    s_arr = np.asarray(samples, dtype=str)
    if s_arr.shape != (activities.shape[0],):
        raise ValueError(f"samples length {s_arr.shape} != n_obs {activities.shape[0]}")
    uniq, codes = np.unique(s_arr, return_inverse=True)
    if uniq.size <= 1:
        return empty

    bshare = between_sample_share(activities, s_arr)
    top_sample = np.full(K, "", dtype=object)
    top_tail_share = np.full(K, np.nan, dtype=np.float64)
    for k in range(K):
        o = int(orientation[k])
        zk = z_mad[:, k]
        mask = np.abs(zk) > z_cut if o == 0 else (((-1.0 if o < 0 else 1.0) * zk) > z_cut)
        n_tail = int(mask.sum())
        if n_tail > 0:
            counts = np.bincount(codes[mask], minlength=uniq.size)
            top_g = int(np.argmax(counts))
            top_sample[k] = str(uniq[top_g])
            top_tail_share[k] = float(counts[top_g]) / float(n_tail)

    return {
        "between_sample_share": bshare,
        "top_sample": np.asarray(top_sample, dtype=str),
        "top_sample_tail_share": top_tail_share,
    }


def within_sample_scale(glm_res: dict, K: int) -> np.ndarray:
    """Frisch-Waugh-Lovell rescaling factor ``sqrt(1 - between_sample_share)``.

    Uses full-activity ``between_sample_share`` stored on ``glm_res`` as a
    single-factor unit conversion to 1 within-sample SD (exact when split halves
    or CV folds share the full-fit sample variance share; ``1.0`` without sample
    fixed effects).
    """
    if glm_res.get("params", {}).get("sample_key") is None or "between_sample_share" not in glm_res:
        return np.ones(K, dtype=np.float64)
    bsh = np.asarray(glm_res["between_sample_share"], dtype=np.float64)
    return np.where(np.isfinite(bsh), np.sqrt(np.maximum(1.0 - bsh, 0.0)), 1.0)


def loadings_for_glm(adata, gica_key: str, glm_res: dict) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``adata.varm[f'{gica_key}_loadings']`` and modality-local feature names."""
    loadings_all = np.asarray(adata.varm[f"{gica_key}_loadings"], dtype=np.float64)
    mod = glm_res.get("params", {}).get("modality")
    if mod is None:
        return loadings_all, np.asarray(adata.var_names, dtype=str)
    pca_key = adata.uns[gica_key]["params"]["use_key"]
    offsets = adata.uns.get(pca_key, {}).get("feature_offsets", {})
    if mod not in offsets:
        raise KeyError(f"modality {mod!r} not found in adata.uns[{pca_key!r}]['feature_offsets']")
    lo, hi = int(offsets[mod][0]), int(offsets[mod][1])
    if "feature_name" in adata.var:
        names = np.asarray(adata.var["feature_name"].iloc[lo:hi], dtype=str)
    else:
        names = np.asarray(adata.var_names[lo:hi], dtype=str)
    return loadings_all[lo:hi], names


def aligned_feature_loadings(
    loadings: np.ndarray, glm_res: dict, var_names: np.ndarray | None = None
) -> np.ndarray:
    """Index ``loadings`` by ``glm_res['features']`` after validating feature alignment."""
    L = np.asarray(loadings, dtype=np.float64)
    feats = np.asarray(glm_res["features"], dtype=np.int64)
    if feats.size == 0:
        return np.empty((0, L.shape[1]), dtype=np.float64)
    if int(feats.min()) < 0 or int(feats.max()) >= L.shape[0]:
        raise ValueError(
            f"glm_res['features'] indices [{int(feats.min())}, {int(feats.max())}] "
            f"out of bounds for loadings with {L.shape[0]} features"
        )
    if var_names is not None and "feature_names" in glm_res:
        vnames = np.asarray(var_names, dtype=str)
        fnames = np.asarray(glm_res["feature_names"], dtype=str)
        if vnames.shape[0] != L.shape[0] or not np.array_equal(vnames[feats], fnames):
            raise ValueError(
                "glm_res['feature_names'] do not match adata.var_names at glm_res['features']; "
                "features may have been reordered or subsetted after tl.feature_split_glm"
            )
    return L[feats]


def loading_sd(L_mod: np.ndarray, L_fit: np.ndarray, k: int) -> np.ndarray:
    """Fitted feature loadings for component ``k`` scaled by full-modality loading SD."""
    return L_fit[:, k] / max(float(L_mod[:, k].std()), 1e-12)


def resolve_glm_for_poles(
    adata,
    key: str,
    poles_spec: dict | None,
    *,
    modality: str | None = None,
    result_key: str | None = None,
    allow_first: bool = False,
) -> tuple[dict | None, str | None, str | None]:
    """Resolve ``(glm_res, mod_label, subkey)`` consistently across ``get`` and ``pl``."""
    if key not in adata.uns:
        raise KeyError(f"adata.uns[{key!r}] not found; run tl.gica and tl.feature_split_glm first")
    spec = adata.uns[key]
    gkeys = (poles_spec or {}).get("glm_keys", {})

    if result_key is not None:
        if result_key not in spec:
            raise KeyError(f"no {result_key!r} under adata.uns[{key!r}]")
        res = spec[result_key]
        label = res.get("params", {}).get("modality") or modality or "features"
        return res, str(label), str(result_key)

    if modality is not None:
        subkey = gkeys.get(modality, f"feature_split_glm_{modality}")
        if subkey not in spec:
            avail = f"; available: {sorted(gkeys)}" if gkeys else ""
            raise KeyError(f"no {subkey!r} under adata.uns[{key!r}]{avail}")
        return spec[subkey], str(modality), str(subkey)

    if len(gkeys) == 1:
        lbl, subkey = next(iter(gkeys.items()))
        return spec[subkey], str(lbl), str(subkey)
    if len(gkeys) > 1:
        if allow_first:
            lbl, subkey = next(iter(gkeys.items()))
            return spec[subkey], str(lbl), str(subkey)
        raise ValueError(
            f"multiple GLM modalities found ({sorted(gkeys)}); pass modality= or result_key="
        )
    if allow_first:
        return None, None, None
    if "feature_split_glm" not in spec:
        raise KeyError(f"no 'feature_split_glm' under adata.uns[{key!r}]; run tl.feature_split_glm")
    return spec["feature_split_glm"], "features", "feature_split_glm"


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="mergesort")
    cw = np.cumsum(weights[order])
    idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(values[order[min(idx, values.size - 1)]])


def pole_feature_support(
    loadings: np.ndarray,
    glm_res: dict,
    *,
    m_top: int = 50,
    alpha: float = 0.05,
    var_names: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-pole ``n_sig``, weighted median ``beta_within``, and ``conf_top`` from GLM."""
    m_take = int(m_top)
    if m_take < 1:
        raise ValueError(f"m_top must be >= 1, got {m_top!r}")
    a_cut = float(alpha)
    if not (0.0 < a_cut < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")

    L = np.asarray(loadings, dtype=np.float64)
    K = L.shape[1]
    coef = np.asarray(glm_res["coef"], dtype=np.float64)
    qval = np.asarray(glm_res["qvalue"], dtype=np.float64)
    coef_w = coef * within_sample_scale(glm_res, K)[None, :]

    out: dict[str, np.ndarray] = {
        "n_sig_pos": np.zeros(K, dtype=np.int64),
        "n_sig_neg": np.zeros(K, dtype=np.int64),
        "beta_within_pos": np.full(K, np.nan, dtype=np.float64),
        "beta_within_neg": np.full(K, np.nan, dtype=np.float64),
        "conf_top_pos": np.zeros(K, dtype=np.float64),
        "conf_top_neg": np.zeros(K, dtype=np.float64),
    }
    if "r_ab" in glm_res:
        out["r_ab"] = np.asarray(glm_res["r_ab"], dtype=np.float64)

    L_fit = aligned_feature_loadings(L, glm_res, var_names=var_names)
    if L_fit.shape[0] == 0:
        return out

    for k in range(K):
        lk, ck, cwk, qk = L_fit[:, k], coef[:, k], coef_w[:, k], qval[:, k]
        fin_q, fin_c = np.isfinite(qk), np.isfinite(cwk)
        for sign, pfx in ((1.0, "pos"), (-1.0, "neg")):
            sig = fin_q & (qk < a_cut) & ((sign * ck) > 0.0)
            out[f"n_sig_{pfx}"][k] = int(sig.sum())
            slk = sign * lk
            cand = np.flatnonzero((slk > 0.0) & fin_c & fin_q)
            if cand.size == 0:
                continue
            top_local = cand[np.argsort(-slk[cand])[: min(m_take, cand.size)]]
            w = slk[top_local] ** 2
            out[f"beta_within_{pfx}"][k] = _weighted_median(sign * cwk[top_local], w)
            out[f"conf_top_{pfx}"][k] = float((sig[top_local] * w).sum() / float(w.sum()))
    return out


def _pole_passes(sup: dict, pfx: str, min_beta: float, min_conf: float, min_n_sig: int):
    bw = np.asarray(sup[f"beta_within_{pfx}"], dtype=np.float64)
    conf = np.asarray(sup[f"conf_top_{pfx}"], dtype=np.float64)
    nsig = np.asarray(sup[f"n_sig_{pfx}"], dtype=np.int64)
    return np.isfinite(bw) & (bw >= min_beta) & (conf >= min_conf) & (nsig >= min_n_sig)


def classify_architecture(
    tail_pos: np.ndarray,
    tail_neg: np.ndarray,
    tail_symmetry: np.ndarray,
    orientation: np.ndarray,
    between_sample_share_arr: np.ndarray,
    modality_support: dict[str, dict[str, np.ndarray]],
    *,
    tail_q: float = 0.01,
    min_tail_symmetry: float = 0.70,
    min_tail_reach: float | None = None,
    min_beta_within: float = 0.055,
    min_conf: float = 0.40,
    min_n_sig: int = 10,
    sample_level_share: float = 0.80,
) -> dict[str, np.ndarray]:
    """Assign view-time component architecture and primary pole from continuous stats.

    In GLM mode, ``one_tail`` assigns ``primary_pole`` to the feature-supported pole.
    In cell-only mode, calls require reach >= ``min_tail_reach`` (default
    :func:`default_reach_cut`), else ``symmetric``.
    """
    tp = np.asarray(tail_pos, dtype=np.float64)
    tn = np.asarray(tail_neg, dtype=np.float64)
    tsym = np.asarray(tail_symmetry, dtype=np.float64)
    orient = np.asarray(orientation, dtype=np.int64)
    K = len(tp)

    if not modality_support:
        reach_cut = default_reach_cut(tail_q) if min_tail_reach is None else float(min_tail_reach)
        two_tails = (tsym >= float(min_tail_symmetry)) & (np.minimum(tp, tn) >= reach_cut)
        pos_sup, neg_sup = tp >= reach_cut, tn >= reach_cut
        one_pos, one_neg = (orient > 0) & pos_sup, (orient < 0) & neg_sup
        arch = np.select(
            [two_tails, one_pos, one_neg],
            ["two_tail_axis", "one_tail", "one_tail"],
            default="symmetric",
        )
        primary = np.select([two_tails, one_pos, one_neg], ["+/-", "+", "-"], default="+/-")
    else:
        two_tails = tsym >= float(min_tail_symmetry)
        if min_tail_reach is not None:
            two_tails &= np.minimum(tp, tn) >= float(min_tail_reach)

        pos_sup = np.zeros(K, dtype=bool)
        neg_sup = np.zeros(K, dtype=bool)
        mb, mc, mn = float(min_beta_within), float(min_conf), int(min_n_sig)
        for sup in modality_support.values():
            pos_sup |= _pole_passes(sup, "pos", mb, mc, mn)
            neg_sup |= _pole_passes(sup, "neg", mb, mc, mn)

        bsh = np.asarray(between_sample_share_arr, dtype=np.float64)
        both_sup, neither = pos_sup & neg_sup, ~pos_sup & ~neg_sup
        is_sample = neither & np.isfinite(bsh) & (bsh >= float(sample_level_share))
        is_two, is_rep = both_sup & two_tails, both_sup & ~two_tails
        arch = np.select(
            [is_sample, neither, is_two, is_rep],
            ["unassessable_sample", "unconfirmed", "two_tail_axis", "one_tail_repressed"],
            default="one_tail",
        )
        prim_by_tail = np.where(
            orient < 0, "-", np.where(orient > 0, "+", np.where(tp >= tn, "+", "-"))
        )
        primary = np.select(
            [neither, is_two, is_rep, pos_sup],
            [prim_by_tail, "+/-", prim_by_tail, "+"],
            default="-",
        )

    return {
        "architecture": np.asarray(arch, dtype=str),
        "primary_pole": np.asarray(primary, dtype=str),
        "pos_supported": pos_sup,
        "neg_supported": neg_sup,
    }


def primary_sign(ptbl) -> np.ndarray:
    """Canonical ``+1.0`` / ``-1.0`` primary pole sign per component from ``pole_table``."""
    prim = np.asarray(ptbl["primary_pole"], dtype=str)
    orient = np.asarray(ptbl["orientation"], dtype=np.int64)
    tp = np.asarray(ptbl["tail_pos"], dtype=np.float64)
    tn = np.asarray(ptbl["tail_neg"], dtype=np.float64)
    flip = (prim == "-") | ((prim == "+/-") & ((orient < 0) | ((orient == 0) & (tn > tp))))
    return np.where(flip, -1.0, 1.0)
