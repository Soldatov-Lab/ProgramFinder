"""CPU numeric core for component tail geometry, orientation, and pole classification."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ._feature_split import between_sample_share

__all__ = [
    "DEFAULTS", "aligned_feature_loadings", "bootstrap_activity_tails",
    "classify_architecture", "default_reach_cut", "glm_fitted_loadings",
    "loadings_for_glm", "mad_tail_reach", "parse_component_index",
    "pole_feature_support", "primary_sign", "resolve_glm_subkey",
    "sample_tail_dominance", "within_sample_scale",
]

_MAD_SCALE = 1.4826
_DEFAULT_REACH_MARGIN = 0.174  # gives 2.50 at tail_q=0.01 (norm.ppf(0.99) = 2.326)
DEFAULTS = {
    "min_tail_symmetry": 0.70,
    "min_tail_reach": None,
    "min_beta_within": 0.055,
    "min_conf": 0.40,
    "min_n_sig": 10,
    "sample_level_share": 0.80,
}


def default_reach_cut(tail_q: float = 0.01) -> float:
    """Default cell-only tail reach cutoff in MAD-``z`` units (``2.50`` at ``tail_q=0.01``)."""
    return float(norm.ppf(1.0 - float(tail_q))) + _DEFAULT_REACH_MARGIN


def parse_component_index(component, K: int) -> int:
    """Parse ``7`` or ``"c7"`` into a validated component index in ``0 .. K-1``."""
    k = (
        int(component[1:])
        if isinstance(component, str) and component.startswith("c") and component[1:].isdigit()
        else int(component)
    )
    if not (0 <= k < K):
        raise IndexError(f"component {component!r} out of range for K={K}")
    return k


def _mad_quantiles(A: np.ndarray, q: float):
    q_lo, med, q_hi = np.quantile(A, [q, 0.5, 1.0 - q], axis=0)
    scale = _MAD_SCALE * np.median(np.abs(A - med), axis=0)
    zero = scale <= 1e-12
    if np.any(zero):
        scale = np.where(zero, np.maximum(np.std(A, axis=0), 1e-12), scale)
    return med, scale, np.maximum((q_hi - med) / scale, 0.0), np.maximum((med - q_lo) / scale, 0.0)


def mad_tail_reach(
    activities: np.ndarray, *, tail_q: float = 0.01
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One-sided MAD-standardized quantile reach ``r_+``, ``r_-``, symmetry ``min/max``, ``z``."""
    A = np.asarray(activities, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] == 0:
        raise ValueError(f"activities must be a non-empty 2-D array, got shape {A.shape}")
    q = float(tail_q)
    if not (0.0 < q < 0.5):
        raise ValueError(f"tail_q must lie strictly in (0, 0.5), got {tail_q!r}")

    med, scale, tp, tn = _mad_quantiles(A, q)
    hi = np.maximum(tp, tn)
    tsym = np.where(hi > 1e-6, np.minimum(tp, tn) / np.maximum(hi, 1e-6), 0.0)
    return tp, tn, tsym, (A - med) / scale


def bootstrap_activity_tails(
    activities: np.ndarray, *, tail_q: float = 0.01, n_boot: int = 200, seed: int = 0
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
        q, rng = float(tail_q), np.random.default_rng(int(seed))
        diff_b = np.empty((n_b, K), dtype=np.float64)
        for b in range(n_b):
            _, _, rp_b, rn_b = _mad_quantiles(A[rng.integers(0, n_obs, size=n_obs)], q)
            diff_b[b] = rp_b - rn_b
        lo, hi = np.quantile(diff_b, [0.025, 0.975], axis=0)
        orient = np.where(lo > 0.0, 1, np.where(hi < 0.0, -1, 0)).astype(np.int8)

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
    """Compute ``between_sample_share`` and top-sample share of tail cells."""
    z_cut = float(z_thresh)
    if z_cut <= 0.0:
        raise ValueError(f"z_thresh must be > 0, got {z_thresh!r}")

    K = activities.shape[1]
    bshare = np.full(K, np.nan, dtype=np.float64)
    top_sample = np.full(K, "", dtype=object)
    top_share = np.full(K, np.nan, dtype=np.float64)
    if samples is not None:
        s_arr = np.asarray(samples, dtype=str)
        if s_arr.shape != (activities.shape[0],):
            raise ValueError(f"samples length {s_arr.shape} != n_obs {activities.shape[0]}")
        uniq, codes = np.unique(s_arr, return_inverse=True)
        if uniq.size >= 2:
            bshare = between_sample_share(activities, s_arr)
            for k in range(K):
                o = int(orientation[k])
                zk = z_mad[:, k]
                mask = (np.abs(zk) > z_cut) if o == 0 else ((o * zk) > z_cut)
                n_tail = int(mask.sum())
                if n_tail > 0:
                    counts = np.bincount(codes[mask], minlength=uniq.size)
                    g = int(np.argmax(counts))
                    top_sample[k], top_share[k] = str(uniq[g]), float(counts[g]) / n_tail

    return {
        "between_sample_share": bshare,
        "top_sample": np.asarray(top_sample, dtype=str),
        "top_sample_tail_share": top_share,
    }


def within_sample_scale(glm_res: dict, K: int) -> np.ndarray:
    """Frisch-Waugh-Lovell rescaling ``sqrt(1 - between_sample_share)`` (full-fit approx)."""
    if glm_res.get("params", {}).get("sample_key") is None or "between_sample_share" not in glm_res:
        return np.ones(K, dtype=np.float64)
    bsh = np.asarray(glm_res["between_sample_share"], dtype=np.float64)
    return np.where(np.isfinite(bsh), np.sqrt(np.maximum(1.0 - bsh, 0.0)), 1.0)


def loadings_for_glm(adata, gica_key: str, glm_res: dict) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``adata.varm[f'{gica_key}_loadings']`` and modality-local feature names."""
    raw = adata.varm[f"{gica_key}_loadings"]
    mod = glm_res.get("params", {}).get("modality")
    if mod is None:
        return np.asarray(raw, dtype=np.float64), np.asarray(adata.var_names, dtype=str)
    pca_key = adata.uns[gica_key]["params"]["use_key"]
    offsets = adata.uns.get(pca_key, {}).get("feature_offsets", {})
    if mod not in offsets:
        raise KeyError(f"modality {mod!r} not found in adata.uns[{pca_key!r}]['feature_offsets']")
    lo, hi = int(offsets[mod][0]), int(offsets[mod][1])
    if "modality" in adata.var:
        slice_mods = np.asarray(adata.var["modality"].iloc[lo:hi], dtype=str)
        if not np.all(slice_mods == str(mod)):
            raise ValueError(f"adata.var['modality'][{lo}:{hi}] does not match modality {mod!r}")
    names = (
        np.asarray(adata.var["feature_name"].iloc[lo:hi], dtype=str)
        if "feature_name" in adata.var
        else np.asarray(adata.var_names[lo:hi], dtype=str)
    )
    return np.asarray(raw[lo:hi], dtype=np.float64), names


def aligned_feature_loadings(
    loadings: np.ndarray, glm_res: dict, var_names: np.ndarray | None = None
) -> np.ndarray:
    """Index ``loadings`` by ``glm_res['features']`` after validating feature alignment."""
    L = np.asarray(loadings, dtype=np.float64)
    feats = np.asarray(glm_res["features"], dtype=np.int64)
    if feats.size == 0:
        return np.empty((0, L.shape[1]), dtype=np.float64)
    if int(feats.min()) < 0 or int(feats.max()) >= L.shape[0]:
        raise ValueError(f"glm_res['features'] out of bounds for {L.shape[0]} features")
    if var_names is not None and "feature_names" in glm_res:
        vnames = np.asarray(var_names, dtype=str)
        fnames = np.asarray(glm_res["feature_names"], dtype=str)
        if vnames.shape[0] != L.shape[0] or not np.array_equal(vnames[feats], fnames):
            raise ValueError(
                "glm_res['feature_names'] do not match adata.var_names at glm_res['features']; "
                "features may have been reordered or subsetted after tl.feature_split_glm"
            )
    return L[feats]


def glm_fitted_loadings(adata, gica_key: str, glm_res: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(L_fit, L_sd_fit)`` aligned to ``glm_res['features']``."""
    L_mod, var_names = loadings_for_glm(adata, gica_key, glm_res)
    L_fit = aligned_feature_loadings(L_mod, glm_res, var_names=var_names)
    return L_fit, L_fit / np.maximum(L_mod.std(axis=0, keepdims=True), 1e-12)


def resolve_glm_subkey(
    spec: dict,
    poles_spec: dict | None,
    *,
    modality: str | None = None,
    result_key: str | None = None,
    allow_first: bool = False,
) -> tuple[str | None, str | None]:
    """Resolve ``(subkey, mod_label)`` consistently across ``get`` and ``pl``."""
    gkeys = (poles_spec or {}).get("glm_keys", {})
    if result_key is not None:
        mod = modality or spec.get(result_key, {}).get("params", {}).get("modality") or "features"
        return result_key, str(mod)
    if modality is not None:
        return gkeys.get(modality, f"feature_split_glm_{modality}"), str(modality)
    if len(gkeys) == 1:
        lbl, sk = next(iter(gkeys.items()))
        return sk, str(lbl)
    if len(gkeys) > 1:
        if allow_first:
            lbl, sk = next(iter(gkeys.items()))
            return sk, str(lbl)
        raise ValueError(f"multiple GLM modalities found ({sorted(gkeys)}); pass modality=")
    return (None, None) if allow_first else ("feature_split_glm", "features")


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="mergesort")
    cw = np.cumsum(weights[order])
    return float(values[order[min(int(np.searchsorted(cw, 0.5 * cw[-1])), values.size - 1)]])


def pole_feature_support(
    loadings: np.ndarray,
    glm_res: dict,
    *,
    m_top: int = 50,
    alpha: float = 0.05,
    var_names: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-pole ``n_sig``, weighted median ``beta_within``, and ``conf_top`` from GLM."""
    m_take, a_cut = int(m_top), float(alpha)
    if m_take < 1:
        raise ValueError(f"m_top must be >= 1, got {m_top!r}")
    if not (0.0 < a_cut < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")

    L = np.asarray(loadings, dtype=np.float64)
    K = L.shape[1]
    coef = np.asarray(glm_res["coef"], dtype=np.float64)
    qval = np.asarray(glm_res["qvalue"], dtype=np.float64)
    coef_w = coef * within_sample_scale(glm_res, K)[None, :]
    out = {
        "n_sig_pos": np.zeros(K, dtype=np.int64),
        "n_sig_neg": np.zeros(K, dtype=np.int64),
        "beta_within_pos": np.full(K, np.nan, dtype=np.float64),
        "beta_within_neg": np.full(K, np.nan, dtype=np.float64),
        "conf_top_pos": np.zeros(K, dtype=np.float64),
        "conf_top_neg": np.zeros(K, dtype=np.float64),
    }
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


def classify_architecture(
    poles_spec: dict,
    *,
    min_tail_symmetry: float = DEFAULTS["min_tail_symmetry"],
    min_tail_reach: float | None = DEFAULTS["min_tail_reach"],
    min_beta_within: float = DEFAULTS["min_beta_within"],
    min_conf: float = DEFAULTS["min_conf"],
    min_n_sig: int = DEFAULTS["min_n_sig"],
    sample_level_share: float = DEFAULTS["sample_level_share"],
) -> dict[str, np.ndarray]:
    """Assign view-time architecture and primary pole from stored continuous stats."""
    tp = np.asarray(poles_spec["tail_pos"], dtype=np.float64)
    tn = np.asarray(poles_spec["tail_neg"], dtype=np.float64)
    tsym = np.asarray(poles_spec["tail_symmetry"], dtype=np.float64)
    orient = np.asarray(poles_spec["orientation"], dtype=np.int64)
    mod_sup = poles_spec.get("modality_support", {})
    tail_q = float(poles_spec.get("params", {}).get("tail_q", 0.01))
    K = len(tp)

    if not mod_sup:
        reach_cut = default_reach_cut(tail_q) if min_tail_reach is None else float(min_tail_reach)
        two_tails = (tsym >= float(min_tail_symmetry)) & (np.minimum(tp, tn) >= reach_cut)
        pos_sup, neg_sup = tp >= reach_cut, tn >= reach_cut
        one_pos, one_neg = (orient > 0) & pos_sup, (orient < 0) & neg_sup
        arch = np.select(
            [two_tails, one_pos, one_neg], ["two_tail_axis", "one_tail", "one_tail"], "symmetric"
        )
        primary = np.select([two_tails, one_pos, one_neg], ["+/-", "+", "-"], "+/-")
    else:
        two_tails = tsym >= float(min_tail_symmetry)
        if min_tail_reach is not None:
            two_tails &= np.minimum(tp, tn) >= float(min_tail_reach)
        pos_sup, neg_sup = np.zeros(K, dtype=bool), np.zeros(K, dtype=bool)
        has_glm = np.zeros(K, dtype=bool)
        for sup in mod_sup.values():
            n_pos = np.asarray(sup["n_sig_pos"], dtype=np.int64)
            n_neg = np.asarray(sup["n_sig_neg"], dtype=np.int64)
            has_glm |= (n_pos + n_neg) >= int(min_n_sig)
            for dst, pfx, n_pole in ((pos_sup, "pos", n_pos), (neg_sup, "neg", n_neg)):
                bw = np.asarray(sup[f"beta_within_{pfx}"], dtype=np.float64)
                dst |= (
                    np.isfinite(bw)
                    & (bw >= float(min_beta_within))
                    & (np.asarray(sup[f"conf_top_{pfx}"]) >= float(min_conf))
                    & (n_pole >= int(min_n_sig))
                )
        bsh = np.asarray(poles_spec["between_sample_share"], dtype=np.float64)
        both, neither = pos_sup & neg_sup, ~pos_sup & ~neg_sup
        is_sample = neither & np.isfinite(bsh) & (bsh >= float(sample_level_share))
        is_no_glm = neither & (~has_glm) & (~is_sample)
        is_two, is_rep = both & two_tails, both & ~two_tails
        arch = np.select(
            [is_sample, is_no_glm, neither, is_two, is_rep],
            [
                "unassessable_sample",
                "no_glm_support",
                "unconfirmed",
                "two_tail_axis",
                "one_tail_repressed",
            ],
            "one_tail",
        )
        by_tail = np.where(orient < 0, "-", np.where(orient > 0, "+", np.where(tp >= tn, "+", "-")))
        primary = np.select([neither, is_two, is_rep, pos_sup], [by_tail, "+/-", by_tail, "+"], "-")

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
