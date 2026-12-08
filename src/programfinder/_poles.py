"""Numeric core for component tail geometry, orientation, and pole classification.

Operates strictly on CPU arrays (no ``anndata`` or ``matplotlib`` dependency):

- :func:`mad_tail_reach`: robust MAD-standardized quantile reach on both poles
  (default 99th / 1st percentiles in MAD-``z`` units, where :math:`\\mathcal{N}(0, 1)`
  equals ``2.33``) and their symmetry ratio ``min(q_pos, q_neg) / max(q_pos, q_neg)``.
- :func:`bootstrap_activity_tails`: cell-level bootstrap intervals and
  non-destructive canonical sign orientation (``+1``, ``-1``, or ``0``).
- :func:`sample_tail_dominance`: ``between_sample_share`` and top-sample share
  of tail cells (``|z| > z_thresh``) when sample labels are supplied.
- :func:`pole_feature_support`: per-pole within-sample feature support from
  :func:`programfinder.tl.feature_split_glm`, correcting sample-fixed-effect
  coefficient inflation via :math:`\\hat{\\beta}_{\\text{within}} = \\hat{\\beta}\\sqrt{1 - b_k}`.
- :func:`classify_architecture`: view-time discrete architecture call
  (``two_tail_axis``, ``one_tail_repressed``, ``one_tail``,
  ``unassessable_sample``, ``unconfirmed``).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ._feature_split import between_sample_share

__all__ = [
    "bootstrap_activity_tails",
    "classify_architecture",
    "mad_tail_reach",
    "pole_feature_support",
    "sample_tail_dominance",
    "within_sample_scale",
]

_MAD_SCALE = 1.4826


def mad_tail_reach(
    activities: np.ndarray,
    *,
    tail_q: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One-sided MAD-standardized quantile reach on both poles.

    For each component column :math:`a`, defines
    :math:`z = (a - \\operatorname{med}(a)) / (1.4826\\,\\operatorname{MAD}(a))`
    (falling back to column SD if ``MAD == 0``) and computes the positive and
    negative ``tail_q`` reach from the median:

    .. math::

        r_+ = \\max(Q_{1-q}(z),\\, 0), \\qquad
        r_- = \\max(-Q_{q}(z),\\, 0),

    together with the bounded symmetry ratio
    ``tail_symmetry = min(r_+, r_-) / max(max(r_+, r_-), 1e-6)``.
    For :math:`\\mathcal{N}(0, 1)` at ``tail_q = 0.01``, ``r_+ = r_- = 2.33``.

    Returns
    -------
    tail_pos, tail_neg, tail_symmetry : ``(K,)`` float64 arrays
    z_mad : ``(n_obs, K)`` float64 array
    """
    A = np.asarray(activities, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] == 0:
        raise ValueError(f"activities must be a non-empty 2-D array, got shape {A.shape}")
    q = float(tail_q)
    if not (0.0 < q < 0.5):
        raise ValueError(f"tail_q must lie strictly in (0, 0.5), got {tail_q!r}")

    med = np.median(A, axis=0, keepdims=True)
    mad = np.median(np.abs(A - med), axis=0, keepdims=True)
    scale = _MAD_SCALE * mad
    zero_mad = scale <= 1e-12
    if np.any(zero_mad):
        sd = np.std(A, axis=0, keepdims=True)
        scale = np.where(zero_mad, np.maximum(sd, 1e-12), scale)
    z = (A - med) / scale
    tail_pos = np.maximum(np.quantile(z, 1.0 - q, axis=0), 0.0)
    tail_neg = np.maximum(-np.quantile(z, q, axis=0), 0.0)
    hi = np.maximum(tail_pos, tail_neg)
    lo = np.minimum(tail_pos, tail_neg)
    tail_symmetry = np.where(hi > 1e-6, lo / np.where(hi > 1e-6, hi, 1.0), 0.0)
    return tail_pos, tail_neg, np.clip(tail_symmetry, 0.0, 1.0), z


def bootstrap_activity_tails(
    activities: np.ndarray,
    *,
    tail_q: float = 0.01,
    n_boot: int = 200,
    seed: int = 0,
    ci: float = 0.95,
) -> dict[str, np.ndarray]:
    """Cell-level bootstrap intervals for one-sided quantile reach and sign orientation.

    Resamples cells with replacement so single-donor programs remain cleanly
    oriented (donor recurrence is tracked separately via ``between_sample_share``
    and ``top_sample_tail_share``). Returns non-destructive ``orientation`` in
    ``{+1, 0, -1}`` where ``+1``/``-1`` require the bootstrap CI of
    ``tail_pos - tail_neg`` to exclude ``0``.
    """
    A = np.asarray(activities, dtype=np.float64)
    n_obs, K = A.shape
    tail_pos, tail_neg, tail_symmetry, _ = mad_tail_reach(A, tail_q=tail_q)

    n_b = int(n_boot)
    if n_b <= 0:
        diff = tail_pos - tail_neg
        orient = np.where(
            tail_symmetry >= 0.70, 0, np.where(diff > 0.0, 1, np.where(diff < 0.0, -1, 0))
        ).astype(np.int8)
        return {
            "tail_pos": tail_pos,
            "tail_neg": tail_neg,
            "tail_symmetry": tail_symmetry,
            "tail_pos_lo": tail_pos.copy(),
            "tail_neg_lo": tail_neg.copy(),
            "diff_lo": diff.copy(),
            "diff_hi": diff.copy(),
            "orientation": orient,
        }

    alpha_half = 0.5 * (1.0 - float(ci))
    if not (0.0 < alpha_half < 0.5):
        raise ValueError(f"ci must lie strictly in (0, 1), got {ci!r}")

    rng = np.random.default_rng(int(seed))
    rp_b = np.empty((n_b, K), dtype=np.float64)
    rn_b = np.empty((n_b, K), dtype=np.float64)
    for b in range(n_b):
        idx = rng.integers(0, n_obs, size=n_obs)
        rp_b[b], rn_b[b], _, _ = mad_tail_reach(A[idx], tail_q=tail_q)

    diff_b = rp_b - rn_b
    diff_lo = np.quantile(diff_b, alpha_half, axis=0)
    diff_hi = np.quantile(diff_b, 1.0 - alpha_half, axis=0)
    orient = np.where(diff_lo > 0.0, 1, np.where(diff_hi < 0.0, -1, 0)).astype(np.int8)
    return {
        "tail_pos": tail_pos,
        "tail_neg": tail_neg,
        "tail_symmetry": tail_symmetry,
        "tail_pos_lo": np.quantile(rp_b, alpha_half, axis=0),
        "tail_neg_lo": np.quantile(rn_b, alpha_half, axis=0),
        "diff_lo": diff_lo,
        "diff_hi": diff_hi,
        "orientation": orient,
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
    K = activities.shape[1]
    if samples is None:
        return {
            "between_sample_share": np.full(K, np.nan, dtype=np.float64),
            "top_sample": np.full(K, "", dtype=str),
            "top_sample_tail_share": np.full(K, np.nan, dtype=np.float64),
        }

    s_arr = np.asarray(samples, dtype=str)
    if s_arr.shape != (activities.shape[0],):
        raise ValueError(f"samples length {s_arr.shape} != n_obs {activities.shape[0]}")
    uniq, codes = np.unique(s_arr, return_inverse=True)
    n_groups = uniq.size
    if n_groups <= 1:
        return {
            "between_sample_share": np.full(K, np.nan, dtype=np.float64),
            "top_sample": np.full(K, "", dtype=str),
            "top_sample_tail_share": np.full(K, np.nan, dtype=np.float64),
        }

    bshare = between_sample_share(activities, s_arr)
    top_sample = np.empty(K, dtype=object)
    top_tail_share = np.full(K, np.nan, dtype=np.float64)
    z_cut = float(z_thresh)

    for k in range(K):
        sgn = -1.0 if int(orientation[k]) < 0 else 1.0
        zk = sgn * z_mad[:, k]
        mass = np.bincount(codes, weights=np.maximum(zk, 0.0), minlength=n_groups)
        top_g = int(np.argmax(mass))
        top_sample[k] = str(uniq[top_g])
        tail_mask = zk > z_cut
        n_tail = int(tail_mask.sum())
        if n_tail > 0:
            top_tail_share[k] = float(((codes == top_g) & tail_mask).sum()) / float(n_tail)

    return {
        "between_sample_share": bshare,
        "top_sample": np.asarray(top_sample, dtype=str),
        "top_sample_tail_share": top_tail_share,
    }


def within_sample_scale(glm_res: dict, K: int) -> np.ndarray:
    """Frisch-Waugh-Lovell rescaling factor ``sqrt(1 - between_sample_share)``.

    Because :func:`programfinder._feature_split.fit_feature_split_glm` standardizes
    each IC globally before adding sample fixed effects, fitted coefficients on
    sample-collinear axes are inflated by ``1 / sqrt(1 - between_sample_share)``.
    Multiplying ``coef`` by this factor puts effects on the 1 within-sample SD
    scale (and equals ``1.0`` when no sample fixed effects were included).
    """
    params = glm_res.get("params", {})
    if params.get("sample_key") is None or "between_sample_share" not in glm_res:
        return np.ones(K, dtype=np.float64)
    bsh = np.asarray(glm_res["between_sample_share"], dtype=np.float64)
    return np.where(np.isfinite(bsh), np.sqrt(np.maximum(1.0 - bsh, 0.0)), 1.0)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median of finite 1-D ``values`` with strictly positive ``weights``."""
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    cw = np.cumsum(weights[order])
    idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(v[min(idx, v.size - 1)])


def pole_feature_support(
    loadings: np.ndarray,
    glm_res: dict,
    *,
    m_top: int = 50,
    alpha: float = 0.05,
) -> dict[str, np.ndarray]:
    """Per-pole within-sample feature support from a ``feature_split_glm`` result.

    For each IC ``k`` and pole ``s in {+1, -1}``, computes:

    - ``n_sig_{pos,neg}``: number of fitted features with ``q < alpha`` and
      sign-concordant ``s * coef > 0``.
    - ``beta_within_{pos,neg}``: squared-loading-weighted median of signed
      within-sample effects ``s * coef * scale_within`` over the top ``m_top``
      fitted features loaded on pole ``s`` (robust both to tight ~15-gene
      programs and to low-count non-significant outliers).
    - ``conf_top_{pos,neg}``: squared-loading-weighted fraction of those top
      ``m_top`` fitted features confirmed at ``q < alpha`` with concordant sign.
    """
    L = np.asarray(loadings, dtype=np.float64)
    K = L.shape[1]
    feats = np.asarray(glm_res["features"], dtype=np.int64)
    coef = np.asarray(glm_res["coef"], dtype=np.float64)
    qval = np.asarray(glm_res["qvalue"], dtype=np.float64)
    scale_w = within_sample_scale(glm_res, K)
    coef_w = coef * scale_w[None, :]

    out = {
        "scale_within": scale_w,
        "n_sig_pos": np.zeros(K, dtype=np.int64),
        "n_sig_neg": np.zeros(K, dtype=np.int64),
        "beta_within_pos": np.full(K, np.nan, dtype=np.float64),
        "beta_within_neg": np.full(K, np.nan, dtype=np.float64),
        "conf_top_pos": np.zeros(K, dtype=np.float64),
        "conf_top_neg": np.zeros(K, dtype=np.float64),
    }
    if "r_ab" in glm_res:
        out["r_ab"] = np.asarray(glm_res["r_ab"], dtype=np.float64)
    if "r_ab_within" in glm_res:
        out["r_ab_within"] = np.asarray(glm_res["r_ab_within"], dtype=np.float64)
    if "cv_train_r" in glm_res:
        out["cv_train_r"] = np.asarray(glm_res["cv_train_r"], dtype=np.float64)

    if feats.size == 0:
        return out

    L_fit = L[feats]
    m_take = max(1, int(m_top))
    a_cut = float(alpha)

    for k in range(K):
        lk = L_fit[:, k]
        ck = coef[:, k]
        cwk = coef_w[:, k]
        qk = qval[:, k]
        fin_q = np.isfinite(qk)
        fin_c = np.isfinite(cwk)

        for sign, pfx in ((1.0, "pos"), (-1.0, "neg")):
            sig = fin_q & (qk < a_cut) & ((sign * ck) > 0.0)
            out[f"n_sig_{pfx}"][k] = int(sig.sum())

            slk = sign * lk
            cand = np.flatnonzero((slk > 0.0) & fin_c)
            if cand.size == 0:
                continue
            top_local = cand[np.argsort(-slk[cand])[: min(m_take, cand.size)]]
            w = slk[top_local] ** 2
            w_sum = float(w.sum())
            if w_sum <= 0.0:
                continue
            out[f"beta_within_{pfx}"][k] = _weighted_median(sign * cwk[top_local], w)
            out[f"conf_top_{pfx}"][k] = float((sig[top_local] * w).sum() / w_sum)

    return out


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
    sample_level_share: float = 0.75,
) -> dict[str, np.ndarray]:
    """Assign view-time component architecture and primary pole from continuous stats."""
    K = len(tail_pos)
    arch = np.empty(K, dtype=object)
    primary = np.empty(K, dtype=object)
    tp = np.asarray(tail_pos, dtype=np.float64)
    tn = np.asarray(tail_neg, dtype=np.float64)
    tsym = np.asarray(tail_symmetry, dtype=np.float64)

    if not modality_support:
        reach_cut = (
            float(norm.ppf(1.0 - float(tail_q))) + 0.174
            if min_tail_reach is None
            else float(min_tail_reach)
        )
        two_cell_tails = (tsym >= float(min_tail_symmetry)) & (np.minimum(tp, tn) >= reach_cut)
        pos_sup = tp >= reach_cut
        neg_sup = tn >= reach_cut
        for k in range(K):
            if bool(two_cell_tails[k]):
                arch[k] = "two_tail_axis"
                primary[k] = "+/-"
            elif int(orientation[k]) > 0:
                arch[k] = "one_tail"
                primary[k] = "+"
            elif int(orientation[k]) < 0:
                arch[k] = "one_tail"
                primary[k] = "-"
            else:
                arch[k] = "symmetric"
                primary[k] = "+/-"
        return {
            "architecture": np.asarray(arch, dtype=str),
            "primary_pole": np.asarray(primary, dtype=str),
            "pos_supported": pos_sup,
            "neg_supported": neg_sup,
        }

    # With GLM support already filtering out Gaussian noise, symmetric continuous
    # gradients (e.g. Mitochondrial / Ribosomal) qualify as two_tail_axis by
    # tail_symmetry alone unless an explicit min_tail_reach is requested.
    two_cell_tails = tsym >= float(min_tail_symmetry)
    if min_tail_reach is not None:
        two_cell_tails = two_cell_tails & (np.minimum(tp, tn) >= float(min_tail_reach))

    pos_sup = np.zeros(K, dtype=bool)
    neg_sup = np.zeros(K, dtype=bool)
    for sup in modality_support.values():
        bp = np.asarray(sup["beta_within_pos"], dtype=np.float64)
        bn = np.asarray(sup["beta_within_neg"], dtype=np.float64)
        cp = np.asarray(sup["conf_top_pos"], dtype=np.float64)
        cn = np.asarray(sup["conf_top_neg"], dtype=np.float64)
        np_ = np.asarray(sup["n_sig_pos"], dtype=np.int64)
        nn_ = np.asarray(sup["n_sig_neg"], dtype=np.int64)
        pos_sup |= (
            np.isfinite(bp)
            & (bp >= float(min_beta_within))
            & (cp >= float(min_conf))
            & (np_ >= int(min_n_sig))
        )
        neg_sup |= (
            np.isfinite(bn)
            & (bn >= float(min_beta_within))
            & (cn >= float(min_conf))
            & (nn_ >= int(min_n_sig))
        )

    bsh = np.asarray(between_sample_share_arr, dtype=np.float64)
    for k in range(K):
        p_ok = bool(pos_sup[k])
        n_ok = bool(neg_sup[k])
        if not p_ok and not n_ok:
            if np.isfinite(bsh[k]) and bsh[k] >= float(sample_level_share):
                arch[k] = "unassessable_sample"
            else:
                arch[k] = "unconfirmed"
            primary[k] = "-" if int(orientation[k]) < 0 else "+"
        elif p_ok and n_ok:
            if bool(two_cell_tails[k]):
                arch[k] = "two_tail_axis"
                primary[k] = "+/-"
            else:
                arch[k] = "one_tail_repressed"
                if int(orientation[k]) < 0:
                    primary[k] = "-"
                elif int(orientation[k]) > 0:
                    primary[k] = "+"
                else:
                    primary[k] = "+" if float(tp[k]) >= float(tn[k]) else "-"
        elif p_ok:
            arch[k] = "one_tail"
            primary[k] = "+"
        else:
            arch[k] = "one_tail"
            primary[k] = "-"

    return {
        "architecture": np.asarray(arch, dtype=str),
        "primary_pole": np.asarray(primary, dtype=str),
        "pos_supported": pos_sup,
        "neg_supported": neg_sup,
    }
