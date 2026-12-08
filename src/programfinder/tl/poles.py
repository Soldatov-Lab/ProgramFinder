"""Component tail geometry, orientation, and per-pole support (``pf.tl.classify_poles``)."""

from __future__ import annotations

import numpy as np

from .. import _poles, _stability

__all__ = ["classify_poles"]


def _is_glm_result(obj) -> bool:
    return isinstance(obj, dict) and "coef" in obj and "features" in obj and "qvalue" in obj


def _discover_glm_keys(gica_spec: dict, glm_keys) -> dict[str, str]:
    """Resolve modality-label -> subkey mapping inside ``adata.uns[gica_key]``."""
    if glm_keys is None:
        found: dict[str, str] = {}
        if "feature_split_glm" in gica_spec and _is_glm_result(gica_spec["feature_split_glm"]):
            mod = gica_spec["feature_split_glm"].get("params", {}).get("modality")
            found[str(mod) if mod is not None else "features"] = "feature_split_glm"
        for sk in sorted(gica_spec):
            if sk.startswith("feature_split_glm_") and _is_glm_result(gica_spec[sk]):
                mod = gica_spec[sk].get("params", {}).get("modality")
                label = str(mod) if mod is not None else sk.removeprefix("feature_split_glm_")
                found[label] = sk
        return found

    if isinstance(glm_keys, str):
        if glm_keys not in gica_spec or not _is_glm_result(gica_spec[glm_keys]):
            raise KeyError(f"no feature_split_glm result at adata.uns[gica_key][{glm_keys!r}]")
        mod = gica_spec[glm_keys].get("params", {}).get("modality")
        return {str(mod) if mod is not None else "features": glm_keys}

    if isinstance(glm_keys, dict):
        out = {}
        for label, sk in glm_keys.items():
            if sk not in gica_spec or not _is_glm_result(gica_spec[sk]):
                raise KeyError(f"no feature_split_glm result at adata.uns[gica_key][{sk!r}]")
            out[str(label)] = str(sk)
        return out

    out = {}
    for sk in glm_keys:
        if sk not in gica_spec or not _is_glm_result(gica_spec[sk]):
            raise KeyError(f"no feature_split_glm result at adata.uns[gica_key][{sk!r}]")
        mod = gica_spec[sk].get("params", {}).get("modality")
        label = str(mod) if mod is not None else sk.removeprefix("feature_split_glm_")
        out[label] = str(sk)
    return out


def _loadings_for_glm(adata, gica_key: str, glm_res: dict) -> np.ndarray:
    loadings_all = np.asarray(adata.varm[f"{gica_key}_loadings"], dtype=np.float64)
    mod = glm_res.get("params", {}).get("modality")
    if mod is None:
        return loadings_all
    pca_key = adata.uns[gica_key]["params"]["use_key"]
    jp = adata.uns.get(pca_key, {})
    offsets = jp.get("feature_offsets", {})
    if mod not in offsets:
        raise KeyError(
            f"modality {mod!r} not found in adata.uns[{pca_key!r}]['feature_offsets']"
        )
    lo, hi = offsets[mod]
    return loadings_all[int(lo) : int(hi)]


def classify_poles(
    adata,
    *,
    gica_key: str = "pf_gica",
    sample_key: str | None = None,
    glm_keys=None,
    tail_q: float = 0.01,
    m_top: int = 50,
    alpha: float = 0.05,
    n_boot: int = 200,
    z_thresh: float = 3.0,
    seed: int = 0,
    key_added: str = "poles",
    copy: bool = False,
):
    """Compute continuous cell-space tail geometry, orientation, and per-pole GLM support.

    Runs strictly on CPU and never mutates ``adata.obsm[f"X_{gica_key}"]`` or
    ``adata.varm[f"{gica_key}_loadings"]``. Continuous statistics are stored under
    ``adata.uns[gica_key][key_added]`` and converted to view-time architecture
    calls (``two_tail_axis``, ``one_tail_repressed``, ``one_tail``,
    ``unassessable_sample``, ``unconfirmed``) by :func:`programfinder.get.pole_table`.

    Works both right after :func:`programfinder.tl.gica` (cell-space tails and
    orientation only) and after :func:`programfinder.tl.feature_split_glm`
    (auto-discovering unimodal ``feature_split_glm`` or multimodal
    ``feature_split_glm_<modality>`` results).

    Parameters
    ----------
    adata : AnnData
        AnnData carrying a :func:`programfinder.tl.gica` fit under ``gica_key``.
    gica_key : str, default ``"pf_gica"``
        Key under ``adata.uns`` / ``adata.obsm`` / ``adata.varm``.
    sample_key : str or None, default ``None``
        Column in ``adata.obs`` identifying biological samples / donors. If
        ``None``, inferred from the discovered ``feature_split_glm`` params when
        present in ``adata.obs``.
    glm_keys : str, sequence of str, dict, or None, default ``None``
        Override automatic discovery of ``feature_split_glm*`` subkeys inside
        ``adata.uns[gica_key]``.
    tail_q : float, default ``0.01``
        Extreme quantile defining ``tail_pos`` (``1 - tail_q``) and ``tail_neg``
        (``tail_q``) reach in MAD-``z`` units (Gaussian = ``2.33`` at ``0.01``).
    m_top : int, default ``50``
        Number of top positive / negative loaded fitted features per IC used to
        compute robust median ``beta_within`` and top-tail confirmation rate.
    alpha : float, default ``0.05``
        FDR threshold for per-pole significant feature counts and top-tail
        confirmation.
    n_boot : int, default ``200``
        Number of cell-level bootstrap draws for orientation confidence
        intervals. Set to ``0`` to orient deterministically without bootstrap.
    z_thresh : float, default ``3.0``
        MAD-standardized activity threshold defining tail cells for
        ``top_sample_tail_share``.
    seed : int, default ``0``
        Random seed for bootstrap resampling.
    key_added : str, default ``"poles"``
        Subkey under ``adata.uns[gica_key]`` where results are stored.
    copy : bool, default ``False``
        If ``True``, operate on and return a copy of ``adata``.
    """
    adata = adata.copy() if copy else adata
    if gica_key not in adata.uns:
        raise KeyError(f"adata.uns[{gica_key!r}] not found; run tl.gica first")
    act_key = f"X_{gica_key}"
    if act_key not in adata.obsm:
        raise KeyError(f"adata.obsm[{act_key!r}] not found; run tl.gica first")

    gica_spec = adata.uns[gica_key]
    A = np.asarray(adata.obsm[act_key], dtype=np.float64)
    _, _, _, z_mad = _poles.mad_tail_reach(A, tail_q=float(tail_q))
    boot = _poles.bootstrap_activity_tails(
        A, tail_q=float(tail_q), n_boot=int(n_boot), seed=int(seed)
    )
    eff_supp = _stability.effective_support(A)

    glm_map = _discover_glm_keys(gica_spec, glm_keys)

    resolved_sample_key = sample_key
    if resolved_sample_key is None:
        for sk in glm_map.values():
            cand_sk = gica_spec[sk].get("params", {}).get("sample_key")
            if cand_sk is not None and cand_sk in adata.obs:
                resolved_sample_key = str(cand_sk)
                break

    samples = None
    if resolved_sample_key is not None:
        if resolved_sample_key not in adata.obs:
            raise KeyError(f"sample_key {resolved_sample_key!r} not found in adata.obs")
        samples = adata.obs[resolved_sample_key].astype(str).to_numpy()

    dom = _poles.sample_tail_dominance(
        A, z_mad, samples, boot["orientation"], z_thresh=float(z_thresh)
    )

    modality_support: dict[str, dict[str, np.ndarray]] = {}
    for label, sk in glm_map.items():
        glm_res = gica_spec[sk]
        L_mod = _loadings_for_glm(adata, gica_key, glm_res)
        modality_support[label] = _poles.pole_feature_support(
            L_mod, glm_res, m_top=int(m_top), alpha=float(alpha)
        )

    is_joint = any(
        gica_spec[sk].get("params", {}).get("modality") is not None for sk in glm_map.values()
    )

    gica_spec[key_added] = {
        "tail_pos": boot["tail_pos"],
        "tail_neg": boot["tail_neg"],
        "tail_symmetry": boot["tail_symmetry"],
        "tail_pos_lo": boot["tail_pos_lo"],
        "tail_neg_lo": boot["tail_neg_lo"],
        "diff_lo": boot["diff_lo"],
        "diff_hi": boot["diff_hi"],
        "orientation": boot["orientation"],
        "effective_support": eff_supp,
        "between_sample_share": dom["between_sample_share"],
        "top_sample": dom["top_sample"],
        "top_sample_tail_share": dom["top_sample_tail_share"],
        "modality_support": modality_support,
        "glm_keys": glm_map,
        "is_joint": bool(is_joint),
        "params": {
            "gica_key": gica_key,
            "sample_key": resolved_sample_key,
            "tail_q": float(tail_q),
            "m_top": int(m_top),
            "alpha": float(alpha),
            "n_boot": int(n_boot),
            "z_thresh": float(z_thresh),
            "seed": int(seed),
        },
    }
    return adata if copy else None
