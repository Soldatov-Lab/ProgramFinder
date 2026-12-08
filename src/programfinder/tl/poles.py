"""Component tail geometry, orientation, and per-pole support (``pf.tl.classify_poles``)."""

from __future__ import annotations

import warnings

import numpy as np

from .. import _poles, _stability

__all__ = ["classify_poles"]


def _is_glm_result(obj) -> bool:
    return isinstance(obj, dict) and "coef" in obj and "features" in obj and "qvalue" in obj


def _glm_label(sk: str, res: dict) -> str:
    mod = res.get("params", {}).get("modality")
    if mod is not None:
        return str(mod)
    return "features" if sk == "feature_split_glm" else sk.removeprefix("feature_split_glm_")


def _discover_glm_keys(gica_spec: dict, glm_keys) -> dict[str, str]:
    """Resolve modality-label -> subkey mapping inside ``adata.uns[gica_key]``."""
    if isinstance(glm_keys, dict):
        items = [(str(lbl), str(sk)) for lbl, sk in glm_keys.items()]
    else:
        if glm_keys is None:
            cand = (
                "feature_split_glm",
                *(k for k in sorted(gica_spec) if k.startswith("feature_split_glm_")),
            )
            keys = [sk for sk in cand if sk in gica_spec and _is_glm_result(gica_spec[sk])]
        else:
            keys = [glm_keys] if isinstance(glm_keys, str) else [str(sk) for sk in glm_keys]
        items = [(None, sk) for sk in keys]

    out: dict[str, str] = {}
    for raw_label, sk in items:
        if sk not in gica_spec or not _is_glm_result(gica_spec[sk]):
            raise KeyError(f"no feature_split_glm result at adata.uns[gica_key][{sk!r}]")
        label = _glm_label(sk, gica_spec[sk]) if raw_label is None else raw_label
        if label in out:
            raise ValueError(
                f"duplicate GLM modality label {label!r} from {out[label]!r} and {sk!r}; "
                "pass explicit glm_keys={label: subkey}"
            )
        out[label] = sk
    return out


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
    ``unassessable_sample``, ``unconfirmed``, or ``symmetric`` in cell-only mode)
    by :func:`programfinder.get.pole_table`.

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

    # Fail fast on parameter, key, sample, and feature-alignment checks before bootstrapping.
    if float(z_thresh) <= 0.0:
        raise ValueError(f"z_thresh must be > 0, got {z_thresh!r}")
    if int(m_top) < 1:
        raise ValueError(f"m_top must be >= 1, got {m_top!r}")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}")
    if int(n_boot) < 0:
        raise ValueError(f"n_boot must be >= 0, got {n_boot!r}")

    gica_spec = adata.uns[gica_key]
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

    modality_support: dict[str, dict[str, np.ndarray]] = {}
    unadjusted_glms: list[str] = []
    for label, sk in glm_map.items():
        glm_res = gica_spec[sk]
        if resolved_sample_key is not None and glm_res.get("params", {}).get("sample_key") is None:
            unadjusted_glms.append(sk)
        L_mod, var_names_mod = _poles.loadings_for_glm(adata, gica_key, glm_res)
        modality_support[label] = _poles.pole_feature_support(
            L_mod, glm_res, m_top=int(m_top), alpha=float(alpha), var_names=var_names_mod
        )

    if unadjusted_glms:
        warnings.warn(
            f"sample_key={resolved_sample_key!r} was supplied to tl.classify_poles, but "
            f"GLM result(s) {unadjusted_glms} were fit without sample_key; beta_within uses "
            "unadjusted scale=1.0",
            UserWarning,
            stacklevel=2,
        )

    A = np.asarray(adata.obsm[act_key], dtype=np.float64)
    boot = _poles.bootstrap_activity_tails(
        A, tail_q=float(tail_q), n_boot=int(n_boot), seed=int(seed)
    )
    eff_supp = _stability.effective_support(A)
    dom = _poles.sample_tail_dominance(
        A, boot["z_mad"], samples, boot["orientation"], z_thresh=float(z_thresh)
    )

    # Preserve stored between_sample_share when sample_key lived only on target_adata.obs.
    if samples is None:
        for sk in glm_map.values():
            stored_bsh = gica_spec[sk].get("between_sample_share")
            if stored_bsh is not None:
                arr = np.asarray(stored_bsh, dtype=np.float64)
                if arr.shape == (A.shape[1],) and np.any(np.isfinite(arr)):
                    dom["between_sample_share"] = arr
                    break

    gica_spec[key_added] = {
        "tail_pos": boot["tail_pos"],
        "tail_neg": boot["tail_neg"],
        "tail_symmetry": boot["tail_symmetry"],
        "orientation": boot["orientation"],
        "effective_support": eff_supp,
        "between_sample_share": dom["between_sample_share"],
        "top_sample": dom["top_sample"],
        "top_sample_tail_share": dom["top_sample_tail_share"],
        "modality_support": modality_support,
        "glm_keys": glm_map,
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
