"""Component tail geometry, orientation, and per-pole support (``pf.tl.classify_poles``)."""

from __future__ import annotations

import warnings

import numpy as np

from .. import _poles, _stability

__all__ = ["classify_poles"]


def _is_glm_result(obj) -> bool:
    return isinstance(obj, dict) and "coef" in obj and "features" in obj and "qvalue" in obj


def _discover_glm_keys(gica_spec: dict, glm_keys) -> dict[str, str]:
    """Resolve modality-label -> subkey mapping inside ``adata.uns[gica_key]``."""
    if glm_keys is None:
        cand = (
            "feature_split_glm",
            *(k for k in sorted(gica_spec) if k.startswith("feature_split_glm_")),
        )
        keys = [sk for sk in cand if sk in gica_spec and _is_glm_result(gica_spec[sk])]
    else:
        keys = [glm_keys] if isinstance(glm_keys, str) else [str(sk) for sk in glm_keys]

    out: dict[str, str] = {}
    for sk in keys:
        if sk not in gica_spec or not _is_glm_result(gica_spec[sk]):
            raise KeyError(f"no feature_split_glm result at adata.uns[gica_key][{sk!r}]")
        mod = gica_spec[sk].get("params", {}).get("modality")
        if mod is not None:
            label = str(mod)
        elif sk == "feature_split_glm":
            label = "features"
        else:
            label = sk.removeprefix("feature_split_glm_")
        if label in out:
            raise ValueError(
                f"duplicate GLM modality label {label!r} from {out[label]!r} and {sk!r}"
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

    Runs strictly on CPU without mutating ``X_{gica_key}`` or ``{gica_key}_loadings``.
    Works both right after :func:`programfinder.tl.gica` (cell-only mode) and after
    :func:`programfinder.tl.feature_split_glm` (auto-discovering unimodal or multimodal
    GLM subkeys). Tabulate view-time architecture calls (``two_tail_axis``,
    ``one_tail_repressed``, ``one_tail``, ``unassessable_sample``, ``unconfirmed``,
    ``no_glm_support``, or ``symmetric`` in cell-only mode) with
    :func:`programfinder.get.pole_table`.

    Parameters
    ----------
    adata : AnnData
        AnnData with a :func:`programfinder.tl.gica` fit under ``gica_key``.
    gica_key, key_added : str
        gICA key under ``adata.uns`` / ``.obsm`` / ``.varm`` and output subkey.
    sample_key : str or None, default ``None``
        Column in ``adata.obs`` for sample/donor recurrence (inferred from GLM if unambiguous).
    glm_keys : str, sequence of str, or None, default ``None``
        Explicit ``feature_split_glm*`` subkey(s) under ``adata.uns[gica_key]``.
    tail_q, m_top, alpha, n_boot, z_thresh, seed : float or int
        Quantile reach, top-loaded feature count, FDR alpha, bootstrap draws, tail-cell
        cutoff, and RNG seed.
    copy : bool, default ``False``
        If ``True``, operate on and return a copy of ``adata``.
    """
    adata = adata.copy() if copy else adata
    if gica_key not in adata.uns:
        raise KeyError(f"adata.uns[{gica_key!r}] not found; run tl.gica first")
    act_key = f"X_{gica_key}"
    if act_key not in adata.obsm:
        raise KeyError(f"adata.obsm[{act_key!r}] not found; run tl.gica first")
    if float(z_thresh) <= 0.0:
        raise ValueError(f"z_thresh must be > 0, got {z_thresh!r}")

    gica_spec = adata.uns[gica_key]
    glm_map = _discover_glm_keys(gica_spec, glm_keys)

    glm_skeys = {
        str(gica_spec[sk].get("params", {}).get("sample_key"))
        for sk in glm_map.values()
        if gica_spec[sk].get("params", {}).get("sample_key") is not None
    }
    resolved_sample_key = sample_key
    if resolved_sample_key is None:
        if len(glm_skeys) > 1:
            raise ValueError(
                f"conflicting sample_key values across GLMs ({sorted(glm_skeys)}); "
                "pass explicit sample_key= or narrower glm_keys="
            )
        if len(glm_skeys) == 1:
            cand = next(iter(glm_skeys))
            if cand in adata.obs:
                resolved_sample_key = cand

    samples, had_obs_sample = None, False
    if resolved_sample_key is not None:
        if resolved_sample_key not in adata.obs:
            raise KeyError(f"sample_key {resolved_sample_key!r} not found in adata.obs")
        s_ser = adata.obs[resolved_sample_key]
        if s_ser.isna().any():
            raise ValueError(f"sample_key {resolved_sample_key!r} contains missing values")
        had_obs_sample = True
        samples = s_ser.to_numpy(dtype=str)
        if np.unique(samples).size <= 1:
            samples, resolved_sample_key = None, None

    modality_support: dict[str, dict[str, np.ndarray]] = {}
    for label, sk in glm_map.items():
        glm_res = gica_spec[sk]
        glm_sk = glm_res.get("params", {}).get("sample_key")
        if resolved_sample_key is not None and glm_sk != resolved_sample_key:
            detail = (
                "was fit without sample_key; beta_within uses unadjusted scale=1.0"
                if glm_sk is None
                else f"was fit with sample_key={glm_sk!r}"
            )
            warnings.warn(
                f"sample_key={resolved_sample_key!r} passed to tl.classify_poles, "
                f"but GLM {sk!r} {detail}",
                UserWarning,
                stacklevel=2,
            )
        L_mod, var_names = _poles.loadings_for_glm(adata, gica_key, glm_res)
        modality_support[label] = _poles.pole_feature_support(
            L_mod, glm_res, m_top=int(m_top), alpha=float(alpha), var_names=var_names
        )

    A = np.asarray(adata.obsm[act_key], dtype=np.float64)
    boot = _poles.bootstrap_activity_tails(
        A, tail_q=float(tail_q), n_boot=int(n_boot), seed=int(seed)
    )
    dom = _poles.sample_tail_dominance(
        A, boot.pop("z_mad"), samples, boot["orientation"], z_thresh=float(z_thresh)
    )
    if not had_obs_sample and len(glm_skeys) <= 1:
        for sk in glm_map.values():
            stored = gica_spec[sk].get("between_sample_share")
            if stored is not None and np.any(np.isfinite(stored)):
                dom["between_sample_share"] = np.asarray(stored, dtype=np.float64)
                break

    poles_res = {
        **boot,
        "effective_support": _stability.effective_support(A),
        **dom,
        "modality_support": modality_support,
        "glm_keys": glm_map,
        "params": {
            "sample_key": resolved_sample_key,
            "tail_q": float(tail_q),
            "m_top": int(m_top),
            "alpha": float(alpha),
            "n_boot": int(n_boot),
            "z_thresh": float(z_thresh),
            "seed": int(seed),
        },
    }
    # Reassign through adata.uns[gica_key] so classifying an AnnData view never mutates its parent.
    adata.uns[gica_key] = {**gica_spec, key_added: poles_res}
    return adata if copy else None
