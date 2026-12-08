"""Accessors that return stored results as labelled pandas objects."""

from __future__ import annotations

import numpy as np

from . import _poles
from .pp import residual_operator as operator

__all__ = [
    "activities", "copy_number_table", "feature_split_glm_features",
    "feature_split_glm_table", "joint_rank_scan_table",
    "joint_rank_screen_table", "joint_rank_spectra_table", "joint_screen_table",
    "loadings", "mcv_weight_table",
    "operator", "pcs", "pole_table", "program_features",
    "rank_scan_table", "rank_screen_table", "screen_table", "stability_table",
]


def _frame(values, index, prefix):
    import pandas as pd

    values = np.asarray(values)
    columns = [f"{prefix}{k}" for k in range(values.shape[1])]
    return pd.DataFrame(values, index=index, columns=columns)


def activities(adata, key="pf_gica"):
    """Cells x components activities of ``tl.gica`` as a DataFrame."""
    return _frame(adata.obsm[f"X_{key}"], adata.obs_names, "c")


def loadings(adata, key="pf_gica"):
    """Features x components loadings of ``tl.gica`` as a DataFrame."""
    return _frame(adata.varm[f"{key}_loadings"], adata.var_names, "c")


def pcs(adata, key="pf_pca"):
    """Cells x components residual PCA scores as a DataFrame."""
    return _frame(adata.obsm[f"X_{key}"], adata.obs_names, "PC")


def stability_table(adata, key="pf_gica"):
    """One row per component with every reliability statistic that was computed."""
    import pandas as pd

    spec = adata.uns[key]
    if "stability" not in spec:
        raise KeyError(f"no stability results under {key!r}; run tl.gica_stability first")
    stab = spec["stability"]
    r = len(stab["effective_support"])
    table = pd.DataFrame(index=[f"c{k}" for k in range(r)])
    table["excess_kurtosis"] = np.asarray(spec["excess_kurtosis"])
    table["effective_support"] = np.asarray(stab["effective_support"])
    if "schedule" in stab:
        table["schedule_worst_abs_r"] = np.asarray(stab["schedule"]["worst_abs_r"])
    if "feature_bootstrap" in stab:
        table["bootstrap_worst_abs_r"] = np.asarray(stab["feature_bootstrap"]["worst_abs_r"])
    if "split_half" in stab:
        table["split_half_abs_cos_min"] = np.asarray(stab["split_half"]["abs_cos_min"])
    table["stable"] = np.asarray(stab["stable"], bool)
    if "dependence" in spec:
        dep = spec["dependence"]
        z = np.asarray(dep["zE"] if dep["statistic"] == "energy" else dep["zD"])
        top = np.asarray(dep["partners"])[:, 0]
        table["top_partner"] = [f"c{t}" if t >= 0 else "" for t in top]
        table["top_partner_z"] = [float(z[k, t]) if t >= 0 else np.nan for k, t in enumerate(top)]
    if "groups" in stab:
        grp = stab["groups"]
        table["group"] = [
            "" if g is None else "+".join(f"c{m}" for m in g) for g in grp["group_of"]
        ]
        table["group_worst_min_cancorr"] = np.asarray(grp["group_worst"], float)
        table["group_refits_below_gate"] = np.asarray(grp["group_below_gate"], int)
        table["verdict"] = list(grp["verdict"])
    if "copy_number" in spec:
        table = table.join(copy_number_table(adata, key))
    return table


def copy_number_table(adata, key="pf_gica"):
    """One row per component: the four copy-number statistics, where each peaks, routes and call."""
    import pandas as pd

    spec = adata.uns[key]
    if "copy_number" not in spec:
        raise KeyError(f"no copy-number routes under {key!r}; run tl.copy_number_routes first")
    cn = spec["copy_number"]
    columns = ["chrom_share", "chrom_share_chrom", "chrom_share_pole", "run_z", "run_chrom",
               "run_start", "run_end", "run_sign", "opposite_arms_z", "opposite_arms_chrom",
               "top_arm", "top_arm_z", "second_chrom_arm", "second_chrom_arm_z"]
    table = pd.DataFrame({c: np.asarray(cn[c]) for c in columns})
    table.index = [f"c{k}" for k in range(len(table))]
    routes = cn["routes"]
    table["cn_routes"] = ["+".join(r for r in routes if routes[r][k]) for k in range(len(table))]
    table["copy_number"] = np.asarray(cn["copy_number"], bool)
    return table


def _fmt_partner(indices):
    return [f"c{p}" if p >= 0 else "" for p in np.asarray(indices, dtype=np.int64)]


def _unwrap_screen_spec(obj, key, expected_field):
    if isinstance(obj, dict) and expected_field in obj:
        return obj
    uns = getattr(obj, "uns", None)
    if uns is not None and key in uns and expected_field in uns[key]:
        return uns[key]
    raise KeyError(f"no rank screen under {key!r}; run tl.rank_screen first")


def screen_table(adata, key="pf_rank_screen", *, rank=None, method=None):
    """Per-IC GLM or match-rank cross-split table from ``rank_screen`` / ``joint_rank_screen``.

    Parameters
    ----------
    adata : AnnData or dict
        AnnData on which :func:`programfinder.tl.rank_screen` was run, or the
        dictionary returned by :func:`programfinder.tl.joint_rank_screen`.
    key : str, default ``"pf_rank_screen"``
        Key under ``adata.uns``.
    rank : int or None
        Screened rank to inspect; defaults to ``spec["plateau_rank"]``.
    method : ``"glm"``, ``"cross_split"``, or ``None``
        Which screening table to return. ``None`` selects ``"glm"`` when GLM
        results are present, otherwise ``"cross_split"``. Pass
        ``method="cross_split"`` to inspect the cross-split match-rank order
        statistics on a ``method="both"`` run.
    """
    import pandas as pd

    spec = _unwrap_screen_spec(adata, key, "per_rank")
    if method is not None and method not in ("glm", "cross_split"):
        raise ValueError(f"method must be 'glm', 'cross_split', or None, got {method!r}")
    if rank is None:
        if method == "cross_split" and "cross_split_plateau_rank" in spec:
            rank = int(spec["cross_split_plateau_rank"])
        else:
            rank = int(spec["plateau_rank"])
    rkey = str(int(rank))
    if rkey not in spec["per_rank"]:
        available = sorted(int(k) for k in spec["per_rank"])
        raise KeyError(f"rank {rank} not in {key!r}; available ranks: {available}")
    scr = spec["per_rank"][rkey]

    if method is None:
        method = "glm" if "glm_n_hits" in scr else "cross_split"

    if method == "glm":
        if "glm_n_hits" not in scr:
            raise KeyError(f"no GLM screen results under {key!r} at rank {rank}")
        cols = {
            "glm_n_hits": np.asarray(scr["glm_n_hits"], dtype=np.int64),
            "glm_pass": np.asarray(scr["glm_pass"], dtype=bool),
        }
        for m in spec.get("modalities", []):
            if f"glm_n_hits_{m}" in scr:
                cols[f"glm_n_hits_{m}"] = np.asarray(scr[f"glm_n_hits_{m}"], dtype=np.int64)
            if f"glm_pass_{m}" in scr:
                cols[f"glm_pass_{m}"] = np.asarray(scr[f"glm_pass_{m}"], dtype=bool)
            if f"glm_r_ab_modality_{m}" in scr:
                cols[f"glm_r_ab_modality_{m}"] = np.asarray(
                    scr[f"glm_r_ab_modality_{m}"], dtype=np.float64
                )
            if f"glm_null_n_hits_{m}" in scr:
                cols[f"glm_null_n_hits_{m}"] = np.asarray(
                    scr[f"glm_null_n_hits_{m}"], dtype=np.int64
                )
        if "glm_r_ab" in scr:
            cols["glm_r_ab"] = np.asarray(scr["glm_r_ab"], dtype=np.float64)
        if "glm_cv_train_r" in scr:
            cols["glm_cv_train_r"] = np.asarray(scr["glm_cv_train_r"], dtype=np.float64)
        if "glm_null_n_hits" in scr:
            cols["glm_null_n_hits"] = np.asarray(scr["glm_null_n_hits"], dtype=np.int64)
        cols.update({
            "is_new": np.asarray(scr["is_new"], dtype=bool),
            "prev_match": _fmt_partner(scr["prev_match"]),
            "prev_match_r": np.asarray(scr["prev_match_r"], dtype=np.float64),
            "prev_max_abs_r": np.asarray(scr["prev_max_abs_r"], dtype=np.float64),
        })
        n = len(scr["glm_n_hits"])
        return pd.DataFrame(cols, index=pd.Index([f"c{k}" for k in range(n)], name="ic"))

    if "cross_split_mean_r_sym" not in scr:
        raise KeyError(f"no cross-split screen results under {key!r} at rank {rank}")
    cols = {
        c: np.asarray(scr[c], dtype=np.float64)
        for c in ("cross_split_mean_r_sym", "cross_split_std_r_sym", "cross_split_mean_r_min")
    }
    cols["cross_split_pass"] = np.asarray(scr["cross_split_pass"], dtype=bool)
    n = len(scr["cross_split_mean_r_sym"])
    index = pd.Index([f"match_{k + 1}" for k in range(n)], name="match_rank")
    return pd.DataFrame(cols, index=index)


def joint_screen_table(obj, key="pf_joint_rank_screen", *, rank=None):
    """Per-IC table from :func:`programfinder.tl.joint_rank_screen`."""
    return screen_table(obj, key=key, rank=rank, method="glm")


_RANK_SCREEN_ALL_COLUMNS = (
    "n_glm_pass",
    "frac_glm_pass",
    "median_glm_hits",
    "median_glm_r_ab",
    "median_glm_cv_train_r",
    "null_max_glm_hits",
    "n_cross_split_pass",
    "n_cross_split_pass_std",
    "frac_cross_split_pass",
    "median_cross_split_r",
    "min_cross_split_r",
)

_RANK_SCREEN_NEW_COLUMNS = (
    "n_new",
    "new_n_glm_pass",
    "new_frac_glm_pass",
    "new_median_glm_hits",
    "new_median_prev_max_r",
    "carried_min_match_r",
)


def rank_screen_table(adata, key="pf_rank_screen", *, scope="both"):
    """One row per screened rank with the aggregated screening summary.

    Accepts either an ``AnnData`` with ``adata.uns[key]`` or the result
    dictionary returned by :func:`programfinder.tl.joint_rank_screen`.

    ``scope`` selects which summary columns to return:

    - ``"new"``: metrics computed over the ``r - r_prev`` newly learned ICs at
      each rank (plus ``carried_min_match_r``);
    - ``"all"``: metrics computed over all ``r`` ICs at each rank;
    - ``"both"`` (default): both sets of columns.
    """
    import pandas as pd

    if scope not in ("both", "new", "all"):
        raise ValueError(f"scope must be 'both', 'new', or 'all', got {scope!r}")
    spec = _unwrap_screen_spec(adata, key, "summary")
    summary = spec["summary"]
    ranks = np.asarray(spec["ranks"], dtype=np.int64)
    mods = list(spec.get("modalities", []))
    mod_all = tuple(
        col
        for m in mods
        for col in (
            f"n_glm_pass_{m}",
            f"median_glm_hits_{m}",
            f"median_glm_r_ab_{m}",
            f"median_glm_r_ab_modality_{m}",
            f"null_max_glm_hits_{m}",
        )
    )
    mod_new = tuple(
        col
        for m in mods
        for col in (f"new_n_glm_pass_{m}", f"new_median_glm_hits_{m}")
    )
    want = {
        "all": _RANK_SCREEN_ALL_COLUMNS + mod_all,
        "new": _RANK_SCREEN_NEW_COLUMNS + mod_new,
        "both": _RANK_SCREEN_ALL_COLUMNS + mod_all + _RANK_SCREEN_NEW_COLUMNS + mod_new,
    }[scope]
    ordered = [c for c in want if c in summary]
    if scope == "both":
        ordered += sorted(c for c in summary if c != "rank" and c not in ordered)
    return pd.DataFrame(
        {k: np.asarray(summary[k]) for k in ordered}, index=pd.Index(ranks, name="rank")
    )


def joint_rank_screen_table(obj, key="pf_joint_rank_screen", *, scope="both"):
    """One row per screened rank from :func:`programfinder.tl.joint_rank_screen`."""
    return rank_screen_table(obj, key=key, scope=scope)


def _unwrap_joint_spec(obj, key, expected_field, hint):
    if isinstance(obj, dict) and expected_field in obj:
        return obj
    uns = getattr(obj, "uns", None)
    if uns is not None and key in uns and expected_field in uns[key]:
        return uns[key]
    raise KeyError(f"no {hint} result found (expected dict or adata.uns[{key!r}])")


def mcv_weight_table(obj, key="pf_mcv_weight_sweep", *, k=None, include_random=True):
    """Held-out MCV modality-weight sweep metrics as a tidy DataFrame.

    Accepts either the dictionary returned by :func:`programfinder.tl.mcv_weight_sweep`
    or an :class:`anndata.AnnData` with results stored under ``adata.uns[key]``.
    """
    import pandas as pd

    spec = _unwrap_joint_spec(obj, key, "table", "tl.mcv_weight_sweep")
    df = pd.DataFrame(spec["table"])
    if k is not None:
        df = df[df["k"] == int(k)]
    if not include_random:
        df = df[df["key"] != "rand"]
    return df.reset_index(drop=True)


def joint_rank_scan_table(obj, key="pf_joint_rank_scan", *, scope=None, aggregate=True):
    """Per-rank (or per-fold) summary of :func:`programfinder.tl.joint_rank_scan`.

    When ``aggregate=True`` (default), averages across CV folds per
    ``(scope, pca_rank)`` and adds ``gain_to_next`` for plateau inspection.
    When ``aggregate=False``, returns the fold-level DataFrame.
    """
    import pandas as pd

    spec = _unwrap_joint_spec(obj, key, "counts", "tl.joint_rank_scan")
    df = pd.DataFrame(spec["counts"])
    if scope is not None:
        if scope not in set(df["scope"].unique()):
            raise KeyError(
                f"scope {scope!r} not in joint_rank_scan; available: {sorted(df['scope'].unique())}"
            )
        df = df[df["scope"] == scope]
    if not aggregate:
        return df.reset_index(drop=True)

    parts = []
    for sc, sub in df.groupby("scope", sort=False):
        agg = (
            sub.groupby("pca_rank", as_index=True)
            .agg(
                mean_reproducible=("reproducible", "mean"),
                std_reproducible=("reproducible", "std"),
                mean_null_max_r=("null_max_r", "mean"),
                mean_min_passing_r=("min_passing_r", "mean"),
            )
            .sort_index()
        )
        agg["std_reproducible"] = agg["std_reproducible"].fillna(0.0)
        agg["gain_to_next"] = agg["mean_reproducible"].shift(-1) - agg["mean_reproducible"]
        agg.insert(0, "scope", sc)
        parts.append(agg)
    out = pd.concat(parts, axis=0)
    if scope is not None or len(parts) == 1:
        return out.drop(columns=["scope"])
    return out.reset_index().set_index(["scope", "pca_rank"])


def rank_scan_table(obj, key="pf_rank_scan", *, scope=None, aggregate=True):
    """Per-rank (or per-fold) summary of unimodal :func:`programfinder.tl.rank_scan`."""
    return joint_rank_scan_table(obj, key=key, scope=scope, aggregate=aggregate)


def joint_rank_spectra_table(obj, key="pf_joint_rank_scan", *, scope=None, pca_rank=None):
    """Per-direction canonical correlation spectrum from ``tl.joint_rank_scan``."""
    import pandas as pd

    spec = _unwrap_joint_spec(obj, key, "spectra", "tl.joint_rank_scan")
    df = pd.DataFrame(spec["spectra"])
    if scope is not None:
        df = df[df["scope"] == scope]
    if pca_rank is not None:
        df = df[df["pca_rank"] == int(pca_rank)]
    return df.reset_index(drop=True)


def _resolve_feature_split_glm(adata, key, *, modality=None, result_key=None):
    if isinstance(adata, dict) and "r_ab" in adata:
        return adata
    if key not in adata.uns:
        raise KeyError(f"adata.uns[{key!r}] not found; run tl.gica and tl.feature_split_glm first")
    subkey = (
        result_key
        if result_key is not None
        else (f"feature_split_glm_{modality}" if modality is not None else "feature_split_glm")
    )
    if subkey not in adata.uns[key]:
        raise KeyError(
            f"no {subkey!r} under adata.uns[{key!r}]; run tl.feature_split_glm first"
        )
    return adata.uns[key][subkey]


def feature_split_glm_table(
    adata,
    key="pf_gica",
    *,
    modality=None,
    result_key=None,
    spike_support: float = 100.0,
    sample_level_share: float = 0.8,
):
    """One row per IC summarizing :func:`programfinder.tl.feature_split_glm`."""
    import pandas as pd

    res = _resolve_feature_split_glm(adata, key, modality=modality, result_key=result_key)
    K = len(res["r_ab"])
    table = pd.DataFrame(index=[f"c{k}" for k in range(K)])
    eff = np.asarray(res["effective_support"], dtype=np.float64)
    table["effective_support"] = eff
    table["spike"] = eff < float(spike_support)
    table["rebuilt_r"] = np.asarray(res["rebuilt_r"], dtype=np.float64)
    table["r_ab"] = np.asarray(res["r_ab"], dtype=np.float64)
    if "r_ab_modality" in res:
        table["r_ab_modality"] = np.asarray(res["r_ab_modality"], dtype=np.float64)
    if "cv_train_r" in res:
        table["cv_train_r"] = np.asarray(res["cv_train_r"], dtype=np.float64)
    if res["params"].get("sample_key") is not None:
        bshare = np.asarray(res["between_sample_share"], dtype=np.float64)
        table["between_sample_share"] = bshare
        table["sample_level"] = bshare >= float(sample_level_share)
    table["n_tested_genome"] = int(res["n_tested_genome"])
    table["n_features_fitted"] = int(res["n_features_fitted"])
    table["n_sig"] = np.asarray(res["n_sig"], dtype=np.int64)
    table["n_sig_fc"] = np.asarray(res["n_sig_fc"], dtype=np.int64)
    table["min_p"] = np.asarray(res["min_p"], dtype=np.float64)
    table["glm_frac_pos"] = np.asarray(res["glm_frac_pos"], dtype=np.float64)
    table["glm_frac_neg"] = np.asarray(res["glm_frac_neg"], dtype=np.float64)
    table["glm_frac"] = np.asarray(res["glm_frac"], dtype=np.float64)
    table["glm_fc_frac_pos"] = np.asarray(res["glm_fc_frac_pos"], dtype=np.float64)
    table["glm_fc_frac_neg"] = np.asarray(res["glm_fc_frac_neg"], dtype=np.float64)
    table["med_beta_pos"] = np.asarray(res["med_beta_pos"], dtype=np.float64)
    table["med_beta_neg"] = np.asarray(res["med_beta_neg"], dtype=np.float64)
    if "null" in res:
        nul = res["null"]
        table["null_n_features"] = int(nul["n_features_fitted"])
        table["null_n_sig"] = np.asarray(nul["n_sig"], dtype=np.int64)
        table["null_n_sig_fc"] = np.asarray(nul["n_sig_fc"], dtype=np.int64)
        table["null_glm_frac"] = np.asarray(nul["glm_frac"], dtype=np.float64)
    return table


def feature_split_glm_features(
    adata,
    component,
    key="pf_gica",
    *,
    modality=None,
    result_key=None,
    only_sig=False,
):
    """Per-feature GLM statistics for one IC from :func:`programfinder.tl.feature_split_glm`."""
    import pandas as pd

    res = _resolve_feature_split_glm(adata, key, modality=modality, result_key=result_key)
    K = len(res["r_ab"])
    k = _parse_component_index(component, K)

    feats = np.asarray(res["features"], dtype=np.int64)
    df = pd.DataFrame({
        "feature": np.asarray(res["feature_names"], dtype=str),
        "feature_index": feats,
        "built_half": np.asarray(res["built_half"], dtype=str),
        "coef": np.asarray(res["coef"][:, k], dtype=np.float64),
        "se": np.asarray(res["se"][:, k], dtype=np.float64),
        "pvalue": np.asarray(res["pvalue"][:, k], dtype=np.float64),
        "qvalue": np.asarray(res["qvalue"][:, k], dtype=np.float64),
        "status": np.asarray(res["status"], dtype=np.int32),
    })
    if only_sig:
        alpha = float(res["params"].get("alpha", 0.05))
        df = df.loc[np.isfinite(df["qvalue"]) & (df["qvalue"] < alpha)].copy()
    df = df.assign(_abs_coef=df["coef"].abs()).sort_values(
        ["qvalue", "_abs_coef"], ascending=[True, False], na_position="last"
    )
    return df.drop(columns=["_abs_coef"]).reset_index(drop=True)


def _parse_component_index(component, K: int) -> int:
    if isinstance(component, str) and component.startswith("c") and component[1:].isdigit():
        k = int(component[1:])
    else:
        k = int(component)
    if not (0 <= k < K):
        raise IndexError(f"component {component!r} out of range for K={K}")
    return k


def pole_table(
    adata,
    key="pf_gica",
    *,
    poles_key="poles",
    min_tail_symmetry: float = 0.70,
    min_tail_reach: float | None = None,
    min_beta_within: float = 0.055,
    min_conf: float = 0.40,
    min_n_sig: int = 10,
    sample_level_share: float = 0.80,
    spike_support: float = 100.0,
):
    """One row per IC summarizing :func:`programfinder.tl.classify_poles`.

    View-time ``architecture`` labels (``two_tail_axis``, ``one_tail_repressed``,
    ``one_tail``, ``unassessable_sample``, ``unconfirmed``, or ``symmetric`` in
    cell-only mode) are computed from stored continuous statistics so thresholds
    can be tuned without refitting.

    Parameters
    ----------
    adata : AnnData
        AnnData processed by :func:`programfinder.tl.classify_poles`.
    key, poles_key : str
        Keys under ``adata.uns`` locating gICA and pole statistics.
    min_tail_symmetry, min_tail_reach, min_beta_within, min_conf, min_n_sig : float or int
        View-time architecture thresholds (``min_tail_reach`` defaults to ``2.50``
        at ``tail_q=0.01`` in cell-only mode and is unset in GLM mode).
    sample_level_share : float, default ``0.80``
        ``between_sample_share`` cutoff for ``unassessable_sample`` (matches
        :func:`feature_split_glm_table`).
    spike_support : float, default ``100.0``
        ``effective_support`` threshold for the boolean ``spike`` flag.

    Returns
    -------
    pandas.DataFrame
    """
    import pandas as pd

    if key not in adata.uns or poles_key not in adata.uns[key]:
        raise KeyError(
            f"no pole classification under adata.uns[{key!r}][{poles_key!r}]; "
            "run tl.classify_poles first"
        )
    spec = adata.uns[key]
    p = spec[poles_key]
    mod_sup = p.get("modality_support", {})

    tail_pos = np.asarray(p["tail_pos"], dtype=np.float64)
    tail_neg = np.asarray(p["tail_neg"], dtype=np.float64)
    tail_symmetry = np.asarray(p["tail_symmetry"], dtype=np.float64)
    orientation = np.asarray(p["orientation"], dtype=np.int8)
    bshare = np.asarray(p["between_sample_share"], dtype=np.float64)
    eff = np.asarray(p["effective_support"], dtype=np.float64)
    tail_q = float(p.get("params", {}).get("tail_q", 0.01))
    K = len(tail_pos)

    cls = _poles.classify_architecture(
        tail_pos,
        tail_neg,
        tail_symmetry,
        orientation,
        bshare,
        mod_sup,
        tail_q=tail_q,
        min_tail_symmetry=min_tail_symmetry,
        min_tail_reach=min_tail_reach,
        min_beta_within=min_beta_within,
        min_conf=min_conf,
        min_n_sig=min_n_sig,
        sample_level_share=sample_level_share,
    )

    table = pd.DataFrame(
        {
            "architecture": cls["architecture"],
            "orientation": orientation.astype(np.int64),
            "primary_pole": cls["primary_pole"],
            "tail_pos": tail_pos,
            "tail_neg": tail_neg,
            "tail_symmetry": tail_symmetry,
            "effective_support": eff,
            "spike": eff < float(spike_support),
        },
        index=pd.Index([f"c{k}" for k in range(K)], name="ic"),
    )

    if p.get("params", {}).get("sample_key") is not None:
        table["between_sample_share"] = bshare
        table["top_sample"] = np.asarray(p["top_sample"], dtype=str)
        table["top_sample_tail_share"] = np.asarray(p["top_sample_tail_share"], dtype=np.float64)

    if mod_sup:
        table["pos_supported"] = cls["pos_supported"]
        table["neg_supported"] = cls["neg_supported"]
        multi = len(mod_sup) > 1 or (len(mod_sup) == 1 and next(iter(mod_sup)) != "features")
        for label, sup in mod_sup.items():
            sfx = f"_{label}" if multi else ""
            table[f"n_sig_pos{sfx}"] = np.asarray(sup["n_sig_pos"], dtype=np.int64)
            table[f"n_sig_neg{sfx}"] = np.asarray(sup["n_sig_neg"], dtype=np.int64)
            table[f"beta_within_pos{sfx}"] = np.asarray(sup["beta_within_pos"], dtype=np.float64)
            table[f"beta_within_neg{sfx}"] = np.asarray(sup["beta_within_neg"], dtype=np.float64)
            table[f"conf_top_pos{sfx}"] = np.asarray(sup["conf_top_pos"], dtype=np.float64)
            table[f"conf_top_neg{sfx}"] = np.asarray(sup["conf_top_neg"], dtype=np.float64)
            if "r_ab" in sup:
                table[f"r_ab{sfx}"] = np.asarray(sup["r_ab"], dtype=np.float64)

    if "copy_number" in spec:
        table["copy_number"] = np.asarray(spec["copy_number"]["copy_number"], dtype=bool)
    return table


def program_features(
    adata,
    component,
    key="pf_gica",
    *,
    pole: str = "primary",
    modality=None,
    result_key=None,
    poles_key: str = "poles",
    only_sig: bool = True,
    alpha: float | None = None,
    min_beta_within: float = 0.0,
    table=None,
):
    """Oriented per-feature within-sample GLM table for one component.

    Uses non-destructive orientation from :func:`programfinder.tl.classify_poles`
    so ``pole="primary"`` returns the active pole and ``pole="opposite"`` (or
    ``"repressed"``) returns the opposing pole regardless of raw ICA sign.

    Parameters
    ----------
    adata : AnnData
        AnnData with ``feature_split_glm`` (and optionally ``tl.classify_poles``).
    component : int or str
        Component index (``7`` or ``"c7"``).
    key, poles_key, modality, result_key : str or None
        Keys locating gICA, pole results, and optional GLM modality/subkey.
    pole : {"primary", "opposite", "repressed", "+", "-", "both"}, default ``"primary"``
        Pole to select and orient positively in ``signed_beta_within``.
    only_sig, alpha, min_beta_within : bool or float or None
        FDR filter (defaults to ``poles`` / ``glm`` ``alpha``) and effect-size cutoff.
    table : pandas.DataFrame or None
        Optional precomputed :func:`pole_table`.

    Returns
    -------
    pandas.DataFrame
    """
    import pandas as pd

    valid_poles = ("primary", "opposite", "repressed", "+", "-", "both")
    if pole not in valid_poles:
        raise ValueError(f"pole must be one of {valid_poles!r}, got {pole!r}")

    poles_spec = adata.uns.get(key, {}).get(poles_key)
    resolved_rkey = result_key
    if resolved_rkey is None and modality is None and poles_spec:
        gkeys = poles_spec.get("glm_keys", {})
        if len(gkeys) == 1:
            resolved_rkey = next(iter(gkeys.values()))

    res = _resolve_feature_split_glm(adata, key, modality=modality, result_key=resolved_rkey)
    K = len(res["r_ab"])
    k = _parse_component_index(component, K)

    L_mod, var_names_mod = _poles.loadings_for_glm(adata, key, res)
    L_fit = _poles.aligned_feature_loadings(L_mod, res, var_names=var_names_mod)
    L_sd = L_fit[:, k] / max(float(L_mod[:, k].std()), 1e-12)

    feats = np.asarray(res["features"], dtype=np.int64)
    coef = np.asarray(res["coef"][:, k], dtype=np.float64)
    se = np.asarray(res["se"][:, k], dtype=np.float64)
    scale_w = float(_poles.within_sample_scale(res, K)[k])
    beta_w = coef * scale_w
    se_w = se * scale_w
    pval = np.asarray(res["pvalue"][:, k], dtype=np.float64)
    qval = np.asarray(res["qvalue"][:, k], dtype=np.float64)

    pole_col = np.where(np.isfinite(coef), np.where(coef >= 0.0, "+", "-"), "")
    df = pd.DataFrame({
        "feature": np.asarray(res["feature_names"], dtype=str),
        "feature_index": feats,
        "pole": pole_col,
        "loading_sd": L_sd,
        "beta_within": beta_w,
        "se_within": se_w,
        "coef": coef,
        "pvalue": pval,
        "qvalue": qval,
    })

    if pole == "both":
        df["signed_beta_within"] = df["beta_within"].abs()
        df["signed_loading_sd"] = df["loading_sd"] * np.where(df["coef"] >= 0.0, 1.0, -1.0)
    else:
        if pole in ("primary", "opposite", "repressed"):
            ptbl = (
                table
                if table is not None
                else (pole_table(adata, key=key, poles_key=poles_key) if poles_spec is not None else None)
            )
            prim_sign = float(_poles.primary_sign(ptbl)[k]) if ptbl is not None else 1.0
            sign = prim_sign if pole == "primary" else -prim_sign
        else:
            sign = 1.0 if pole == "+" else -1.0
        df = df.loc[(sign * df["coef"]) > 0.0].copy()
        df["signed_beta_within"] = sign * df["beta_within"]
        df["signed_loading_sd"] = sign * df["loading_sd"]

    if only_sig:
        a_cut = (
            float(alpha)
            if alpha is not None
            else float(
                (poles_spec or {}).get("params", {}).get(
                    "alpha", res.get("params", {}).get("alpha", 0.05)
                )
            )
        )
        df = df.loc[np.isfinite(df["qvalue"]) & (df["qvalue"] < a_cut)].copy()
    if float(min_beta_within) > 0.0:
        df = df.loc[df["signed_beta_within"] >= float(min_beta_within)].copy()

    return df.sort_values(
        ["qvalue", "signed_beta_within"], ascending=[True, False], na_position="last"
    ).reset_index(drop=True)
