"""Accessors that return stored results as labelled pandas objects."""

from __future__ import annotations

import numpy as np

from .pp import residual_operator as operator  # noqa: F401  (re-exported)

__all__ = [
    "activities", "copy_number_table", "loadings", "operator", "pcs",
    "rank_screen_table", "screen_table", "stability_table",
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


def screen_table(adata, key="pf_gica", *, rank=None):
    """One row per IC with all four rank-screening metrics.

    For a single-fit ``tl.gica_screen`` pass ``key="pf_gica"`` (default) and
    ``rank=None``. For a multi-rank ``tl.rank_screen`` pass
    ``key="pf_rank_screen"`` and the integer ``rank`` of interest.
    """
    import pandas as pd

    if key not in adata.uns:
        raise KeyError(f"adata.uns[{key!r}] not found")
    spec = adata.uns[key]
    if rank is not None:
        if "per_rank" not in spec:
            raise KeyError(f"no per_rank screen under {key!r}; run tl.rank_screen first")
        rkey = str(int(rank))
        if rkey not in spec["per_rank"]:
            available = sorted(int(k) for k in spec["per_rank"])
            raise KeyError(f"rank {rank} not in {key!r}; available ranks: {available}")
        scr = spec["per_rank"][rkey]
    else:
        if "screen" not in spec:
            raise KeyError(f"no screen results under {key!r}; run tl.gica_screen first")
        scr = spec["screen"]

    if "glm_n_hits" in scr:
        r = len(scr["glm_n_hits"])
        table = pd.DataFrame(index=[f"c{k}" for k in range(r)])
        table["glm_n_hits"] = np.asarray(scr["glm_n_hits"], dtype=np.int64)
        table["glm_pass"] = np.asarray(scr["glm_pass"], dtype=bool)
        if "merge_effective_rank" in scr:
            partner = np.asarray(scr["split_partner"], dtype=np.int64)
            table["merge_effective_rank"] = np.asarray(
                scr["merge_effective_rank"], dtype=np.float64
            )
            table["merge_mean_abs_corr"] = np.asarray(scr["merge_mean_abs_corr"], dtype=np.float64)
            table["loading_coherence"] = np.asarray(scr["loading_coherence"], dtype=np.float64)
            table["loading_coherence_z"] = np.asarray(scr["loading_coherence_z"], dtype=np.float64)
            table["split_partner"] = [f"c{p}" if p >= 0 else "" for p in partner]
            if "split_partner_r" in scr:
                table["split_partner_r"] = np.asarray(scr["split_partner_r"], dtype=np.float64)
            table["split_max_abs_r"] = np.asarray(scr["split_max_abs_r"], dtype=np.float64)
            table["split_mask"] = np.asarray(scr["split_mask"], dtype=bool)
            table["knn_coherence"] = np.asarray(scr["knn_coherence"], dtype=np.float64)
            table["salt_and_pepper"] = np.asarray(scr["salt_and_pepper"], dtype=bool)
        if "is_new" in scr:
            table["is_new"] = np.asarray(scr["is_new"], dtype=bool)
            pm = np.asarray(scr["prev_match"], dtype=np.int64)
            table["prev_match"] = [f"c{p}" if p >= 0 else "" for p in pm]
            table["prev_match_r"] = np.asarray(scr["prev_match_r"], dtype=np.float64)
            table["prev_max_abs_r"] = np.asarray(scr["prev_max_abs_r"], dtype=np.float64)
    elif "cross_split_mean_r_sym" in scr:
        r = len(scr["cross_split_mean_r_sym"])
        table = pd.DataFrame(index=[f"c{k}" for k in range(r)])
        table["cross_split_mean_r_sym"] = np.asarray(
            scr["cross_split_mean_r_sym"], dtype=np.float64
        )
        table["cross_split_std_r_sym"] = np.asarray(
            scr["cross_split_std_r_sym"], dtype=np.float64
        )
        table["cross_split_mean_r_min"] = np.asarray(
            scr["cross_split_mean_r_min"], dtype=np.float64
        )
        table["cross_split_pass"] = np.asarray(scr["cross_split_pass"], dtype=bool)
    else:
        raise KeyError(f"unrecognized screen payload under {key!r}")
    return table


_RANK_SCREEN_ALL_COLUMNS = (
    "n_glm_pass",
    "frac_glm_pass",
    "median_glm_hits",
    "n_cross_split_pass",
    "n_cross_split_pass_std",
    "frac_cross_split_pass",
    "median_cross_split_r",
    "min_cross_split_r",
    "mean_merge_effective_rank",
    "median_merge_effective_rank",
    "max_merge_effective_rank",
    "median_loading_coherence",
    "median_loading_coherence_z",
    "max_split_abs_r",
    "median_split_abs_r",
    "median_split_partner_r",
    "n_split",
    "median_knn_coherence",
    "min_knn_coherence",
    "n_salt_and_pepper",
    "n_clean",
)

_RANK_SCREEN_NEW_COLUMNS = (
    "n_new",
    "new_n_glm_pass",
    "new_frac_glm_pass",
    "new_median_glm_hits",
    "new_mean_merge_effective_rank",
    "new_median_merge_effective_rank",
    "new_max_merge_effective_rank",
    "new_median_loading_coherence",
    "new_median_loading_coherence_z",
    "new_max_split_abs_r",
    "new_median_split_abs_r",
    "new_median_split_partner_r",
    "new_n_split",
    "new_median_knn_coherence",
    "new_min_knn_coherence",
    "new_n_salt_and_pepper",
    "new_n_clean",
    "new_median_prev_max_r",
    "carried_min_match_r",
)


def rank_screen_table(adata, key="pf_rank_screen", *, scope="both"):
    """One row per screened rank with the aggregated screening summary.

    ``scope`` selects which summary columns to return:

    - ``"new"``: metrics computed over the ``r - r_prev`` newly learned ICs at
      each rank (plus ``carried_min_match_r``);
    - ``"all"``: metrics computed over all ``r`` ICs at each rank;
    - ``"both"`` (default): both sets of columns.
    """
    import pandas as pd

    if scope not in ("both", "new", "all"):
        raise ValueError(f"scope must be 'both', 'new', or 'all', got {scope!r}")
    if key not in adata.uns or "summary" not in adata.uns[key]:
        raise KeyError(f"no rank screen under {key!r}; run tl.rank_screen first")
    summary = adata.uns[key]["summary"]
    ranks = np.asarray(adata.uns[key]["ranks"], dtype=np.int64)
    if scope == "all":
        want = _RANK_SCREEN_ALL_COLUMNS
    elif scope == "new":
        want = _RANK_SCREEN_NEW_COLUMNS
    else:
        want = _RANK_SCREEN_ALL_COLUMNS + _RANK_SCREEN_NEW_COLUMNS
    ordered = [c for c in want if c in summary]
    if scope == "both":
        extra = [c for c in summary if c != "rank" and c not in ordered]
        ordered = ordered + extra
    cols = {k: np.asarray(summary[k]) for k in ordered}
    return pd.DataFrame(cols, index=pd.Index(ranks, name="rank"))
