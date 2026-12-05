"""Summary figures for multi-modal weight selection and joint PCA rank scan (matplotlib)."""

from __future__ import annotations

import numpy as np

__all__ = ["mcv_weight_sweep", "joint_rank_scan", "rank_scan"]

RNA_COLOR = "#1f77b4"
ATAC_COLOR = "#d62728"
ACCENT = "#2ca02c"
MUTED = "#7f7f7f"
SECONDARY = "#ff7f0e"


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _unwrap_spec(obj, key: str, expected_field: str, hint: str) -> dict:
    if isinstance(obj, dict) and expected_field in obj:
        return obj
    uns = getattr(obj, "uns", None)
    if uns is not None and key in uns and expected_field in uns[key]:
        return uns[key]
    raise KeyError(f"no {hint} result found (expected dict or adata.uns[{key!r}])")


def mcv_weight_sweep(
    obj,
    key: str = "pf_mcv_weight_sweep",
    *,
    k: int | None = None,
    scope: str | None = None,
    figsize=(10.5, 4.2),
    save=None,
):
    """Plot the zero-prior MCV modality weight sweep and RNA vs. ATAC Pareto frontier.

    Left panel: held-out excess variance explained (``%`` of each modality's
    unimodal maximum) versus ATAC weight ``w in [0, 1]``, marking the selected
    Utopia knee ``w*``.
    Right panel: RNA vs. ATAC Pareto frontier with the Utopia point
    ``(100%, 100%)`` and Utopia / geometric-mean / min-retention knees.
    """
    spec = _unwrap_spec(obj, key, "table", "tl.mcv_weight_sweep")
    import pandas as pd

    plt = _plt()

    pk = int(k) if k is not None else int(spec["primary_k"])
    use_scope = scope if scope is not None else str(spec["primary_scope"])
    if use_scope not in spec["knees"]:
        raise KeyError(
            f"scope {use_scope!r} not in MCV knees; available: {list(spec['knees'])}"
        )
    if str(pk) not in spec["knees"][use_scope]:
        avail = sorted(int(x) for x in spec["knees"][use_scope])
        raise KeyError(f"k={pk} not in MCV eval_ks; available: {avail}")

    df = pd.DataFrame(spec["table"])
    sub = df[(df["k"] == pk) & (df["key"] != "rand")].sort_values("w_atac")
    w = sub["w_atac"].to_numpy(dtype=np.float64)
    col_r = "rna_within_pct" if use_scope == "within_sample" else "rna_pool_pct"
    col_a = "atac_within_pct" if use_scope == "within_sample" else "atac_pool_pct"
    r_pct = sub[col_r].to_numpy(dtype=np.float64)
    a_pct = sub[col_a].to_numpy(dtype=np.float64)
    knee = spec["knees"][use_scope][str(pk)]
    w_star = float(knee["w_utopia"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Panel 1: held-out % of unimodal max vs w
    ax1.plot(w, r_pct, "o-", color=RNA_COLOR, lw=1.8, ms=4.5, label="RNA held-out")
    ax1.plot(w, a_pct, "s-", color=ATAC_COLOR, lw=1.8, ms=4.5, label="ATAC held-out")
    ax1.axhline(100.0, color=MUTED, ls=":", lw=1.0, alpha=0.8)
    ax1.axvline(w_star, color=ACCENT, ls="--", lw=1.3, label=f"Utopia knee w*={w_star:.3f}")
    ax1.set_title(
        f"1. Held-out retention vs ATAC weight (K={pk}, {use_scope})", loc="left", fontsize=10
    )
    ax1.set_xlabel("ATAC weight w (0 = RNA-only, 1 = ATAC-only)", fontsize=9)
    ax1.set_ylabel("% of unimodal max excess R²", fontsize=9)
    ax1.set_xlim(-0.03, 1.03)
    ax1.legend(fontsize=8, frameon=False, loc="lower center")
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Panel 2: RNA vs ATAC Pareto frontier
    ax2.plot(r_pct, a_pct, "-o", color="#444444", lw=1.5, ms=4.5, alpha=0.85, zorder=2)
    ax2.scatter(
        [100.0], [100.0], marker="*", s=140, color="#222222", zorder=5,
        label="Utopia (100%, 100%)",
    )
    ax2.scatter(
        [knee["rna_pct_at_utopia"]],
        [knee["atac_pct_at_utopia"]],
        s=90,
        color=ACCENT,
        edgecolors="white",
        linewidths=0.8,
        zorder=6,
        label=(
            f"Utopia w*={w_star:.3f} "
            f"({knee['rna_pct_at_utopia']:.1f}%, {knee['atac_pct_at_utopia']:.1f}%)"
        ),
    )
    if abs(knee["w_geom"] - w_star) > 1e-6:
        ax2.scatter(
            [knee["rna_pct_at_geom"]],
            [knee["atac_pct_at_geom"]],
            marker="D",
            s=55,
            color=SECONDARY,
            zorder=5,
            label=f"Geom mean w={knee['w_geom']:.3f}",
        )
    # Annotate key w labels cleanly without crowding
    label_ws = {0.0, 0.5, w_star, 1.0}
    for wi, ri, ai in zip(w, r_pct, a_pct, strict=True):
        if any(abs(wi - lw) < 1e-4 for lw in label_ws):
            ax2.annotate(
                f"{wi:g}",
                xy=(ri, ai),
                xytext=(4, -10 if wi == 1.0 else 4),
                textcoords="offset points",
                fontsize=7.5,
                color="#333333",
            )
    ax2.set_title(f"2. RNA vs ATAC Pareto frontier (K={pk})", loc="left", fontsize=10)
    ax2.set_xlabel("RNA held-out (% of w=0 max)", fontsize=9)
    ax2.set_ylabel("ATAC held-out (% of w=1 max)", fontsize=9)
    ax2.legend(fontsize=8, frameon=False, loc="lower left")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def joint_rank_scan(
    obj,
    key: str = "pf_joint_rank_scan",
    *,
    scope: str | None = None,
    k: int | None = None,
    figsize=(10.5, 4.2),
    save=None,
):
    """Plot the joint PCA rank scan plateau and prefix-CCA canonical correlation spectrum.

    Left panel: mean reproducible direction count (plus individual fold points)
    versus candidate PCA rank, with the ``y = k`` reference and detected
    plateau ``selected_rank``. When both ``pooled`` and ``within_library``
    scopes were computed, both curves are shown.
    Right panel: canonical correlation spectrum at ``k`` (default: the detected
    ``scan_pca_rank``) versus the permutation null cutoff ``null_max_r``.
    """
    spec = _unwrap_spec(obj, key, "counts", "tl.joint_rank_scan")
    import pandas as pd

    plt = _plt()

    primary_scope = scope if scope is not None else str(spec["selection_scope"])
    if primary_scope not in spec["scopes"]:
        raise KeyError(
            f"scope {primary_scope!r} not in scan scopes; available: {list(spec['scopes'])}"
        )

    counts_df = pd.DataFrame(spec["counts"])
    spectra_df = pd.DataFrame(spec["spectra"])
    candidates = np.asarray(spec["candidates"], dtype=np.int64)
    sel = spec["scopes"][primary_scope]
    eval_k = int(k) if k is not None else int(sel["scan_pca_rank"])
    if eval_k not in set(candidates.tolist()):
        raise KeyError(f"k={eval_k} not in candidates={candidates.tolist()}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Panel 1: reproducible count vs candidate PCA rank
    ax1.plot(candidates, candidates, color=MUTED, ls="--", lw=1.1, label="all pass (y = k)")
    scope_order = [primary_scope] + [s for s in spec["scopes"] if s != primary_scope]
    palette = {primary_scope: RNA_COLOR}
    for s in scope_order[1:]:
        palette[s] = SECONDARY

    for sc in scope_order:
        sub = counts_df[counts_df["scope"] == sc]
        agg = sub.groupby("pca_rank")["reproducible"].agg(["mean", "std"]).reindex(candidates)
        mean_y = agg["mean"].to_numpy(dtype=np.float64)
        std_y = np.nan_to_num(agg["std"].to_numpy(dtype=np.float64), nan=0.0)
        col = palette[sc]
        ls = "-" if sc == primary_scope else "--"
        ax1.plot(candidates, mean_y, f"o{ls}", color=col, lw=1.9, ms=5.0, label=f"{sc} mean")
        if np.any(std_y > 0):
            ax1.fill_between(
                candidates,
                np.maximum(mean_y - std_y, 0.0),
                mean_y + std_y,
                color=col,
                alpha=0.16,
                linewidth=0,
            )
        if sc == primary_scope:
            for _, fdf in sub.groupby("fold"):
                ax1.scatter(
                    fdf["pca_rank"], fdf["reproducible"], s=18, color=col, alpha=0.45, zorder=2
                )

    ax1.axvline(sel["scan_pca_rank"], color=ACCENT, ls=":", lw=1.2)
    ax1.axhline(sel["inferred_rank"], color=ACCENT, ls=":", lw=1.2)
    ax1.scatter(
        [sel["scan_pca_rank"]],
        [sel["mean_reproducible"]],
        s=80,
        color=ACCENT,
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
        label=f"selected rank = {sel['inferred_rank']} (at k={sel['scan_pca_rank']})",
    )
    ax1.set_title("1. Reproducible directions vs candidate PCA rank", loc="left", fontsize=10)
    ax1.set_xlabel("Candidate joint PCA rank (k)", fontsize=9)
    ax1.set_ylabel("# canonical directions > null_max_r", fontsize=9)
    ax1.set_xticks(candidates)
    ax1.legend(fontsize=8, frameon=False, loc="upper left")
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Panel 2: canonical correlation spectrum at eval_k vs null_max_r
    sp_sub = spectra_df[(spectra_df["scope"] == primary_scope) & (spectra_df["pca_rank"] == eval_k)]
    ct_sub = counts_df[(counts_df["scope"] == primary_scope) & (counts_df["pca_rank"] == eval_k)]
    mean_null = float(ct_sub["null_max_r"].mean())

    for fold_idx, fdf in sp_sub.groupby("fold"):
        fdf = fdf.sort_values("direction")
        ax2.plot(
            fdf["direction"], fdf["canonical_r"], "-", lw=1.2, alpha=0.45,
            color=RNA_COLOR, label="fold spectrum" if fold_idx == 0 else None,
        )
    agg_sp = sp_sub.groupby("direction")["canonical_r"].mean().sort_index()
    dirs = agg_sp.index.to_numpy(dtype=np.int64)
    vals = agg_sp.to_numpy(dtype=np.float64)
    above = vals > mean_null
    ax2.plot(dirs, vals, "-", color="#222222", lw=1.6, label="mean canonical r", zorder=3)
    if above.any():
        ax2.scatter(dirs[above], vals[above], s=18, color=ACCENT, zorder=4, label="> null cutoff")
    if (~above).any():
        ax2.scatter(
            dirs[~above], vals[~above], s=14, color=MUTED, alpha=0.6,
            zorder=4, label="<= null cutoff",
        )
    ax2.axhline(
        mean_null, color=ATAC_COLOR, ls="--", lw=1.2, label=f"perm null max r = {mean_null:.3f}"
    )
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_title(
        f"2. Prefix CCA spectrum at k={eval_k} ({primary_scope})", loc="left", fontsize=10
    )
    ax2.set_xlabel("Canonical direction index", fontsize=9)
    ax2.set_ylabel("Held-out feature-half canonical r", fontsize=9)
    ax2.legend(fontsize=8, frameon=False, loc="upper right")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def rank_scan(
    obj,
    key: str = "pf_rank_scan",
    *,
    scope: str | None = None,
    k: int | None = None,
    figsize=(10.5, 4.2),
    save=None,
):
    """Plot unimodal :func:`programfinder.tl.rank_scan` plateau and prefix-CCA spectrum."""
    return joint_rank_scan(obj, key=key, scope=scope, k=k, figsize=figsize, save=save)
