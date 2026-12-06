"""Summary figure for ``tl.rank_screen`` (matplotlib): GLM and/or cross-split plateaus."""

from __future__ import annotations

import numpy as np

from .genomic import INK, MUTED, _plt

__all__ = ["rank_screen"]

AMBER, TEAL, GREEN, SLATE = "#b45309", "#0f766e", "#4d7c0f", "#a89885"


def _style_axis(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("ICA rank", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _plot_strip(
    ax,
    ranks,
    per_rank,
    *,
    extract,
    threshold,
    hi_color,
    hi_label,
    lo_label,
    lo_alpha,
    title,
    ylabel,
    log_y=False,
    ylim=None,
    show_legend=True,
):
    positions = np.arange(len(ranks), dtype=np.float64)
    labeled_hi = False
    labeled_lo = False
    for pos, r in zip(positions, ranks, strict=True):
        vals, hi_mask = extract(per_rank[str(int(r))])
        dx = np.random.default_rng(int(r)).uniform(-0.24, 0.24, size=vals.size)
        lo_mask = ~hi_mask
        if lo_mask.any():
            ax.scatter(
                pos + dx[lo_mask], vals[lo_mask], s=18, color=SLATE, alpha=lo_alpha,
                edgecolors="none", zorder=2, label=lo_label if not labeled_lo else None,
            )
            labeled_lo = True
        if hi_mask.any():
            ax.scatter(
                pos + dx[hi_mask], vals[hi_mask], s=24, color=hi_color, alpha=0.92,
                edgecolors="white", linewidths=0.4, zorder=3,
                label=hi_label if not labeled_hi else None,
            )
            labeled_hi = True
        med = float(np.median(vals))
        ax.plot([pos - 0.25, pos + 0.25], [med, med], color=INK, lw=1.2, alpha=0.6, zorder=4)

    if log_y:
        ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.axhline(threshold, color=MUTED, ls=":", lw=1.0, zorder=1)
    _style_axis(ax, title, ylabel)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(int(r)) for r in ranks])
    if show_legend:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=8, frameon=False, loc="lower left")


def rank_screen(
    adata,
    key="pf_rank_screen",
    *,
    highlight_new=True,
    figsize=None,
    save=None,
):
    """Plot the screening plateau(s) and per-rank distributions from ``tl.rank_screen``.

    Adapts automatically to ``method``:

    - ``"glm"``: 2 panels — GLM-hit plateau and per-IC GLM hits strip plot.
    - ``"cross_split"``: 2 panels — cross-split reproducibility plateau
      (mean ``+/-`` 1 sd across splits) and match-rank ``r_sym`` strip plot.
    - ``"both"``: 3 panels — overlaid GLM + cross-split plateaus, per-IC GLM
      hits, and cross-split match-rank ``r_sym``.
    """
    if key not in adata.uns or "summary" not in adata.uns[key]:
        raise KeyError(f"no rank screen under adata.uns[{key!r}]; run tl.rank_screen first")
    plt = _plt()
    spec = adata.uns[key]
    ranks = np.asarray(spec["ranks"], dtype=np.int64)
    s = spec["summary"]
    per_rank = spec["per_rank"]
    params = spec["params"]

    has_glm = "n_glm_pass" in s
    has_cs = "n_cross_split_pass" in s
    n_panels = 3 if (has_glm and has_cs) else 2
    if figsize is None:
        figsize = (15.0, 4.2) if n_panels == 3 else (10.5, 4.2)

    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    ax1 = axes[0]

    ax1.plot(ranks, ranks, color=MUTED, ls="--", lw=1.2, label="all pass (y = r)")
    if has_glm:
        split = params["count_split"]
        n_pass = np.asarray(s["n_glm_pass"], dtype=np.int64)
        lbl = f"count-split ({split:.0%})" if split is not None else "in-sample"
        ax1.plot(ranks, n_pass, "o-", color=TEAL, lw=2.0, ms=5.5, label=f"GLM ({lbl})")
        plateau = int(n_pass.max())
        if plateau > 0:
            first_idx = int(np.argmax(n_pass == plateau))
            ax1.axhline(plateau, color=TEAL, ls=":", lw=1.0, alpha=0.8)
            ax1.annotate(
                f"GLM peak = {plateau} (r = {int(ranks[first_idx])})",
                xy=(int(ranks[first_idx]), plateau),
                xytext=(0.36, 0.24 if has_cs else 0.22),
                textcoords="axes fraction",
                fontsize=8.2,
                color=TEAL,
                arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.9},
            )
    if has_cs:
        min_r = float(params["min_r"])
        n_splits = int(params["n_splits"])
        cs_pass = np.asarray(s["n_cross_split_pass"], dtype=np.float64)
        cs_std = np.asarray(s["n_cross_split_pass_std"], dtype=np.float64)
        ax1.plot(
            ranks, cs_pass, "s-", color=GREEN, lw=2.0, ms=5.2,
            label=f"cross-split (r_sym >= {min_r:g}, {n_splits}x)",
        )
        if np.any(cs_std > 0):
            ax1.fill_between(
                ranks,
                np.maximum(cs_pass - cs_std, 0.0),
                cs_pass + cs_std,
                color=GREEN,
                alpha=0.18,
                linewidth=0,
            )
        cs_plateau = float(cs_pass.max())
        if cs_plateau > 0:
            first_cs = int(np.argmax(cs_pass == cs_plateau))
            ax1.axhline(cs_plateau, color=GREEN, ls=":", lw=1.0, alpha=0.8)
            if not has_glm:
                ax1.annotate(
                    f"peak = {cs_plateau:.1f} (r = {int(ranks[first_cs])})",
                    xy=(int(ranks[first_cs]), cs_plateau),
                    xytext=(0.42, 0.22),
                    textcoords="axes fraction",
                    fontsize=8.5,
                    color=GREEN,
                    arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 0.9},
                )

    if has_glm and has_cs:
        p1_title, p1_ylabel = "1. Passing ICs vs rank (GLM + cross-split)", "# passing ICs"
    elif has_glm:
        p1_title = "1. Passing ICs vs rank (GLM plateau)"
        p1_ylabel = f"# ICs with >= {int(params['min_hits'])} GLM hits"
    else:
        p1_title = "1. Reproducible ICs vs rank (cross-split)"
        p1_ylabel = f"# ICs with r_sym >= {float(params['min_r']):g}"
    _style_axis(ax1, p1_title, p1_ylabel)
    ax1.set_xticks(ranks)
    ax1.legend(fontsize=8, frameon=False, loc="upper left")

    next_ax = 1
    if has_glm:
        split = params["count_split"]
        _plot_strip(
            axes[next_ax],
            ranks,
            per_rank,
            extract=lambda scr: (
                np.maximum(np.asarray(scr["glm_n_hits"], dtype=np.float64), 0.5),
                np.asarray(scr["is_new"], dtype=bool)
                if highlight_new
                else np.ones(len(scr["glm_n_hits"]), dtype=bool),
            ),
            threshold=float(params["min_hits"]),
            hi_color=AMBER,
            hi_label="new IC",
            lo_label="carried-over",
            lo_alpha=0.55,
            title="2. Held-out GLM hits per IC" if split is not None else "2. GLM hits per IC",
            ylabel="significant features (log, 0 -> 0.5)",
            log_y=True,
            show_legend=highlight_new,
        )
        next_ax += 1
    if has_cs:
        min_r = float(params["min_r"])
        _plot_strip(
            axes[next_ax],
            ranks,
            per_rank,
            extract=lambda scr: (
                np.asarray(scr["cross_split_mean_r_sym"], dtype=np.float64),
                np.asarray(scr["cross_split_pass"], dtype=bool),
            ),
            threshold=min_r,
            hi_color=GREEN,
            hi_label=f"r_sym >= {min_r:g}",
            lo_label="below min_r",
            lo_alpha=0.65,
            title=f"{next_ax + 1}. Cross-split reproducibility (match rank)",
            ylabel="cross-split |r_sym| (mean across splits)",
            ylim=(-0.02, 1.04),
            show_legend=True,
        )

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
