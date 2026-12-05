"""Summary figure for ``tl.rank_screen`` (matplotlib): GLM and/or cross-split plateaus."""

from __future__ import annotations

import numpy as np

__all__ = ["rank_screen"]

INK, MUTED = "#2a1c14", "#7c6858"
AMBER, TEAL, GREEN, SLATE = "#b45309", "#0f766e", "#4d7c0f", "#a89885"


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _swarm_offsets(values, *, max_width=0.34, y_tol_frac=0.032, log_y=False):
    """Deterministic beeswarm x-offsets in ``[-max_width, +max_width]`` (no seaborn needed)."""
    y = np.asarray(values, dtype=np.float64)
    offsets = np.zeros(y.size, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(y))
    if finite.size <= 1:
        return offsets
    yv = np.log10(np.maximum(y[finite], 1e-12)) if log_y else y[finite]
    span = float(yv.max() - yv.min())
    if span <= 1e-12:
        offsets[finite] = np.linspace(-max_width, max_width, finite.size)
        return offsets
    tol = max(span * y_tol_frac, 1e-9)
    step = max_width / max(4.0, np.sqrt(finite.size))
    order = finite[np.argsort(yv)]
    placed_y = []
    placed_x = []
    candidates = [0.0, *(s * ring * step for ring in range(1, 40) for s in (1, -1))]
    min_gap = step * 0.92
    for idx in order:
        yi = np.log10(max(y[idx], 1e-12)) if log_y else y[idx]
        neighbors_x = [
            px for py, px in zip(placed_y, placed_x, strict=True) if abs(py - yi) < tol
        ]
        chosen = next(
            (c for c in candidates if all(abs(c - nx) >= min_gap for nx in neighbors_x)),
            0.0,
        )
        chosen = float(np.clip(chosen, -max_width, max_width))
        offsets[idx] = chosen
        placed_y.append(yi)
        placed_x.append(chosen)
    return offsets


def _style_axis(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("ICA rank", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _plot_beeswarm(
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
        dx = _swarm_offsets(vals, max_width=0.34, log_y=log_y)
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
    """Plot the screening plateau(s) and per-IC distributions from ``tl.rank_screen``.

    Adapts automatically to ``method``:

    - ``"glm"``: 2 panels — GLM-hit plateau and per-IC GLM hits beeswarm.
    - ``"cross_split"``: 2 panels — cross-split reproducibility plateau
      (mean ``+/-`` 1 sd across splits) and per-IC ``r_sym`` beeswarm.
    - ``"both"``: 3 panels — overlaid GLM + cross-split plateaus, per-IC GLM
      hits beeswarm, and per-IC cross-split ``r_sym`` beeswarm.
    """
    if key not in adata.uns or "summary" not in adata.uns[key]:
        raise KeyError(f"no rank screen under adata.uns[{key!r}]; run tl.rank_screen first")
    plt = _plt()
    spec = adata.uns[key]
    ranks = np.asarray(spec["ranks"], dtype=np.int64)
    s = spec["summary"]
    per_rank = spec["per_rank"]
    params = spec.get("params", {})

    has_glm = "n_glm_pass" in s
    has_cs = "n_cross_split_pass" in s
    if not (has_glm or has_cs):
        raise KeyError(f"no GLM or cross-split summary in adata.uns[{key!r}]")

    n_panels = 3 if (has_glm and has_cs) else 2
    if figsize is None:
        figsize = (15.0, 4.2) if n_panels == 3 else (10.5, 4.2)

    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    ax1 = axes[0]

    # Panel 1: plateau(s) vs y = r
    ax1.plot(ranks, ranks, color=MUTED, ls="--", lw=1.2, label="all pass (y = r)")
    if has_glm:
        split = params.get("count_split")
        n_pass = np.asarray(s["n_glm_pass"], dtype=np.int64)
        lbl = f"count-split ({split:.0%})" if split is not None else "in-sample"
        ax1.plot(ranks, n_pass, "o-", color=TEAL, lw=2.0, ms=5.5, label=f"GLM ({lbl})")
        plateau = int(n_pass.max())
        if plateau > 0:
            first_idx = int(np.argmax(n_pass == plateau))
            ax1.axhline(plateau, color=TEAL, ls=":", lw=1.0, alpha=0.8)
            ax1.annotate(
                f"GLM plateau = {plateau} (r >= {int(ranks[first_idx])})",
                xy=(int(ranks[first_idx]), plateau),
                xytext=(0.36, 0.24 if has_cs else 0.22),
                textcoords="axes fraction",
                fontsize=8.2,
                color=TEAL,
                arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.9},
            )
    if has_cs:
        min_r = float(params.get("min_r", 0.30))
        n_splits = int(params.get("n_splits", 1))
        cs_pass = np.asarray(s["n_cross_split_pass"], dtype=np.float64)
        cs_std = np.asarray(
            s.get("n_cross_split_pass_std", np.zeros_like(cs_pass)), dtype=np.float64
        )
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
                    f"plateau = {cs_plateau:.1f} (r >= {int(ranks[first_cs])})",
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
        p1_ylabel = f"# ICs with >= {int(params.get('min_hits', 5))} GLM hits"
    else:
        p1_title = "1. Reproducible ICs vs rank (cross-split)"
        p1_ylabel = f"# ICs with r_sym >= {float(params.get('min_r', 0.30)):g}"
    _style_axis(ax1, p1_title, p1_ylabel)
    ax1.set_xticks(ranks)
    ax1.legend(fontsize=8, frameon=False, loc="upper left")

    next_ax = 1
    if has_glm:
        split = params.get("count_split")
        _plot_beeswarm(
            axes[next_ax],
            ranks,
            per_rank,
            extract=lambda scr: (
                np.maximum(np.asarray(scr["glm_n_hits"], dtype=np.float64), 0.5),
                np.asarray(scr.get("is_new", np.ones(len(scr["glm_n_hits"]), bool)), dtype=bool)
                if highlight_new
                else np.ones(len(scr["glm_n_hits"]), dtype=bool),
            ),
            threshold=float(params.get("min_hits", 5)),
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
        min_r = float(params.get("min_r", 0.30))
        _plot_beeswarm(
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
            title=f"{next_ax + 1}. Cross-split reproducibility per IC",
            ylabel="cross-split |r_sym| (mean across splits)",
            ylim=(-0.02, 1.04),
            show_legend=True,
        )

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
