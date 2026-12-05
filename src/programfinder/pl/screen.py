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
        k = finite.size
        grid = np.linspace(-max_width, max_width, k) if k > 1 else np.zeros(1)
        offsets[finite] = grid
        return offsets
    tol = max(span * y_tol_frac, 1e-9)
    step = max_width / max(4.0, np.sqrt(finite.size))
    order = finite[np.argsort(yv)]
    placed_y = []
    placed_x = []
    for idx in order:
        yi = np.log10(max(y[idx], 1e-12)) if log_y else y[idx]
        neighbors_x = [
            px for py, px in zip(placed_y, placed_x, strict=True) if abs(py - yi) < tol
        ]
        chosen = 0.0
        for ring in range(1, 40):
            if all(abs(chosen - nx) >= step * 0.92 for nx in neighbors_x):
                break
            cand_pos = ring * step
            cand_neg = -ring * step
            if all(abs(cand_pos - nx) >= step * 0.92 for nx in neighbors_x):
                chosen = cand_pos
                break
            if all(abs(cand_neg - nx) >= step * 0.92 for nx in neighbors_x):
                chosen = cand_neg
                break
        chosen = float(np.clip(chosen, -max_width, max_width))
        offsets[idx] = chosen
        placed_y.append(yi)
        placed_x.append(chosen)
    return offsets


def _plot_glm_beeswarm(ax, ranks, per_rank, *, min_hits, split, highlight_new, title):
    positions = np.arange(len(ranks), dtype=np.float64)
    for pos, r in zip(positions, ranks, strict=True):
        scr = per_rank[str(int(r))]
        vals = np.asarray(scr["glm_n_hits"], dtype=np.float64)
        is_new = np.asarray(scr.get("is_new", np.ones(vals.size, dtype=bool)), dtype=bool)
        vals_plot = np.maximum(vals, 0.5)
        dx = _swarm_offsets(vals_plot, max_width=0.34, log_y=True)
        if highlight_new and (~is_new).any():
            ax.scatter(
                pos + dx[~is_new], vals_plot[~is_new], s=18, color=SLATE, alpha=0.55,
                edgecolors="none", zorder=2, label="carried-over" if pos == 1 else None,
            )
        m_hi = is_new if highlight_new else np.ones_like(is_new)
        if m_hi.any():
            ax.scatter(
                pos + dx[m_hi], vals_plot[m_hi], s=24, color=AMBER, alpha=0.92,
                edgecolors="white", linewidths=0.4, zorder=3,
                label="new IC" if pos == 0 else None,
            )
        med = float(np.median(vals_plot))
        ax.plot([pos - 0.25, pos + 0.25], [med, med], color=INK, lw=1.2, alpha=0.6, zorder=4)

    ax.set_yscale("log")
    ax.axhline(min_hits, color=MUTED, ls=":", lw=1.0, zorder=1)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("ICA rank", fontsize=9)
    ax.set_ylabel("significant features (log, 0 -> 0.5)", fontsize=9)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(int(r)) for r in ranks])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if highlight_new:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=8, frameon=False, loc="lower left")


def _plot_cross_split_beeswarm(ax, ranks, per_rank, *, min_r, title):
    positions = np.arange(len(ranks), dtype=np.float64)
    labeled_pass = False
    labeled_fail = False
    for pos, r in zip(positions, ranks, strict=True):
        scr = per_rank[str(int(r))]
        vals = np.asarray(scr["cross_split_mean_r_sym"], dtype=np.float64)
        passed = np.asarray(scr["cross_split_pass"], dtype=bool)
        dx = _swarm_offsets(vals, max_width=0.34, log_y=False)
        if (~passed).any():
            ax.scatter(
                pos + dx[~passed], vals[~passed], s=18, color=SLATE, alpha=0.65,
                edgecolors="none", zorder=2,
                label="below min_r" if not labeled_fail else None,
            )
            labeled_fail = True
        if passed.any():
            ax.scatter(
                pos + dx[passed], vals[passed], s=24, color=GREEN, alpha=0.92,
                edgecolors="white", linewidths=0.4, zorder=3,
                label=f"r_sym >= {min_r:g}" if not labeled_pass else None,
            )
            labeled_pass = True
        med = float(np.median(vals))
        ax.plot([pos - 0.25, pos + 0.25], [med, med], color=INK, lw=1.2, alpha=0.6, zorder=4)

    ax.axhline(min_r, color=MUTED, ls=":", lw=1.0, zorder=1)
    ax.set_ylim(-0.02, 1.04)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("ICA rank", fontsize=9)
    ax.set_ylabel("cross-split |r_sym| (mean across splits)", fontsize=9)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(int(r)) for r in ranks])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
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
        plateau = int(n_pass.max()) if n_pass.size else 0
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
        cs_plateau = float(cs_pass.max()) if cs_pass.size else 0.0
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
        ax1.set_title("1. Passing ICs vs rank (GLM + cross-split)", loc="left", fontsize=10)
        ax1.set_ylabel("# passing ICs", fontsize=9)
    elif has_glm:
        ax1.set_title("1. Passing ICs vs rank (GLM plateau)", loc="left", fontsize=10)
        ax1.set_ylabel(f"# ICs with >= {int(params.get('min_hits', 5))} GLM hits", fontsize=9)
    else:
        ax1.set_title("1. Reproducible ICs vs rank (cross-split)", loc="left", fontsize=10)
        ax1.set_ylabel(f"# ICs with r_sym >= {float(params.get('min_r', 0.30)):g}", fontsize=9)
    ax1.set_xlabel("ICA rank", fontsize=9)
    ax1.set_xticks(ranks)
    ax1.legend(fontsize=8, frameon=False, loc="upper left")
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Panel 2 (and 3 when both)
    if has_glm and has_cs:
        split = params.get("count_split")
        title_glm = "2. Held-out GLM hits per IC" if split is not None else "2. GLM hits per IC"
        _plot_glm_beeswarm(
            axes[1], ranks, per_rank,
            min_hits=float(params.get("min_hits", 5)),
            split=split,
            highlight_new=highlight_new,
            title=title_glm,
        )
        _plot_cross_split_beeswarm(
            axes[2], ranks, per_rank,
            min_r=float(params.get("min_r", 0.30)),
            title="3. Cross-split reproducibility per IC",
        )
    elif has_glm:
        split = params.get("count_split")
        title_glm = "2. Held-out GLM hits per IC" if split is not None else "2. GLM hits per IC"
        _plot_glm_beeswarm(
            axes[1], ranks, per_rank,
            min_hits=float(params.get("min_hits", 5)),
            split=split,
            highlight_new=highlight_new,
            title=title_glm,
        )
    else:
        _plot_cross_split_beeswarm(
            axes[1], ranks, per_rank,
            min_r=float(params.get("min_r", 0.30)),
            title="2. Cross-split reproducibility per IC",
        )

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
