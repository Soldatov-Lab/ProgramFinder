"""Diagnostic figures for ``tl.classify_poles`` (matplotlib): cohort overview & per-IC panels."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .. import _poles
from ..get import pole_table
from .genomic import INK, INK2, MUTED, _plt

__all__ = ["pole_diagnostics", "pole_summary"]

ARCH_ORDER = (
    "two_tail_axis",
    "one_tail_repressed",
    "one_tail",
    "unassessable_sample",
    "unconfirmed",
    "symmetric",
)
ARCH_COLORS = {
    "two_tail_axis": "#2563eb",
    "one_tail_repressed": "#0f766e",
    "one_tail": "#d97706",
    "unassessable_sample": "#dc2626",
    "unconfirmed": "#94a3b8",
    "symmetric": "#64748b",
}
NEG_POLE_COLOR = "#7c3aed"
DONOR_WARN_COLOR = "#dc2626"


def _clean_spines(ax):
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _resolve_label(labels, k: int) -> str:
    if not labels:
        return ""
    return str(labels[k]) if k in labels else str(labels.get(f"c{k}", ""))


def _safe_nanmax(stack: np.ndarray) -> np.ndarray:
    valid = np.any(np.isfinite(stack), axis=0)
    out = np.full(stack.shape[1], np.nan, dtype=np.float64)
    if np.any(valid):
        out[valid] = np.nanmax(stack[:, valid], axis=0)
    return out


def _scatter_by_arch(ax, x, y, arch, *, with_counts: bool = False):
    for cls in ARCH_ORDER:
        m = arch == cls
        if not np.any(m):
            continue
        is_unc = cls == "unconfirmed"
        ax.scatter(
            x[m],
            y[m],
            s=28 if is_unc else 42,
            color=ARCH_COLORS[cls],
            alpha=0.62 if is_unc else 0.88,
            edgecolors="white",
            linewidths=0.5,
            zorder=2 if is_unc else 3,
            label=f"{cls} ({int(m.sum())})" if with_counts else cls,
        )


def _log10_hist(vals: np.ndarray, edges: np.ndarray, total_n: float, ymin_log: float) -> np.ndarray:
    counts, _ = np.histogram(np.clip(vals, edges[0], edges[-1] - 1e-9), bins=edges)
    dens = counts / (total_n * (edges[1] - edges[0]))
    return np.where(dens > 10**ymin_log, np.log10(np.maximum(dens, 1e-12)), ymin_log)


def _extract_primary_opposite_beta(poles_spec: dict, prim_sgn: np.ndarray, modality=None):
    mod_sup = poles_spec.get("modality_support", {})
    if not mod_sup:
        return None, None, ""
    if modality is not None:
        if modality not in mod_sup:
            raise KeyError(
                f"modality {modality!r} not in pole support; available: {sorted(mod_sup)}"
            )
        sup = mod_sup[modality]
        bp = np.asarray(sup["beta_within_pos"], dtype=np.float64)
        bn = np.asarray(sup["beta_within_neg"], dtype=np.float64)
        mod_desc = modality.upper()
    elif len(mod_sup) == 1:
        only_lbl, sup = next(iter(mod_sup.items()))
        bp = np.asarray(sup["beta_within_pos"], dtype=np.float64)
        bn = np.asarray(sup["beta_within_neg"], dtype=np.float64)
        mod_desc = "" if only_lbl == "features" else only_lbl.upper()
    else:
        bp = _safe_nanmax(
            np.vstack([np.asarray(s["beta_within_pos"], float) for s in mod_sup.values()])
        )
        bn = _safe_nanmax(
            np.vstack([np.asarray(s["beta_within_neg"], float) for s in mod_sup.values()])
        )
        mod_desc = "max across modalities"
    flip = prim_sgn < 0.0
    b_prim = np.nan_to_num(np.where(flip, bn, bp), nan=0.0)
    b_opp = np.nan_to_num(np.where(flip, bp, bn), nan=0.0)
    return b_prim, b_opp, mod_desc


def _select_representative_components(ptbl, max_rows: int = 6) -> list[int]:
    arch = np.asarray(ptbl["architecture"], dtype=str)
    tail_hi = np.maximum(
        np.asarray(ptbl["tail_pos"], dtype=np.float64),
        np.asarray(ptbl["tail_neg"], dtype=np.float64),
    )
    tail_sym = np.asarray(ptbl["tail_symmetry"], dtype=np.float64)
    present = [c for c in ARCH_ORDER if np.any(arch == c)]
    per_class: dict[str, list[int]] = {}
    for cls in present:
        idx = np.flatnonzero(arch == cls)
        if cls == "two_tail_axis":
            key_arr = -tail_sym[idx]
        elif cls == "unconfirmed":
            key_arr = tail_hi[idx]
        else:
            key_arr = -tail_hi[idx]
        per_class[cls] = [int(i) for i in idx[np.argsort(key_arr)]]

    picked: list[int] = []
    for depth in range(len(ptbl)):
        added = False
        for cls in present:
            if depth < len(per_class[cls]) and len(picked) < max_rows:
                picked.append(per_class[cls][depth])
                added = True
        if not added or len(picked) >= max_rows:
            break
    return picked


def _annotate_panel2(ax, b_prim, b_opp, arch, lim, y_top, annotate_top, labels):
    n_ann = int(annotate_top)
    if n_ann <= 0:
        return
    order = np.argsort(-(b_prim + b_opp))
    shown: list[int] = []
    for cls_pref in ("two_tail_axis", "one_tail", "one_tail_repressed"):
        if len(shown) >= n_ann:
            break
        for k in order:
            if arch[k] == cls_pref and int(k) not in shown:
                shown.append(int(k))
                break
    for k in order:
        if len(shown) >= n_ann:
            break
        if arch[k] != "unconfirmed" and int(k) not in shown:
            shown.append(int(k))

    min_dy, min_dx = 0.085 * y_top, 0.60 * lim
    placed: list[tuple[float, float]] = []
    for k in sorted(shown, key=lambda idx: -float(b_opp[idx])):
        px, py = float(b_prim[k]), float(b_opp[k])
        ty = py
        for ox, oy in placed:
            if abs(px - ox) < min_dx and abs(ty - oy) < min_dy:
                ty = oy - min_dy
        ty = max(0.03 * y_top, min(0.95 * y_top, ty))
        placed.append((px, ty))
        lbl = _resolve_label(labels, k)
        ha = "right" if px > 0.76 * lim else "left"
        dx = (-0.025 if ha == "right" else 0.025) * lim
        arrow = (
            {"arrowstyle": "-", "color": MUTED, "lw": 0.6}
            if abs(ty - py) > 0.02 * y_top
            else None
        )
        ax.annotate(
            f"c{k} ({lbl})" if lbl else f"c{k}",
            xy=(px, py),
            xytext=(px + dx, ty),
            ha=ha,
            va="center",
            fontsize=7.5,
            color=INK2,
            arrowprops=arrow,
        )


def pole_summary(
    adata,
    *,
    key: str = "pf_gica",
    poles_key: str = "poles",
    modality: str | None = None,
    min_tail_symmetry: float = 0.70,
    min_tail_reach: float | None = None,
    min_beta_within: float = 0.055,
    table=None,
    annotate_top: int = 6,
    labels: dict | None = None,
    figsize=None,
    save=None,
    **pole_kwargs,
):
    """Cohort-wide 2-panel summary of :func:`programfinder.tl.classify_poles`.

    Panel 1 plots primary- vs. opposite-pole MAD-``z`` tail reach (highlighting
    the ``min_tail_symmetry`` cone, plus a ``min_tail_reach`` floor in cell-only
    mode or when explicitly passed); Panel 2 (when GLM is present) mirrors it
    with primary- vs. opposite-pole ``beta_within``.

    Parameters
    ----------
    adata : AnnData
        AnnData processed by :func:`programfinder.tl.classify_poles`.
    key, poles_key, modality : str or None
        Keys locating gICA / pole results and optional modality for Panel 2.
    min_tail_symmetry, min_tail_reach, min_beta_within : float or None
        Plotted decision thresholds forwarded to :func:`programfinder.get.pole_table`.
    table : pandas.DataFrame or None
        Optional precomputed :func:`programfinder.get.pole_table` (note: dashed
        reference lines still reflect the plotted threshold arguments above).
    annotate_top : int, default ``6``
        Maximum number of components annotated on Panel 2.
    labels, figsize, save : optional
        Optional ``{ic: name}`` dict, figure size, and output path.
    **pole_kwargs
        Extra thresholds forwarded to :func:`programfinder.get.pole_table`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt = _plt()
    poles_spec = adata.uns[key][poles_key]
    K = len(poles_spec["tail_pos"])
    ptbl = (
        _poles.align_pole_table(table, K)
        if table is not None
        else pole_table(
            adata,
            key=key,
            poles_key=poles_key,
            min_tail_symmetry=min_tail_symmetry,
            min_tail_reach=min_tail_reach,
            min_beta_within=min_beta_within,
            **pole_kwargs,
        )
    )
    tail_q = float(poles_spec.get("params", {}).get("tail_q", 0.01))
    z_gauss = float(norm.ppf(1.0 - tail_q))
    reach_cut = (
        _poles.default_reach_cut(tail_q) if min_tail_reach is None else float(min_tail_reach)
    )
    tail_pct = f"{100.0 * tail_q:g}% tail"

    arch = np.asarray(ptbl["architecture"], dtype=str)
    tp = np.asarray(ptbl["tail_pos"], dtype=np.float64)
    tn = np.asarray(ptbl["tail_neg"], dtype=np.float64)
    prim_sgn = _poles.primary_sign(ptbl)
    t_prim = np.where(prim_sgn < 0.0, tn, tp)
    t_opp = np.where(prim_sgn < 0.0, tp, tn)
    b_prim, b_opp, mod_desc = _extract_primary_opposite_beta(
        poles_spec, prim_sgn, modality=modality
    )
    has_glm = b_prim is not None

    default_sz = (10.8, 4.3) if has_glm else (5.8, 4.3)
    fig, axes = plt.subplots(1, 2 if has_glm else 1, figsize=figsize or default_sz)
    ax1 = axes[0] if has_glm else axes
    _scatter_by_arch(ax1, t_prim, t_opp, arch, with_counts=True)

    x_hi = max(6.0, float(np.max(t_prim)) * 1.15)
    y_hi = max(3.6, float(np.max(t_opp)) * 1.18)
    y_min = float(np.min(t_opp))
    y_lo = -0.08 if y_min < 0.2 else min(1.4, y_min * 0.85)
    pos_x = t_prim[t_prim > 0.0]
    x_lo = min(2.0, max(0.05, float(np.min(pos_x)) * 0.85)) if pos_x.size else 0.2

    ax1.axvline(z_gauss, color=MUTED, ls=":", lw=0.9, alpha=0.8, zorder=1)
    ax1.axhline(z_gauss, color=MUTED, ls=":", lw=0.9, alpha=0.8, zorder=1)
    sym_cut = max(float(min_tail_symmetry), 1e-6)
    if (not has_glm) or (min_tail_reach is not None):
        xs_cone = np.geomspace(max(reach_cut, x_lo), x_hi, 80)
        ys_lo = np.maximum(reach_cut, sym_cut * xs_cone)
        top_edge = min(reach_cut / sym_cut, y_hi)
        ax1.plot(
            [reach_cut, reach_cut], [reach_cut, top_edge],
            color=MUTED, ls="--", lw=1.0, zorder=1,
        )
    else:
        xs_cone = np.geomspace(x_lo, x_hi, 80)
        ys_lo = sym_cut * xs_cone
    ys_hi = np.minimum(xs_cone / sym_cut, y_hi)
    ax1.plot(xs_cone, ys_lo, color=MUTED, ls="--", lw=1.0, zorder=1)
    if np.any(t_opp > t_prim):
        ax1.plot(xs_cone, xs_cone / sym_cut, color=MUTED, ls="--", lw=1.0, zorder=1)
    ax1.fill_between(
        xs_cone,
        np.minimum(ys_lo, ys_hi),
        ys_hi,
        color=ARCH_COLORS["two_tail_axis"],
        alpha=0.05,
        zorder=0,
    )

    ax1.set_xscale("log")
    ax1.set_xlim(x_lo, x_hi)
    ax1.set_ylim(y_lo, y_hi)
    xticks = [t for t in (0.1, 0.5, 1, 2, 3, 5, 10, 20, 40) if x_lo <= t <= x_hi]
    if xticks:
        ax1.set_xticks(xticks)
        ax1.set_xticklabels([f"{t:g}" for t in xticks])
    ax1.set_xlabel(
        f"Primary tail reach ({tail_pct}, MAD z; Gaussian = {z_gauss:.2f})", fontsize=8.8
    )
    ax1.set_ylabel(f"Opposite tail reach ({tail_pct}, MAD z)", fontsize=8.8)
    ax1.set_title("1. Cell-space tail reach", loc="left", fontsize=10, fontweight="bold")
    _clean_spines(ax1)
    ax1.legend(fontsize=8, frameon=False, loc="upper right")

    if has_glm:
        ax2 = axes[1]
        _scatter_by_arch(ax2, b_prim, b_opp, arch)
        ax2.axvline(float(min_beta_within), color=MUTED, ls="--", lw=1.0, zorder=1)
        ax2.axhline(float(min_beta_within), color=MUTED, ls="--", lw=1.0, zorder=1)
        lim = max(0.15, float(max(np.max(b_prim), np.max(b_opp))) * 1.12)
        y_top = max(0.12, float(np.max(b_opp)) * 1.18)
        x_lo2 = min(-0.015, float(np.min(b_prim)) * 1.12)
        y_lo2 = min(-0.015, float(np.min(b_opp)) * 1.12)
        ax2.plot([0.0, lim], [0.0, lim], color=MUTED, ls=":", lw=0.8, alpha=0.7, zorder=1)
        ax2.set_xlim(x_lo2, lim)
        ax2.set_ylim(y_lo2, y_top)
        sfx = f" ({mod_desc})" if mod_desc else ""
        ax2.set_xlabel(f"Primary pole β_within{sfx}", fontsize=8.8)
        ax2.set_ylabel(f"Opposite pole β_within{sfx}", fontsize=8.8)
        ax2.set_title(
            "2. Within-sample feature support", loc="left", fontsize=10, fontweight="bold"
        )
        _clean_spines(ax2)
        _annotate_panel2(ax2, b_prim, b_opp, arch, lim, y_top, annotate_top, labels)

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def pole_diagnostics(
    adata,
    components=None,
    *,
    key: str = "pf_gica",
    poles_key: str = "poles",
    modality: str | None = None,
    result_key: str | None = None,
    labels: dict | None = None,
    n_top_features: int = 60,
    n_bg_features: int = 25,
    min_beta_within: float = 0.055,
    sample_level_share: float = 0.80,
    table=None,
    max_rows: int = 6,
    figsize=None,
    save=None,
    **pole_kwargs,
):
    """Per-component 2-panel diagnostic figure for :func:`programfinder.tl.classify_poles`.

    Left panel shows log10 cell density of MAD-``z`` vs. :math:`\\mathcal{N}(0, 1)`
    (with top-1 sample shaded when ``sample_key`` is present); right panel (when
    GLM is present) plots ``Loading SD`` vs. within-sample ``beta_within``.

    Parameters
    ----------
    adata : AnnData
        AnnData processed by :func:`programfinder.tl.classify_poles`.
    components : sequence of int or str, or None
        Components to plot (auto-selects up to ``max_rows`` representative ICs if ``None``).
    key, poles_key, modality, result_key : str or None
        Keys locating gICA / pole results and optional GLM modality/subkey.
    labels : dict or None
        Optional ``{ic: name}`` titles.
    n_top_features, n_bg_features : int
        Top ``+`` / ``-`` loaded features and background features per component.
    min_beta_within, sample_level_share : float
        Thresholds highlighted on the plot and forwarded to :func:`programfinder.get.pole_table`.
    table : pandas.DataFrame or None
        Optional precomputed :func:`programfinder.get.pole_table` (note: dashed
        reference lines still reflect the plotted threshold arguments above).
    max_rows, figsize, save : optional
        Row cap for auto-selection, figure size, and output path.
    **pole_kwargs
        Extra thresholds forwarded to :func:`programfinder.get.pole_table`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt = _plt()
    poles_spec = adata.uns[key][poles_key]
    params = poles_spec.get("params", {})
    tail_q = float(params.get("tail_q", 0.01))
    z_thresh = float(params.get("z_thresh", 3.0))
    A = np.asarray(adata.obsm[f"X_{key}"], dtype=np.float64)
    K = A.shape[1]
    ptbl = (
        _poles.align_pole_table(table, K)
        if table is not None
        else pole_table(
            adata,
            key=key,
            poles_key=poles_key,
            min_beta_within=min_beta_within,
            sample_level_share=sample_level_share,
            **pole_kwargs,
        )
    )
    _, _, _, Z_mad = _poles.mad_tail_reach(A, tail_q=tail_q)
    prim_sgn = _poles.primary_sign(ptbl)

    comp_indices = (
        _select_representative_components(ptbl, max_rows=int(max_rows))
        if components is None
        else [_poles.parse_component_index(c, K) for c in components]
    )
    if not comp_indices:
        raise ValueError("components must contain at least one component")

    glm_res, mod_label, subkey = _poles.resolve_glm_for_poles(
        adata, key, poles_spec, modality=modality, result_key=result_key, allow_first=True
    )
    has_glm = glm_res is not None
    sample_key = params.get("sample_key")
    s_arr = None
    if sample_key is not None and sample_key in adata.obs:
        cand_s = adata.obs[sample_key].astype(str).to_numpy()
        if np.unique(cand_s).size >= 2:
            s_arr = cand_s

    if has_glm:
        L_mod, var_names_mod = _poles.loadings_for_glm(adata, key, glm_res)
        L_fit = _poles.aligned_feature_loadings(L_mod, glm_res, var_names=var_names_mod)
        scale_w = _poles.within_sample_scale(glm_res, K)
        alpha = float(params.get("alpha", 0.05))
        gkeys = poles_spec.get("glm_keys", {})
        mod_sup = (
            poles_spec.get("modality_support", {}).get(mod_label)
            if gkeys.get(mod_label) == subkey
            else None
        )
        if mod_sup is None:
            mod_sup = _poles.pole_feature_support(
                L_mod,
                glm_res,
                m_top=int(params.get("m_top", 50)),
                alpha=alpha,
                var_names=var_names_mod,
            )

    n_rows = len(comp_indices)
    default_sz = (11.0, 2.35 * n_rows) if has_glm else (5.8, 2.35 * n_rows)
    fig, axes = plt.subplots(
        n_rows, 2 if has_glm else 1, figsize=figsize or default_sz, squeeze=False
    )
    ymin_log = -4.0

    for row_i, k in enumerate(comp_indices):
        arch = str(ptbl["architecture"].iloc[k])
        col = ARCH_COLORS.get(arch, INK)
        tp = float(ptbl["tail_pos"].iloc[k])
        tn = float(ptbl["tail_neg"].iloc[k])
        tsym = float(ptbl["tail_symmetry"].iloc[k])
        prim = str(ptbl["primary_pole"].iloc[k])
        orient = int(ptbl["orientation"].iloc[k])
        lbl = _resolve_label(labels, k)

        ax_c = axes[row_i, 0]
        zk = Z_mad[:, k]
        x_lo = max(-16.0, min(-4.0, float(np.percentile(zk, 0.1))))
        x_hi = min(16.0, max(4.0, float(np.percentile(zk, 99.9))))
        edges = np.linspace(x_lo, x_hi, 49)
        centers, N = 0.5 * (edges[:-1] + edges[1:]), float(len(zk))
        y_all = _log10_hist(zk, edges, N, ymin_log)

        gx = np.linspace(x_lo, x_hi, 120)
        gd = np.exp(-0.5 * gx * gx) / np.sqrt(2.0 * np.pi)
        g_ok = gd >= 10**ymin_log
        ax_c.plot(
            gx[g_ok],
            np.log10(gd[g_ok]),
            color=MUTED,
            ls="--",
            lw=1.1,
            alpha=0.85,
            label="N(0,1)" if row_i == 0 else None,
            zorder=2,
        )
        ax_c.fill_between(centers[1:-1], ymin_log, y_all[1:-1], color=col, alpha=0.14, zorder=1)
        ax_c.plot(
            centers[1:-1],
            y_all[1:-1],
            color=INK,
            lw=1.5,
            label="All cells" if row_i == 0 else None,
            zorder=4,
        )

        sample_note = ""
        if s_arr is not None:
            bsh = float(ptbl["between_sample_share"].iloc[k])
            top_name = str(ptbl["top_sample"].iloc[k])
            top_sh = float(ptbl["top_sample_tail_share"].iloc[k])
            if top_name:
                y_top = _log10_hist(zk[s_arr == top_name], edges, N, ymin_log)
                is_donor = np.isfinite(bsh) and bsh >= sample_level_share
                d_col = DONOR_WARN_COLOR if is_donor else col
                ax_c.fill_between(
                    centers[1:-1], ymin_log, y_top[1:-1], color=d_col, alpha=0.32, zorder=2
                )
                ax_c.plot(
                    centers[1:-1],
                    y_top[1:-1],
                    color=d_col,
                    lw=1.15,
                    alpha=0.9,
                    label="Top 1 sample" if row_i == 0 else None,
                    zorder=3,
                )
                if np.isfinite(top_sh):
                    if orient == 0:
                        cond = f"|z|>{z_thresh:g}"
                    elif orient < 0:
                        cond = f"z<-{z_thresh:g}"
                    else:
                        cond = f"z>{z_thresh:g}"
                    sample_note = f" | top {top_name}: {100.0 * top_sh:.0f}% ({cond})"
            if np.isfinite(bsh):
                sample_note = f" · bshare {bsh:.2f}{sample_note}"

        ax_c.axvline(0.0, color=MUTED, ls=":", lw=0.8, zorder=1)
        ax_c.set_xlim(x_lo, x_hi)
        ax_c.set_ylim(ymin_log, -0.15)
        ax_c.set_yticks([-4, -2, -1])
        ax_c.set_yticklabels(["$10^{-4}$", "$10^{-2}$", "$10^{-1}$"], fontsize=8)
        ax_c.tick_params(axis="x", labelsize=8)
        if row_i == n_rows - 1:
            ax_c.set_xlabel("Cell activity (MAD-standardized z)", fontsize=8.8)
        ax_c.set_ylabel("log10 density", fontsize=8.3)
        name_part = f"c{k} ({lbl})" if lbl else f"c{k}"
        title_txt = f"{name_part} [{arch}, pole {prim}]" if prim != "+" else f"{name_part} [{arch}]"
        ax_c.set_title(title_txt, loc="left", fontsize=9.5, fontweight="bold", color=col)
        ax_c.text(
            0.99,
            0.96,
            f"reach +{tp:.2f} / −{tn:.2f} · sym {tsym:.2f}{sample_note}",
            transform=ax_c.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            color=INK2,
        )
        if row_i == 0:
            ax_c.legend(fontsize=7.3, frameon=False, loc="upper left")
        _clean_spines(ax_c)

        if not has_glm:
            continue
        ax_f = axes[row_i, 1]
        lk_sd = _poles.loading_sd(L_mod, L_fit, k)
        raw_c = np.asarray(glm_res["coef"][:, k], dtype=np.float64)
        cw = raw_c * scale_w[k]
        qv = np.asarray(glm_res["qvalue"][:, k], dtype=np.float64)

        ok_idx = np.flatnonzero(np.isfinite(cw) & np.isfinite(qv))
        n_top = int(n_top_features)
        pos_pool = ok_idx[lk_sd[ok_idx] > 0.0]
        neg_pool = ok_idx[lk_sd[ok_idx] < 0.0]
        ord_pos = pos_pool[np.argsort(-lk_sd[pos_pool])[:n_top]]
        ord_neg = neg_pool[np.argsort(lk_sd[neg_pool])[:n_top]]
        mid_pool = ok_idx[np.abs(lk_sd[ok_idx]) < 1.5]
        rand_mid = (
            np.random.default_rng(k).choice(
                mid_pool, size=min(int(n_bg_features), mid_pool.size), replace=False
            )
            if mid_pool.size
            else np.zeros(0, dtype=np.int64)
        )

        sel_all = np.concatenate([ord_pos, ord_neg])
        xlim = (
            min(14.0, max(5.0, float(np.percentile(np.abs(lk_sd[sel_all]), 98)) * 1.12))
            if sel_all.size
            else 8.0
        )
        ylim = (
            min(1.25, max(0.22, float(np.percentile(np.abs(cw[sel_all]), 98)) * 1.25))
            if sel_all.size
            else 0.35
        )

        ax_f.axvspan(0.0, xlim, ymin=0.5, ymax=1.0, color=col, alpha=0.05, zorder=0)
        ax_f.axvspan(-xlim, 0.0, ymin=0.0, ymax=0.5, color=NEG_POLE_COLOR, alpha=0.05, zorder=0)
        ax_f.axhline(0.0, color=MUTED, lw=0.9, zorder=1)
        ax_f.axvline(0.0, color=MUTED, lw=0.9, zorder=1)
        ax_f.axhline(float(min_beta_within), color=MUTED, ls=":", lw=0.75, alpha=0.75, zorder=1)
        ax_f.axhline(-float(min_beta_within), color=MUTED, ls=":", lw=0.75, alpha=0.75, zorder=1)
        if rand_mid.size:
            ax_f.scatter(
                np.clip(lk_sd[rand_mid], -xlim, xlim),
                np.clip(cw[rand_mid], -ylim, ylim),
                s=10,
                color=MUTED,
                alpha=0.35,
                edgecolors="none",
                zorder=2,
            )

        for idx_arr, sign_val, pcol in ((ord_pos, 1.0, col), (ord_neg, -1.0, NEG_POLE_COLOR)):
            if not idx_arr.size:
                continue
            xs = np.clip(lk_sd[idx_arr], -xlim, xlim)
            ys = np.clip(cw[idx_arr], -ylim, ylim)
            sig = (qv[idx_arr] < alpha) & ((sign_val * raw_c[idx_arr]) > 0.0)
            if np.any(~sig):
                ax_f.scatter(
                    xs[~sig],
                    ys[~sig],
                    s=18,
                    facecolors="none",
                    edgecolors=MUTED,
                    linewidths=0.7,
                    alpha=0.65,
                    zorder=3,
                )
            if np.any(sig):
                ax_f.scatter(
                    xs[sig],
                    ys[sig],
                    s=22,
                    color=pcol,
                    alpha=0.85,
                    edgecolors="white",
                    linewidths=0.3,
                    zorder=4,
                )

        ax_f.set_xlim(-xlim, xlim)
        ax_f.set_ylim(-ylim, ylim)
        ax_f.tick_params(labelsize=8)
        if row_i == n_rows - 1:
            ax_f.set_xlabel("Raw feature loading (SD)", fontsize=8.8)
        ax_f.set_ylabel("Within-sample β", fontsize=8.3)

        bw_p = float(mod_sup["beta_within_pos"][k])
        bw_n = float(mod_sup["beta_within_neg"][k])
        ns_p, ns_n = int(mod_sup["n_sig_pos"][k]), int(mod_sup["n_sig_neg"][k])
        bw_n_str = f"{bw_n:.3f}" if np.isfinite(bw_n) else "n/a"
        bw_p_str = f"{bw_p:.3f}" if np.isfinite(bw_p) else "n/a"
        ax_f.text(
            0.02,
            0.94,
            f"− pole β_w = {bw_n_str} ({ns_n} sig)",
            transform=ax_f.transAxes,
            ha="left",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color=NEG_POLE_COLOR,
        )
        ax_f.text(
            0.98,
            0.06,
            f"+ pole β_w = {bw_p_str} ({ns_p} sig)",
            transform=ax_f.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=col,
        )

        mod_hdr = "" if mod_label == "features" else f" ({mod_label.upper()})"
        orient_note = " · flipped (− primary)" if prim_sgn[k] < 0.0 else ""
        if row_i == 0:
            hdr = (
                f"Feature space{mod_hdr}: loading vs β_within "
                f"(filled = q < {alpha:g}){orient_note}"
            )
            ax_f.set_title(hdr, loc="left", fontsize=9.0, color=INK2)
        elif orient_note:
            ax_f.set_title(orient_note.removeprefix(" · "), loc="left", fontsize=8.5, color=INK2)
        _clean_spines(ax_f)

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
