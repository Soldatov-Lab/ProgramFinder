"""Diagnostic figures for ``tl.classify_poles`` (matplotlib): cohort overview & per-IC panels."""

from __future__ import annotations

from itertools import zip_longest

import numpy as np
from scipy.stats import norm

from .. import _poles
from ..get import pole_table
from .genomic import INK, INK2, MUTED, _plt

__all__ = ["pole_diagnostics", "pole_summary"]

ARCH_COLORS = {
    "two_tail_axis": "#2563eb",
    "one_tail_repressed": "#0f766e",
    "one_tail": "#d97706",
    "unassessable_sample": "#dc2626",
    "unconfirmed": "#94a3b8",
    "no_glm_support": "#cbd5e1",
    "symmetric": "#64748b",
}
_MUTED_ARCHS = ("unconfirmed", "no_glm_support")
NEG_POLE_COLOR = "#7c3aed"


def _clean_spines(ax):
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _resolve_label(labels, k: int) -> str:
    return "" if not labels else str(labels[k] if k in labels else labels.get(f"c{k}", ""))


def _scatter_by_arch(ax, x, y, arch, *, with_counts: bool = False):
    for cls, color in ARCH_COLORS.items():
        m = arch == cls
        if not np.any(m):
            continue
        is_unc = cls in _MUTED_ARCHS
        ax.scatter(
            x[m], y[m], s=28 if is_unc else 42, color=color, alpha=0.62 if is_unc else 0.88,
            edgecolors="white", linewidths=0.5, zorder=2 if is_unc else 3,
            label=f"{cls} ({int(m.sum())})" if with_counts else cls,
        )


def _extract_primary_opposite_beta(poles_spec: dict, prim_sgn: np.ndarray, modality=None):
    mod_sup = poles_spec.get("modality_support", {})
    if not mod_sup:
        return None, None, ""
    if modality is not None:
        if modality not in mod_sup:
            raise KeyError(
                f"modality {modality!r} not in pole support; available: {sorted(mod_sup)}"
            )
        sups, mod_desc = [mod_sup[modality]], modality.upper()
    elif len(mod_sup) == 1:
        lbl, sup = next(iter(mod_sup.items()))
        sups, mod_desc = [sup], ("" if lbl == "features" else lbl.upper())
    else:
        sups, mod_desc = list(mod_sup.values()), "max across modalities"

    bp = np.fmax.reduce([np.asarray(s["beta_within_pos"], dtype=np.float64) for s in sups])
    bn = np.fmax.reduce([np.asarray(s["beta_within_neg"], dtype=np.float64) for s in sups])
    flip = prim_sgn < 0.0
    return np.where(flip, bn, bp), np.where(flip, bp, bn), mod_desc


def _select_representative_components(ptbl, max_rows: int = 6) -> list[int]:
    arch = np.asarray(ptbl["architecture"], dtype=str)
    tail_hi = np.maximum(np.asarray(ptbl["tail_pos"], float), np.asarray(ptbl["tail_neg"], float))
    tail_sym = np.asarray(ptbl["tail_symmetry"], float)
    lists = []
    for cls in ARCH_COLORS:
        idx = np.flatnonzero(arch == cls)
        if not idx.size:
            continue
        key = -tail_sym[idx] if cls == "two_tail_axis" else (
            tail_hi[idx] if cls in _MUTED_ARCHS else -tail_hi[idx]
        )
        lists.append([int(i) for i in idx[np.argsort(key)]])
    return [i for row in zip_longest(*lists) for i in row if i is not None][:max_rows]


def _annotate_panel2(ax, b_prim, b_opp, arch, annotate_top, labels):
    n_ann = int(annotate_top)
    valid = np.isfinite(b_prim) & np.isfinite(b_opp)
    if n_ann <= 0 or not np.any(valid):
        return
    score = np.where(valid, b_prim + b_opp, -np.inf)
    order = [int(k) for k in np.argsort(-score) if valid[k]]
    shown: list[int] = []
    for cls_pref in ("two_tail_axis", "one_tail", "one_tail_repressed"):
        if len(shown) >= n_ann:
            break
        pick = next((k for k in order if arch[k] == cls_pref and k not in shown), None)
        if pick is not None:
            shown.append(pick)
    shown.extend(k for k in order if arch[k] not in _MUTED_ARCHS and k not in shown)
    x_hi = ax.get_xlim()[1]
    for k in shown[:n_ann]:
        px, py = float(b_prim[k]), float(b_opp[k])
        lbl = _resolve_label(labels, k)
        right = px > 0.76 * x_hi
        ax.annotate(
            f"c{k} ({lbl})" if lbl else f"c{k}", xy=(px, py),
            xytext=(-5 if right else 5, 3), textcoords="offset points",
            ha="right" if right else "left", va="bottom", fontsize=7.5, color=INK2,
        )


def _plot_log10_density(ax, vals, edges, total_n, ymin_log, *, color, fill_alpha, lw, label, z):
    counts, _ = np.histogram(vals, bins=edges)
    dens = counts / (total_n * (edges[1] - edges[0]))
    y = np.where(dens > 10**ymin_log, np.log10(np.maximum(dens, 1e-12)), ymin_log)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.fill_between(centers, ymin_log, y, color=color, alpha=fill_alpha, zorder=z)
    ax.plot(centers, y, color=INK if lw > 1.3 else color, lw=lw, label=label, zorder=z + 2)


def pole_summary(
    adata,
    *,
    key: str = "pf_gica",
    poles_key: str = "poles",
    modality: str | None = None,
    annotate_top: int = 6,
    labels: dict | None = None,
    figsize=None,
    save=None,
    **pole_kwargs,
):
    """Cohort-wide 2-panel summary of :func:`programfinder.tl.classify_poles`.

    Panel 1 plots primary- vs. opposite-pole MAD-``z`` tail reach; Panel 2 (when
    GLM is present) mirrors it with primary- vs. opposite-pole ``beta_within``.
    Extra ``**pole_kwargs`` are forwarded to :func:`programfinder.get.pole_table`.
    """
    plt = _plt()
    ptbl = pole_table(adata, key=key, poles_key=poles_key, **pole_kwargs)
    poles_spec = adata.uns[key][poles_key]
    tail_q = float(poles_spec.get("params", {}).get("tail_q", 0.01))
    min_sym = float(pole_kwargs.get("min_tail_symmetry", _poles.DEFAULTS["min_tail_symmetry"]))
    min_reach = pole_kwargs.get("min_tail_reach", _poles.DEFAULTS["min_tail_reach"])
    min_beta = float(pole_kwargs.get("min_beta_within", _poles.DEFAULTS["min_beta_within"]))
    z_gauss = float(norm.ppf(1.0 - tail_q))
    reach_cut = _poles.default_reach_cut(tail_q) if min_reach is None else float(min_reach)

    arch = np.asarray(ptbl["architecture"], dtype=str)
    tp, tn = np.asarray(ptbl["tail_pos"], float), np.asarray(ptbl["tail_neg"], float)
    prim_sgn = _poles.primary_sign(ptbl)
    t_prim = np.where(prim_sgn < 0.0, tn, tp)
    t_opp = np.where(prim_sgn < 0.0, tp, tn)
    b_prim, b_opp, mod_desc = _extract_primary_opposite_beta(poles_spec, prim_sgn, modality)
    has_glm = b_prim is not None

    fig, axes = plt.subplots(
        1, 2 if has_glm else 1, figsize=figsize or ((10.8, 4.3) if has_glm else (5.8, 4.3))
    )
    ax1 = axes[0] if has_glm else axes
    _scatter_by_arch(ax1, t_prim, t_opp, arch, with_counts=True)

    use_log_x = bool(np.all(t_prim >= 0.2))
    x_hi = max(6.0, float(np.max(t_prim)) * 1.15)
    y_hi = max(3.6, float(np.max(t_opp)) * 1.18)
    use_floor = (not has_glm) or (min_reach is not None)
    if min_reach is not None:
        x_hi = max(x_hi, reach_cut * 1.15)
        y_hi = max(y_hi, reach_cut * 1.15)
    x_lo = max(0.2, min(2.0, float(np.min(t_prim)) * 0.85)) if use_log_x else -0.15
    y_min = float(np.min(t_opp))
    y_lo = -0.08 if y_min < 0.2 else min(1.4, y_min * 0.85)

    ax1.axvline(z_gauss, color=MUTED, ls=":", lw=0.9, alpha=0.8, zorder=1)
    ax1.axhline(z_gauss, color=MUTED, ls=":", lw=0.9, alpha=0.8, zorder=1)
    sym_cut = max(min_sym, 1e-6)
    xs_start = max(reach_cut, 1e-3) if use_floor else max(x_lo, 1e-3)
    if xs_start < x_hi:
        xs_cone = (np.geomspace if use_log_x else np.linspace)(xs_start, x_hi, 80)
        ys_lo = np.maximum(reach_cut, sym_cut * xs_cone) if use_floor else sym_cut * xs_cone
        ys_hi = np.minimum(xs_cone / sym_cut, y_hi)
        if use_floor and reach_cut > 0.0 and reach_cut < y_hi:
            ax1.plot(
                [reach_cut, reach_cut], [reach_cut, min(reach_cut / sym_cut, y_hi)],
                color=MUTED, ls="--", lw=1.0, zorder=1,
            )
        ax1.plot(xs_cone, ys_lo, color=MUTED, ls="--", lw=1.0, zorder=1)
        if np.any(t_opp > t_prim):
            ax1.plot(xs_cone, xs_cone / sym_cut, color=MUTED, ls="--", lw=1.0, zorder=1)
        ax1.fill_between(
            xs_cone, np.minimum(ys_lo, ys_hi), ys_hi,
            color=ARCH_COLORS["two_tail_axis"], alpha=0.05, zorder=0,
        )

    if use_log_x:
        ax1.set_xscale("log")
        xticks = [t for t in (0.5, 1, 2, 3, 5, 10, 20, 40) if x_lo <= t <= x_hi]
        if xticks:
            ax1.set_xticks(xticks)
            ax1.set_xticklabels([f"{t:g}" for t in xticks])
    ax1.set_xlim(x_lo, x_hi)
    ax1.set_ylim(y_lo, y_hi)
    tail_pct = f"{100.0 * tail_q:g}% tail"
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
        ax2.axvline(min_beta, color=MUTED, ls="--", lw=1.0, zorder=1)
        ax2.axhline(min_beta, color=MUTED, ls="--", lw=1.0, zorder=1)
        fin_p, fin_o = b_prim[np.isfinite(b_prim)], b_opp[np.isfinite(b_opp)]
        hi_p = float(np.max(fin_p)) if fin_p.size else 0.0
        hi_o = float(np.max(fin_o)) if fin_o.size else 0.0
        lo_p = float(np.min(fin_p)) if fin_p.size else 0.0
        lo_o = float(np.min(fin_o)) if fin_o.size else 0.0
        lim = max(0.15, min_beta * 1.25, max(hi_p, hi_o) * 1.12)
        y_top = max(0.12, min_beta * 1.25, hi_o * 1.18)
        ax2.plot([0.0, lim], [0.0, lim], color=MUTED, ls=":", lw=0.8, alpha=0.7, zorder=1)
        ax2.set_xlim(min(-0.015, lo_p * 1.12), lim)
        ax2.set_ylim(min(-0.015, lo_o * 1.12), y_top)
        sfx = f" ({mod_desc})" if mod_desc else ""
        ax2.set_xlabel(f"Primary pole β_within{sfx}", fontsize=8.8)
        ax2.set_ylabel(f"Opposite pole β_within{sfx}", fontsize=8.8)
        ax2.set_title(
            "2. Within-sample feature support", loc="left", fontsize=10, fontweight="bold"
        )
        _clean_spines(ax2)
        _annotate_panel2(ax2, b_prim, b_opp, arch, annotate_top, labels)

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
    labels: dict | None = None,
    n_top_features: int = 60,
    figsize=None,
    save=None,
    **pole_kwargs,
):
    """Per-component 2-panel diagnostic figure for :func:`programfinder.tl.classify_poles`.

    Left panel shows log10 cell density of MAD-``z`` vs. :math:`\\mathcal{N}(0, 1)`
    (shading top-1 sample when ``sample_key`` is present); right panel (when GLM is
    present) plots ``Loading SD`` vs. within-sample ``beta_within``. Extra
    ``**pole_kwargs`` are forwarded to :func:`programfinder.get.pole_table`.
    """
    plt = _plt()
    ptbl = pole_table(adata, key=key, poles_key=poles_key, **pole_kwargs)
    poles_spec = adata.uns[key][poles_key]
    params = poles_spec.get("params", {})
    tail_q, z_thresh = float(params.get("tail_q", 0.01)), float(params.get("z_thresh", 3.0))
    min_beta = float(pole_kwargs.get("min_beta_within", _poles.DEFAULTS["min_beta_within"]))
    sample_cut = float(
        pole_kwargs.get("sample_level_share", _poles.DEFAULTS["sample_level_share"])
    )

    A = np.asarray(adata.obsm[f"X_{key}"], dtype=np.float64)
    K = A.shape[1]
    comp_indices = (
        _select_representative_components(ptbl)
        if components is None
        else [_poles.parse_component_index(c, K) for c in components]
    )
    if not comp_indices:
        raise ValueError("components must contain at least one component")
    if int(n_top_features) < 1:
        raise ValueError(f"n_top_features must be >= 1, got {n_top_features!r}")

    _, _, _, Z_sub = _poles.mad_tail_reach(A[:, comp_indices], tail_q=tail_q)
    prim_sgn = _poles.primary_sign(ptbl)
    subkey, mod_label = _poles.resolve_glm_subkey(
        adata.uns[key], poles_spec, modality=modality, allow_first=True
    )
    has_glm = subkey is not None
    if has_glm:
        if subkey not in adata.uns[key]:
            raise KeyError(f"no {subkey!r} under adata.uns[{key!r}]")
        mod_sup_map = poles_spec.get("modality_support", {})
        if mod_label not in mod_sup_map:
            raise KeyError(
                f"modality {mod_label!r} not in pole support; available: {sorted(mod_sup_map)}"
            )
        glm_res = adata.uns[key][subkey]
        _, L_sd_all = _poles.glm_fitted_loadings(adata, key, glm_res)
        scale_w = _poles.within_sample_scale(glm_res, K)
        alpha = float(params.get("alpha", 0.05))
        mod_sup = mod_sup_map[mod_label]

    sample_key = params.get("sample_key")
    s_arr = (
        adata.obs[sample_key].to_numpy(dtype=str)
        if sample_key is not None and sample_key in adata.obs
        else None
    )

    n_rows, ymin_log = len(comp_indices), -4.0
    fig, axes = plt.subplots(
        n_rows, 2 if has_glm else 1,
        figsize=figsize or ((11.0, 2.35 * n_rows) if has_glm else (5.8, 2.35 * n_rows)),
        squeeze=False,
    )

    for row_i, k in enumerate(comp_indices):
        row = ptbl.iloc[k]
        arch, prim = str(row["architecture"]), str(row["primary_pole"])
        orient = int(row["orientation"])
        col, lbl = ARCH_COLORS.get(arch, INK), _resolve_label(labels, k)

        ax_c = axes[row_i, 0]
        zk = Z_sub[:, row_i]
        x_lo = max(-16.0, min(-4.0, float(np.percentile(zk, 0.1))))
        x_hi = min(16.0, max(4.0, float(np.percentile(zk, 99.9))))
        edges, N = np.linspace(x_lo, x_hi, 49), float(len(zk))

        gx = np.linspace(x_lo, x_hi, 120)
        gd = np.exp(-0.5 * gx * gx) / np.sqrt(2.0 * np.pi)
        g_ok = gd >= 10**ymin_log
        ax_c.plot(
            gx[g_ok], np.log10(gd[g_ok]), color=MUTED, ls="--", lw=1.1, alpha=0.85,
            label="N(0,1)" if row_i == 0 else None, zorder=2,
        )
        _plot_log10_density(
            ax_c, zk, edges, N, ymin_log, color=col, fill_alpha=0.14, lw=1.5,
            label="All cells" if row_i == 0 else None, z=1,
        )

        sample_note = ""
        if "between_sample_share" in ptbl.columns:
            bsh = float(row["between_sample_share"])
            if s_arr is not None and "top_sample" in ptbl.columns and str(row["top_sample"]):
                top_name, top_sh = str(row["top_sample"]), float(row["top_sample_tail_share"])
                d_col = (
                    ARCH_COLORS["unassessable_sample"]
                    if (np.isfinite(bsh) and bsh >= sample_cut)
                    else col
                )
                _plot_log10_density(
                    ax_c, zk[s_arr == top_name], edges, N, ymin_log, color=d_col, fill_alpha=0.32,
                    lw=1.15, label="Top 1 sample" if row_i == 0 else None, z=2,
                )
                if np.isfinite(top_sh):
                    cond_map = {
                        0: f"|z|>{z_thresh:g}",
                        -1: f"z<-{z_thresh:g}",
                        1: f"z>{z_thresh:g}",
                    }
                    sample_note = f" | top {top_name}: {100.0 * top_sh:.0f}% ({cond_map[orient]})"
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
        title = f"{name_part} [{arch}, pole {prim}]" if prim != "+" else f"{name_part} [{arch}]"
        ax_c.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color=col)
        tp, tn, tsym = float(row["tail_pos"]), float(row["tail_neg"]), float(row["tail_symmetry"])
        ax_c.text(
            0.99, 0.96, f"reach +{tp:.2f} / −{tn:.2f} · sym {tsym:.2f}{sample_note}",
            transform=ax_c.transAxes, ha="right", va="top", fontsize=7.6, color=INK2,
        )
        if row_i == 0:
            ax_c.legend(fontsize=7.3, frameon=False, loc="upper left")
        _clean_spines(ax_c)

        if not has_glm:
            continue
        ax_f = axes[row_i, 1]
        lk_sd = L_sd_all[:, k]
        raw_c = np.asarray(glm_res["coef"][:, k], dtype=np.float64)
        cw, qv = raw_c * scale_w[k], np.asarray(glm_res["qvalue"][:, k], dtype=np.float64)
        ok_idx = np.flatnonzero(np.isfinite(cw) & np.isfinite(qv))
        n_top = int(n_top_features)
        pos_p, neg_p = ok_idx[lk_sd[ok_idx] > 0.0], ok_idx[lk_sd[ok_idx] < 0.0]
        ord_pos = pos_p[np.argsort(-lk_sd[pos_p])[:n_top]]
        ord_neg = neg_p[np.argsort(lk_sd[neg_p])[:n_top]]

        sel = np.concatenate([ord_pos, ord_neg])
        xlim = max(5.0, float(np.max(np.abs(lk_sd[sel]))) * 1.08) if sel.size else 8.0
        ylim = (
            max(0.22, min_beta * 1.5, float(np.max(np.abs(cw[sel]))) * 1.15) if sel.size else 0.35
        )

        ax_f.axvspan(0.0, xlim, ymin=0.5, ymax=1.0, color=col, alpha=0.05, zorder=0)
        ax_f.axvspan(-xlim, 0.0, ymin=0.0, ymax=0.5, color=NEG_POLE_COLOR, alpha=0.05, zorder=0)
        ax_f.axhline(0.0, color=MUTED, lw=0.9, zorder=1)
        ax_f.axvline(0.0, color=MUTED, lw=0.9, zorder=1)
        ax_f.axhline(min_beta, color=MUTED, ls=":", lw=0.75, alpha=0.75, zorder=1)
        ax_f.axhline(-min_beta, color=MUTED, ls=":", lw=0.75, alpha=0.75, zorder=1)

        for idx_arr, sgn_val, pcol in ((ord_pos, 1.0, col), (ord_neg, -1.0, NEG_POLE_COLOR)):
            if not idx_arr.size:
                continue
            sig = (qv[idx_arr] < alpha) & ((sgn_val * raw_c[idx_arr]) > 0.0)
            for mask, fc, ec, s_sz, lw_m, z_ord in (
                (~sig, "none", MUTED, 18, 0.7, 3),
                (sig, pcol, "white", 22, 0.3, 4),
            ):
                if np.any(mask):
                    ax_f.scatter(
                        lk_sd[idx_arr[mask]], cw[idx_arr[mask]], s=s_sz, facecolors=fc,
                        edgecolors=ec, linewidths=lw_m,
                        alpha=0.85 if z_ord == 4 else 0.65, zorder=z_ord,
                    )

        ax_f.set_xlim(-xlim, xlim)
        ax_f.set_ylim(-ylim, ylim)
        ax_f.tick_params(labelsize=8)
        if row_i == n_rows - 1:
            ax_f.set_xlabel("Raw feature loading (SD)", fontsize=8.8)
        ax_f.set_ylabel("Within-sample β", fontsize=8.3)

        for pfx, sym, x_t, y_t, ha, va, tcol in (
            ("neg", "−", 0.02, 0.94, "left", "top", NEG_POLE_COLOR),
            ("pos", "+", 0.98, 0.06, "right", "bottom", col),
        ):
            bw = float(mod_sup[f"beta_within_{pfx}"][k])
            ns = int(mod_sup[f"n_sig_{pfx}"][k])
            bw_s = f"{bw:.3f}" if np.isfinite(bw) else "n/a"
            ax_f.text(
                x_t, y_t, f"{sym} pole β_w = {bw_s} ({ns} sig)", transform=ax_f.transAxes,
                ha=ha, va=va, fontsize=7.8, fontweight="bold", color=tcol,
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
