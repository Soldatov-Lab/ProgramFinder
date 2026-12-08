"""Diagnostic figures for ``tl.classify_poles`` (matplotlib): cohort overview & per-IC panels."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .. import _poles
from ..get import _parse_component_index, _resolve_feature_split_glm, pole_table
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
    if k in labels:
        return str(labels[k])
    cid = f"c{k}"
    if cid in labels:
        return str(labels[cid])
    return ""


def _resolve_glm_for_plot(adata, key: str, poles_spec: dict, modality, result_key):
    glm_keys = poles_spec.get("glm_keys", {})
    if result_key is not None or modality is not None:
        res = _resolve_feature_split_glm(adata, key, modality=modality, result_key=result_key)
        mod_label = res.get("params", {}).get("modality") or modality or "features"
        return res, str(mod_label)
    if not glm_keys:
        return None, None
    first_label = next(iter(glm_keys))
    sk = glm_keys[first_label]
    return adata.uns[key][sk], str(first_label)


def _extract_primary_opposite_beta(ptbl, poles_spec: dict, modality=None):
    mod_sup = poles_spec.get("modality_support", {})
    if not mod_sup:
        return None, None, ""
    if modality is not None:
        if modality not in mod_sup:
            raise KeyError(
                f"modality {modality!r} not in pole support; available: {sorted(mod_sup)}"
            )
        bp = np.asarray(mod_sup[modality]["beta_within_pos"], dtype=np.float64)
        bn = np.asarray(mod_sup[modality]["beta_within_neg"], dtype=np.float64)
        mod_desc = modality.upper()
    elif len(mod_sup) == 1:
        only_lbl, sup = next(iter(mod_sup.items()))
        bp = np.asarray(sup["beta_within_pos"], dtype=np.float64)
        bn = np.asarray(sup["beta_within_neg"], dtype=np.float64)
        mod_desc = "" if only_lbl == "features" else only_lbl.upper()
    else:
        bp = np.nanmax(
            np.vstack([np.asarray(s["beta_within_pos"], dtype=np.float64) for s in mod_sup.values()]),
            axis=0,
        )
        bn = np.nanmax(
            np.vstack([np.asarray(s["beta_within_neg"], dtype=np.float64) for s in mod_sup.values()]),
            axis=0,
        )
        mod_desc = "max across modalities"

    prim = np.asarray(ptbl["primary_pole"], dtype=str)
    orient = np.asarray(ptbl["orientation"], dtype=np.int64)
    flip = (prim == "-") | ((prim == "+/-") & (orient < 0))
    b_prim = np.where(flip, bn, bp)
    b_opp = np.where(flip, bp, bn)
    return np.nan_to_num(b_prim, nan=0.0), np.nan_to_num(b_opp, nan=0.0), mod_desc


def _select_representative_components(ptbl, max_rows: int = 6) -> list[int]:
    """Pick up to ``max_rows`` representative ICs spanning the discovered classes."""
    arch = np.asarray(ptbl["architecture"], dtype=str)
    tail_hi = np.maximum(
        np.asarray(ptbl["tail_pos"], dtype=np.float64),
        np.asarray(ptbl["tail_neg"], dtype=np.float64),
    )
    tail_sym = np.asarray(ptbl["tail_symmetry"], dtype=np.float64)
    present_classes = [c for c in ARCH_ORDER if np.any(arch == c)]
    if not present_classes:
        return list(range(min(len(ptbl), max_rows)))

    per_class: dict[str, list[int]] = {}
    for cls in present_classes:
        idx = np.flatnonzero(arch == cls)
        if cls == "two_tail_axis":
            order = idx[np.argsort(-tail_sym[idx])]
        elif cls == "unconfirmed":
            order = idx[np.argsort(tail_hi[idx])]
        else:
            order = idx[np.argsort(-tail_hi[idx])]
        per_class[cls] = [int(i) for i in order]

    picked: list[int] = []
    depth = 0
    while len(picked) < max_rows:
        added = False
        for cls in present_classes:
            if depth < len(per_class[cls]) and len(picked) < max_rows:
                picked.append(per_class[cls][depth])
                added = True
        if not added:
            break
        depth += 1
    return picked


def pole_summary(
    adata,
    *,
    key: str = "pf_gica",
    poles_key: str = "poles",
    modality: str | None = None,
    min_tail_symmetry: float = 0.70,
    min_tail_reach: float | None = None,
    min_beta_within: float = 0.055,
    min_conf: float = 0.40,
    min_n_sig: int = 10,
    sample_level_share: float = 0.75,
    spike_support: float = 100.0,
    annotate_top: int = 6,
    labels: dict | None = None,
    figsize=None,
    save=None,
):
    """Cohort-wide 2-panel summary of :func:`programfinder.tl.classify_poles`.

    - **Panel 1 (Cell space):** primary-pole vs. opposite-pole ``tail_q`` reach
      in MAD-``z`` units (default 99th vs. 1st percentile, Gaussian = ``2.33``),
      separating balanced ``two_tail_axis`` components (upper-right wedge above
      both ``min_tail_reach`` and ``y = min_tail_symmetry * x``) from one-sided
      states (extending right along low ``y``) and Gaussian noise (clustered at
      ``(2.33, 2.33)``).
    - **Panel 2 (Feature space, when GLM is present):** primary-pole vs.
      opposite-pole ``beta_within``, mirroring Panel 1 and separating
      ``one_tail`` (bottom-right), ``one_tail_repressed`` / ``two_tail_axis``
      (top-right), and ``unconfirmed`` / ``unassessable_sample`` (bottom-left).
    """
    plt = _plt()
    ptbl = pole_table(
        adata,
        key=key,
        poles_key=poles_key,
        min_tail_symmetry=min_tail_symmetry,
        min_tail_reach=min_tail_reach,
        min_beta_within=min_beta_within,
        min_conf=min_conf,
        min_n_sig=min_n_sig,
        sample_level_share=sample_level_share,
        spike_support=spike_support,
    )
    poles_spec = adata.uns[key][poles_key]
    tail_q = float(poles_spec.get("params", {}).get("tail_q", 0.01))
    z_gauss = float(norm.ppf(1.0 - tail_q))
    reach_cut = z_gauss + 0.174 if min_tail_reach is None else float(min_tail_reach)
    pct_hi = f"q{100.0 * (1.0 - tail_q):g}"
    pct_lo = f"q{100.0 * tail_q:g}"

    arch = np.asarray(ptbl["architecture"], dtype=str)
    tp = np.asarray(ptbl["tail_pos"], dtype=np.float64)
    tn = np.asarray(ptbl["tail_neg"], dtype=np.float64)
    t_prim = np.maximum(tp, tn)
    t_opp = np.minimum(tp, tn)

    b_prim, b_opp, mod_desc = _extract_primary_opposite_beta(ptbl, poles_spec, modality=modality)
    has_glm = b_prim is not None
    n_panels = 2 if has_glm else 1
    if figsize is None:
        figsize = (10.8, 4.3) if has_glm else (5.8, 4.3)

    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    ax1 = axes[0] if has_glm else axes

    # Panel 1: 2D Primary vs Opposite tail reach (MAD z)
    for cls in ARCH_ORDER:
        m = arch == cls
        if not np.any(m):
            continue
        ax1.scatter(
            t_prim[m],
            t_opp[m],
            s=42 if cls != "unconfirmed" else 28,
            color=ARCH_COLORS[cls],
            alpha=0.88 if cls != "unconfirmed" else 0.62,
            edgecolors="white",
            linewidths=0.5,
            zorder=3 if cls != "unconfirmed" else 2,
            label=f"{cls} ({int(m.sum())})",
        )

    x_hi = max(6.0, float(np.max(t_prim)) * 1.15)
    y_hi = max(3.6, float(np.max(t_opp)) * 1.18)
    y_lo = max(0.8, min(1.4, float(np.min(t_opp)) * 0.85))
    x_lo = max(1.5, min(2.0, float(np.min(t_prim)) * 0.90))

    # Gaussian crosshair + two-tail symmetry boundary
    ax1.axvline(z_gauss, color=MUTED, ls=":", lw=0.9, alpha=0.8, zorder=1)
    ax1.axhline(z_gauss, color=MUTED, ls=":", lw=0.9, alpha=0.8, zorder=1)
    use_reach_floor = (not has_glm) or (min_tail_reach is not None)
    if use_reach_floor:
        xs_cone = np.geomspace(reach_cut, x_hi, 80)
        ys_cone = np.maximum(reach_cut, float(min_tail_symmetry) * xs_cone)
        ax1.plot([reach_cut, reach_cut], [reach_cut, y_hi], color=MUTED, ls="--", lw=1.0, zorder=1)
    else:
        xs_cone = np.geomspace(x_lo, x_hi, 80)
        ys_cone = float(min_tail_symmetry) * xs_cone
    ax1.plot(xs_cone, ys_cone, color=MUTED, ls="--", lw=1.0, zorder=1)
    ax1.fill_between(
        xs_cone,
        np.minimum(ys_cone, y_hi),
        y_hi,
        color=ARCH_COLORS["two_tail_axis"],
        alpha=0.05,
        zorder=0,
    )

    ax1.set_xscale("log")
    ax1.set_xlim(x_lo, x_hi)
    ax1.set_ylim(y_lo, y_hi)
    xticks = [t for t in (2, 3, 5, 10, 20, 40) if x_lo <= t <= x_hi]
    if xticks:
        ax1.set_xticks(xticks)
        ax1.set_xticklabels([str(t) for t in xticks])
    ax1.set_xlabel(f"Primary tail reach ({pct_hi}, MAD z; Gaussian = {z_gauss:.2f})", fontsize=8.8)
    ax1.set_ylabel(f"Opposite tail reach ({pct_lo}, MAD z)", fontsize=8.8)
    ax1.set_title("1. Cell-space tail reach", loc="left", fontsize=10, fontweight="semibold")
    _clean_spines(ax1)
    ax1.legend(fontsize=8, frameon=False, loc="upper right")

    if has_glm:
        ax2 = axes[1]
        for cls in ARCH_ORDER:
            m = arch == cls
            if not np.any(m):
                continue
            ax2.scatter(
                b_prim[m],
                b_opp[m],
                s=42 if cls != "unconfirmed" else 28,
                color=ARCH_COLORS[cls],
                alpha=0.88 if cls != "unconfirmed" else 0.62,
                edgecolors="white",
                linewidths=0.5,
                zorder=3 if cls != "unconfirmed" else 2,
                label=cls,
            )
        ax2.axvline(float(min_beta_within), color=MUTED, ls="--", lw=1.0, zorder=1)
        ax2.axhline(float(min_beta_within), color=MUTED, ls="--", lw=1.0, zorder=1)
        lim = max(0.15, float(max(np.max(b_prim), np.max(b_opp))) * 1.12)
        y_top = max(0.12, float(np.max(b_opp)) * 1.18)
        ax2.plot([0.0, lim], [0.0, lim], color=MUTED, ls=":", lw=0.8, alpha=0.7, zorder=1)
        ax2.set_xlim(-0.015, lim)
        ax2.set_ylim(-0.015, y_top)
        sfx = f" ({mod_desc})" if mod_desc else ""
        ax2.set_xlabel(f"Primary pole β_within{sfx}", fontsize=8.8)
        ax2.set_ylabel(f"Opposite pole β_within{sfx}", fontsize=8.8)
        ax2.set_title("2. Within-sample feature support", loc="left", fontsize=10, fontweight="semibold")
        _clean_spines(ax2)

        # Annotate selected notable components cleanly on Panel 2 (with vertical de-overlap)
        if int(annotate_top) > 0:
            score = b_prim + b_opp
            order = np.argsort(-score)
            shown: list[int] = []
            for cls_pref in ("two_tail_axis", "one_tail", "one_tail_repressed"):
                for k in order:
                    if arch[k] == cls_pref and int(k) not in shown:
                        shown.append(int(k))
                        break
            for k in order:
                if len(shown) >= int(annotate_top):
                    break
                if arch[k] == "unconfirmed" or int(k) in shown:
                    continue
                shown.append(int(k))

            min_dy = 0.085 * y_top
            min_dx = 0.60 * lim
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
                txt = f"c{k} ({lbl})" if lbl else f"c{k}"
                ha = "right" if px > 0.76 * lim else "left"
                dx_data = (-0.025 if ha == "right" else 0.025) * lim
                ax2.annotate(
                    txt,
                    xy=(px, py),
                    xytext=(px + dx_data, ty),
                    ha=ha,
                    va="center",
                    fontsize=7.5,
                    color=INK2,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6}
                    if abs(ty - py) > 0.02 * y_top
                    else None,
                )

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
    min_tail_symmetry: float = 0.70,
    min_tail_reach: float | None = None,
    min_beta_within: float = 0.055,
    min_conf: float = 0.40,
    min_n_sig: int = 10,
    sample_level_share: float = 0.75,
    spike_support: float = 100.0,
    max_rows: int = 6,
    figsize=None,
    save=None,
):
    """Per-component 2-panel diagnostic figure for :func:`programfinder.tl.classify_poles`.

    Each row displays one component:

    - **Left panel (Cell space):** log10-density of MAD-standardized activity
      ``z`` across ``[p0.1, p99.9]`` against the :math:`\\mathcal{N}(0, 1)`
      parabola, with the top-1 sample contribution shaded whenever
      ``sample_key`` was provided.
    - **Right panel (Feature space, when GLM is present):** feature ``Loading SD``
      (x) vs. within-sample ``beta_within`` (y) across the top loaded ``+`` and
      ``-`` fitted features plus bulk background features; filled markers are
      FDR-significant with concordant sign.
    """
    plt = _plt()
    ptbl = pole_table(
        adata,
        key=key,
        poles_key=poles_key,
        min_tail_symmetry=min_tail_symmetry,
        min_tail_reach=min_tail_reach,
        min_beta_within=min_beta_within,
        min_conf=min_conf,
        min_n_sig=min_n_sig,
        sample_level_share=sample_level_share,
        spike_support=spike_support,
    )
    poles_spec = adata.uns[key][poles_key]
    tail_q = float(poles_spec.get("params", {}).get("tail_q", 0.01))
    A = np.asarray(adata.obsm[f"X_{key}"], dtype=np.float64)
    K = A.shape[1]
    _, _, _, Z_mad = _poles.mad_tail_reach(A, tail_q=tail_q)

    if components is None:
        comp_indices = _select_representative_components(ptbl, max_rows=int(max_rows))
    else:
        comp_indices = [_parse_component_index(c, K) for c in components]
    if not comp_indices:
        raise ValueError("components must contain at least one component")

    glm_res, mod_label = _resolve_glm_for_plot(adata, key, poles_spec, modality, result_key)
    has_glm = glm_res is not None

    sample_key = poles_spec.get("params", {}).get("sample_key")
    has_samples = False
    uniq_s = s_codes = None
    if sample_key is not None and sample_key in adata.obs:
        s_arr = adata.obs[sample_key].astype(str).to_numpy()
        uniq_s, s_codes = np.unique(s_arr, return_inverse=True)
        has_samples = uniq_s.size >= 2

    if has_glm:
        loadings_all = np.asarray(adata.varm[f"{key}_loadings"], dtype=np.float64)
        mod = glm_res.get("params", {}).get("modality")
        if mod is not None:
            pca_key = adata.uns[key]["params"]["use_key"]
            lo, hi = adata.uns[pca_key]["feature_offsets"][mod]
            L_mod = loadings_all[int(lo) : int(hi)]
        else:
            L_mod = loadings_all
        f_idx = np.asarray(glm_res["features"], dtype=np.int64)
        scale_w = _poles.within_sample_scale(glm_res, K)
        alpha = float(poles_spec.get("params", {}).get("alpha", 0.05))
        z_thresh = float(poles_spec.get("params", {}).get("z_thresh", 3.0))
        mod_sup_map = poles_spec.get("modality_support", {})
        mod_sup = mod_sup_map.get(mod_label)
        if mod_sup is None and mod_sup_map:
            mod_sup = next(iter(mod_sup_map.values()))
    else:
        z_thresh = float(poles_spec.get("params", {}).get("z_thresh", 3.0))

    n_rows = len(comp_indices)
    n_cols = 2 if has_glm else 1
    if figsize is None:
        figsize = (11.0, 2.35 * n_rows) if has_glm else (5.8, 2.35 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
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

        # ---- Left panel: Cell space log10-density ----
        ax_c = axes[row_i, 0]
        zk = Z_mad[:, k]
        x_lo = max(-8.0, min(-4.0, float(np.percentile(zk, 0.1))))
        x_hi = min(16.0, max(4.0, float(np.percentile(zk, 99.9))))
        edges = np.linspace(x_lo, x_hi, 49)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bw = edges[1] - edges[0]
        N = float(len(zk))

        h_all, _ = np.histogram(np.clip(zk, x_lo, x_hi - 1e-9), bins=edges)
        dens_all = h_all / (N * bw)
        y_all = np.where(dens_all > 10**ymin_log, np.log10(np.maximum(dens_all, 1e-12)), ymin_log)

        gx = np.linspace(x_lo, x_hi, 120)
        gd = np.exp(-0.5 * gx * gx) / np.sqrt(2.0 * np.pi)
        g_ok = gd >= 10**ymin_log
        ax_c.plot(
            gx[g_ok], np.log10(gd[g_ok]), color=MUTED, ls="--", lw=1.1, alpha=0.85,
            label="N(0,1)" if row_i == 0 else None, zorder=2,
        )

        ax_c.fill_between(centers[1:-1], ymin_log, y_all[1:-1], color=col, alpha=0.14, zorder=1)
        ax_c.plot(
            centers[1:-1], y_all[1:-1], color=INK, lw=1.5,
            label="All cells" if row_i == 0 else None, zorder=4,
        )

        sample_note = ""
        if has_samples:
            bsh = float(ptbl["between_sample_share"].iloc[k])
            top_name = str(ptbl["top_sample"].iloc[k])
            top_sh = float(ptbl["top_sample_tail_share"].iloc[k])
            if top_name:
                top_mask = s_codes == int(np.searchsorted(uniq_s, top_name))
                h_top, _ = np.histogram(np.clip(zk[top_mask], x_lo, x_hi - 1e-9), bins=edges)
                dens_top = h_top / (N * bw)
                y_top = np.where(
                    dens_top > 10**ymin_log, np.log10(np.maximum(dens_top, 1e-12)), ymin_log
                )
                d_col = DONOR_WARN_COLOR if (np.isfinite(bsh) and bsh >= sample_level_share) else col
                ax_c.fill_between(centers[1:-1], ymin_log, y_top[1:-1], color=d_col, alpha=0.32, zorder=2)
                ax_c.plot(
                    centers[1:-1], y_top[1:-1], color=d_col, lw=1.15, alpha=0.9,
                    label="Top 1 sample" if row_i == 0 else None, zorder=3,
                )
                if np.isfinite(top_sh):
                    sample_note = f" | top {top_name}: {100.0 * top_sh:.0f}% (|z|>{z_thresh:g})"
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
        orient_part = f" [{arch}, pole {prim}]" if prim != "+" else f" [{arch}]"
        ax_c.set_title(
            f"{name_part}{orient_part}",
            loc="left",
            fontsize=9.5,
            fontweight="semibold",
            color=col,
        )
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

        # ---- Right panel: Feature space Loading SD vs beta_within ----
        if not has_glm:
            continue
        ax_f = axes[row_i, 1]
        lk_all = L_mod[:, k]
        lk_sd = lk_all[f_idx] / max(float(lk_all.std()), 1e-12)
        cw = np.asarray(glm_res["coef"][:, k], dtype=np.float64) * scale_w[k]
        qv = np.asarray(glm_res["qvalue"][:, k], dtype=np.float64)

        ok = np.isfinite(cw) & np.isfinite(qv)
        ok_idx = np.flatnonzero(ok)
        n_top = int(n_top_features)
        ord_pos = ok_idx[np.argsort(-lk_sd[ok_idx])[:n_top]]
        ord_neg = ok_idx[np.argsort(lk_sd[ok_idx])[:n_top]]
        mid_pool = ok_idx[np.abs(lk_sd[ok_idx]) < 1.5]
        rng = np.random.default_rng(k)
        rand_mid = (
            rng.choice(mid_pool, size=min(int(n_bg_features), mid_pool.size), replace=False)
            if mid_pool.size > 0
            else np.zeros(0, dtype=np.int64)
        )

        sel_all = np.concatenate([ord_pos, ord_neg]) if (ord_pos.size or ord_neg.size) else ok_idx
        xlim = min(14.0, max(5.0, float(np.percentile(np.abs(lk_sd[sel_all]), 98)) * 1.12)) if sel_all.size else 8.0
        ylim = min(1.25, max(0.22, float(np.percentile(np.abs(cw[sel_all]), 98)) * 1.25)) if sel_all.size else 0.35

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
                s=10, color=MUTED, alpha=0.35, edgecolors="none", zorder=2,
            )

        for idx_arr, sign_val, pcol in ((ord_pos, 1.0, col), (ord_neg, -1.0, NEG_POLE_COLOR)):
            if not idx_arr.size:
                continue
            xs = np.clip(lk_sd[idx_arr], -xlim, xlim)
            ys = np.clip(cw[idx_arr], -ylim, ylim)
            sig = (qv[idx_arr] < alpha) & ((sign_val * cw[idx_arr]) > 0.0)
            if np.any(~sig):
                ax_f.scatter(
                    xs[~sig], ys[~sig], s=18, facecolors="none", edgecolors=MUTED,
                    linewidths=0.7, alpha=0.65, zorder=3,
                )
            if np.any(sig):
                ax_f.scatter(
                    xs[sig], ys[sig], s=22, color=pcol, alpha=0.85,
                    edgecolors="white", linewidths=0.3, zorder=4,
                )

        ax_f.set_xlim(-xlim, xlim)
        ax_f.set_ylim(-ylim, ylim)
        ax_f.tick_params(labelsize=8)
        if row_i == n_rows - 1:
            ax_f.set_xlabel("Raw feature loading (SD)", fontsize=8.8)
        ax_f.set_ylabel("Within-sample β", fontsize=8.3)

        bw_p = float(mod_sup["beta_within_pos"][k]) if mod_sup is not None else np.nan
        bw_n = float(mod_sup["beta_within_neg"][k]) if mod_sup is not None else np.nan
        ns_p = int(mod_sup["n_sig_pos"][k]) if mod_sup is not None else 0
        ns_n = int(mod_sup["n_sig_neg"][k]) if mod_sup is not None else 0

        ax_f.text(
            0.02, 0.94, f"− pole β_w = {bw_n:.3f} ({ns_n} sig)",
            transform=ax_f.transAxes, ha="left", va="top",
            fontsize=7.8, fontweight="semibold", color=NEG_POLE_COLOR,
        )
        ax_f.text(
            0.98, 0.06, f"+ pole β_w = {bw_p:.3f} ({ns_p} sig)",
            transform=ax_f.transAxes, ha="right", va="bottom",
            fontsize=7.8, fontweight="semibold", color=col,
        )
        mod_hdr = "" if mod_label == "features" else f" ({mod_label.upper()})"
        orient_note = " · flipped (− primary)" if orient < 0 else ""
        if row_i == 0:
            ax_f.set_title(
                f"Feature space{mod_hdr}: loading vs β_within (filled = q < {alpha:g}){orient_note}",
                loc="left", fontsize=9.0, color=INK2,
            )
        elif orient_note:
            ax_f.set_title(orient_note.removeprefix(" · "), loc="left", fontsize=8.5, color=INK2)
        _clean_spines(ax_f)

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
