"""ForceAtlas2 IC stability map with Leiden clusters and inter-cluster bridge edges."""

from __future__ import annotations

import numpy as np

__all__ = ["stability_map"]

_VERDICT_COLORS = {
    "axis": "#2e8b57",
    "group": "#d97706",
    "unresolved": "#dc2626",
    "low support": "#94a3b8",
}


def _quad_curve(p: np.ndarray, q: np.ndarray, rad: float = 0.14, n: int = 36):
    """Quadratic Bezier curve between 2-D points ``p`` and ``q``."""
    d = q - p
    ctrl = 0.5 * (p + q) + rad * np.array([d[1], -d[0]])
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = ((1.0 - t) ** 2) * p + 2.0 * (1.0 - t) * t * ctrl + (t ** 2) * q
    return pts, 0.25 * p + 0.5 * ctrl + 0.25 * q


def stability_map(
    adata,
    *,
    key: str = "pf_gica",
    color_by: str = "verdict",
    bridge_min_edges: int | None = None,
    labels: dict | None = None,
    show_bridges: bool = True,
    show_labels: bool = True,
    point_size: float = 24.0,
    figsize: tuple[float, float] = (8.8, 6.6),
    ax=None,
    save=None,
):
    """Plot the ForceAtlas2 IC stability map with Leiden clusters and bridge edges.

    Each point is one bootstrap refit IC (``bootstraps * r`` points total).
    Curved edges connect Leiden clusters joined by at least ``bridge_min_edges``
    inter-cluster kNN bridges, highlighting rotating multi-IC subspaces as
    connected components.

    Parameters
    ----------
    adata : AnnData
        AnnData on which :func:`programfinder.tl.gica_stability` was run with
        ``bootstraps >= 2`` and ``build_map=True``.
    key : str, default ``"pf_gica"``
        gICA key under ``adata.uns``.
    color_by : ``"verdict"``, ``"cluster"``, or ``"slot"``, default ``"verdict"``
        How to color refit IC points.
    bridge_min_edges : int or None, default ``None``
        Minimum inter-cluster bridge edges to draw; defaults to the threshold
        recorded by :func:`programfinder.tl.gica_stability`. Note that
        overriding this changes displayed bridge arcs only, not stored groups.
    labels : dict[int | str, str] or None, default ``None``
        Optional human-readable program names keyed by component index ``k`` or
        ``"c{k}"``.
    show_bridges : bool, default ``True``
        Draw curved inter-cluster bridge arcs and bridge-count badges.
    show_labels : bool, default ``True``
        Annotate each Leiden cluster centroid with its home reference component(s).
    point_size : float, default ``24.0``
        Marker area for refit IC points.
    figsize : tuple[float, float], default ``(8.8, 6.6)``
        Figure size when ``ax`` is ``None``.
    ax : matplotlib.axes.Axes or None, default ``None``
        Existing axes to draw onto.
    save : str, Path, or None, default ``None``
        Optional file path to save the figure.
    """
    import matplotlib.pyplot as plt

    if color_by not in ("verdict", "cluster", "slot"):
        raise ValueError(f"color_by must be 'verdict', 'cluster', or 'slot', got {color_by!r}")
    if key not in adata.uns or "stability" not in adata.uns[key]:
        raise KeyError(f"no stability results under {key!r}; run tl.gica_stability first")
    stab = adata.uns[key]["stability"]
    if "ic_map" not in stab:
        raise KeyError(
            f"no IC stability map under {key!r}; run tl.gica_stability(..., bootstraps=..., build_map=True)"
        )
    if color_by == "verdict" and ("groups" not in stab or "verdict" not in stab["groups"]):
        raise KeyError(
            f"color_by='verdict' requires stability['groups']['verdict'] under {key!r}; "
            "use color_by='cluster' or 'slot', or rerun tl.gica_stability(..., build_map=True)"
        )

    imap = stab["ic_map"]
    coords = np.asarray(imap["fa2"], dtype=np.float64)
    cluster = np.asarray(imap["cluster"], dtype=np.int64)
    slot = np.asarray(imap["slot"], dtype=np.int64)
    home_cluster = np.asarray(imap["home_cluster"], dtype=np.int64)
    centroids = np.asarray(imap["cluster_centroid"], dtype=np.float64)
    n_clusters = int(imap["n_clusters"])
    n_runs = int(imap["n_runs"])
    min_b = (
        int(imap["params"]["bridge_min_edges"])
        if bridge_min_edges is None
        else max(1, int(bridge_min_edges))
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure

    # 1. Draw bridge arcs behind points
    if show_bridges:
        ba = np.asarray(imap["bridges_a"], dtype=np.int64)
        bb = np.asarray(imap["bridges_b"], dtype=np.int64)
        bn = np.asarray(imap["bridges_n_edges"], dtype=np.int64)
        keep = bn >= min_b
        if np.any(keep):
            max_n = int(bn[keep].max())
            for a, b, cnt in zip(ba[keep], bb[keep], bn[keep]):
                pts, mid = _quad_curve(centroids[a], centroids[b])
                ax.plot(
                    pts[:, 0], pts[:, 1], color="#64748b", alpha=0.55,
                    lw=1.0 + 3.0 * (float(cnt) / max_n), zorder=1,
                )
                ax.text(
                    mid[0], mid[1], str(int(cnt)), fontsize=7.5, color="#334155",
                    ha="center", va="center", zorder=2,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
                )

    # 2. Scatter refit IC points
    if color_by == "verdict":
        verdicts = np.asarray(stab["groups"]["verdict"], dtype=str)
        pt_verdict = verdicts[slot]
        for label in ("axis", "group", "unresolved", "low support"):
            mask = pt_verdict == label
            if not np.any(mask):
                continue
            ax.scatter(
                coords[mask, 0], coords[mask, 1], s=point_size, color=_VERDICT_COLORS[label],
                alpha=0.82, edgecolors="white", linewidths=0.3,
                label=f"{label} ({int(np.sum(verdicts == label))})", zorder=3,
            )
        ax.legend(frameon=False, fontsize=8.5, loc="best")
    else:
        ids, n_cat = (cluster, n_clusters) if color_by == "cluster" else (slot, int(imap["n_comps"]))
        cmap = plt.get_cmap("tab20" if n_cat <= 20 else "gist_ncar")
        ax.scatter(
            coords[:, 0], coords[:, 1], s=point_size, c=cmap(ids / max(n_cat - 1, 1)),
            alpha=0.78, edgecolors="none", zorder=3,
        )

    # 3. Annotate cluster centroids (offset slightly above so point clouds stay visible)
    if show_labels:
        for c in range(n_clusters):
            members = np.flatnonzero(home_cluster == c).tolist()
            if not members:
                continue
            k0 = members[0]
            lbl = (
                labels.get(k0, labels.get(f"c{k0}"))
                if (labels is not None and len(members) == 1)
                else None
            )
            if lbl is not None:
                txt = f"c{k0}: {lbl}"
            elif len(members) <= 3:
                txt = "+".join(f"c{m}" for m in members)
            else:
                txt = "+".join(f"c{m}" for m in members[:3]) + f"+({len(members) - 3})"
            ax.annotate(
                txt, xy=(centroids[c, 0], centroids[c, 1]), xytext=(0, 7),
                textcoords="offset points", fontsize=7.6, fontweight="semibold",
                color="#0f172a", ha="center", va="bottom", zorder=4,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#cbd5e1", lw=0.6, alpha=0.82),
            )

    boot = stab.get("bootstrap") or stab.get("feature_bootstrap") or stab.get("cell_bootstrap") or {}
    axis_name = boot.get("axis", "features")
    n_groups = len(stab.get("groups", {}).get("record_group", []))
    ax.set_title(
        f"IC stability map ({axis_name} bootstrap, B={n_runs}) · "
        f"{n_clusters} {imap['cluster_method']} clusters, {n_groups} groups "
        f"[{imap['layout_backend']}]",
        fontsize=10.0,
    )
    ax.set_xlabel("FA2 1", fontsize=9.0)
    ax.set_ylabel("FA2 2", fontsize=9.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig
