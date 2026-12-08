"""IC stability map: |r| kNN graph, Leiden clusters, bridge groups, and vectorized ForceAtlas2.

Given ``B`` bootstrap gICA refits aligned to the stored reference basis
``(B, n_cells, r)``, every refit IC is a node (``M = B * r`` nodes):

1. Build the undirected union cross-run ``k``-NN graph weighted by
   ``|Pearson r|`` of cell activities across runs (accumulated blockwise so
   memmapped ``keep_refits`` arrays are never materialized whole in RAM).
2. Partition the graph with deterministic Leiden (``igraph`` + ``leidenalg``;
   falls back to deterministic sparse greedy modularity when those optional
   packages are absent) and number clusters by decreasing size.
3. Count inter-cluster kNN *bridge* edges; clusters linked by at least
   ``bridge_min_edges`` bridges (or multiple reference programs sharing one
   merged/ring Leiden cluster) form connected-component program groups whose
   joint subspace recovery is scored by :func:`programfinder._stability.group_recovery`.
4. Embed the IC graph in 2-D with **ForceAtlas2** (Jacomy et al. 2014): uses
   ``cugraph.force_atlas2`` when RAPIDS is installed on GPU, or a fully
   vectorized NumPy / CuPy ForceAtlas2 implementation otherwise.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ._backend import array_module, gpu_available, to_host
from ._stability import group_recovery

__all__ = [
    "abs_corr_matrix",
    "build_ic_map",
    "cluster_ic_graph",
    "connected_component_groups",
    "forceatlas2_layout",
    "knn_union_graph",
    "pack_groups_result",
    "score_program_groups",
]


def abs_corr_matrix(refit_activities, *, use_gpu: bool = True, cell_chunk: int = 32768):
    """Pairwise ``|Pearson r|`` between all ``B * r`` refit IC activity vectors.

    Accumulates means, norms, and the ``(B*r, B*r)`` Gram matrix over cell
    chunks so memmapped ``(B, n_cells, r)`` arrays are never materialized whole
    in host RAM or GPU VRAM. Node index ``b * r + k`` corresponds to bootstrap
    ``b`` and reference slot ``k``. Returns ``(R, run_idx, slot_idx)`` on host.
    """
    if not hasattr(refit_activities, "shape"):
        refit_activities = np.asarray(refit_activities, dtype=np.float32)
    shape = refit_activities.shape
    if len(shape) != 3 or min(shape) == 0:
        raise ValueError(
            f"refit_activities must have shape (B, n_cells, r) with B, n_cells, r > 0, got {shape}"
        )
    B, n_cells, r = map(int, shape)
    n_nodes, chunk = B * r, max(1, min(int(cell_chunk), n_cells))
    xp, _ = array_module(use_gpu)

    def _chunks():
        for start in range(0, n_cells, chunk):
            end = min(start + chunk, n_cells)
            blk = np.asarray(refit_activities[:, start:end, :], dtype=np.float32)
            yield blk.transpose(1, 0, 2).reshape(end - start, n_nodes)

    sums = np.zeros(n_nodes, dtype=np.float64)
    for flat in _chunks():
        sums += flat.sum(axis=0, dtype=np.float64)
    means_xp = xp.asarray((sums / n_cells).astype(np.float32))[None, :]

    gram = xp.zeros((n_nodes, n_nodes), dtype=xp.float64)
    for flat in _chunks():
        Xc = xp.asarray(flat, dtype=xp.float32) - means_xp
        gram += (Xc.T @ Xc).astype(xp.float64)
        del Xc

    G = np.asarray(to_host(gram, xp), dtype=np.float64)
    norms = np.sqrt(np.maximum(np.diag(G), 0.0))
    R = np.clip(np.abs(G) / np.maximum(np.outer(norms, norms), 1e-300), 0.0, 1.0)
    np.fill_diagonal(R, 1.0)
    return R, np.repeat(np.arange(B, dtype=np.int64), r), np.tile(np.arange(r, dtype=np.int64), B)


def knn_union_graph(R: np.ndarray, *, n_neighbors: int = 15, run_idx: np.ndarray | None = None):
    """Undirected union ``k``-NN graph (``u < v``) weighted by ``|r|``.

    When ``run_idx`` is provided, same-run ICs are masked out so neighbor edges
    capture strictly cross-run recurrence.
    """
    R = np.asarray(R, dtype=np.float64)
    n = R.shape[0]
    if n < 2:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float64)
    ridx = np.arange(n, dtype=np.int64) if run_idx is None else np.asarray(run_idx, dtype=np.int64)
    same = ridx[:, None] == ridx[None, :]
    valid_per_row = int((~same).sum(axis=1).min())
    if valid_per_row <= 0:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float64)
    A = np.where(same, -np.inf, R)
    k = min(max(int(n_neighbors), 1), valid_per_row)
    dst = np.argpartition(-A, kth=k - 1, axis=1)[:, :k].ravel().astype(np.int64)
    src = np.repeat(np.arange(n, dtype=np.int64), k)
    edges = np.unique(np.sort(np.column_stack([src, dst]), axis=1), axis=0)
    return edges, np.maximum(R[edges[:, 0], edges[:, 1]], 1e-12)


def _relabel_by_size(membership: np.ndarray) -> np.ndarray:
    """Number clusters ``0 .. C-1`` by decreasing size (ties: lowest node index first)."""
    _, first, inv, sizes = np.unique(
        membership, return_index=True, return_inverse=True, return_counts=True
    )
    order = np.lexsort((first, -sizes))
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order), dtype=np.int64)
    return remap[inv]


def _greedy_modularity_fallback(
    n_nodes: int, edges: np.ndarray, weights: np.ndarray, *, resolution: float = 1.0
) -> tuple[np.ndarray, float]:
    """Deterministic greedy RB-modularity partitioning on sparse CSR adjacency."""
    m2 = float(2.0 * weights.sum()) if edges.shape[0] else 0.0
    if m2 <= 0.0:
        return np.arange(n_nodes, dtype=np.int64), 0.0

    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = sparse.csr_matrix(
        (np.concatenate([weights, weights]), (src, dst)), shape=(n_nodes, n_nodes), dtype=np.float64
    )
    deg = np.asarray(adj.sum(axis=1)).ravel()
    memb = np.arange(n_nodes, dtype=np.int64)
    comm_deg = deg.copy()

    for _ in range(50):
        moved = False
        for i in range(n_nodes):
            s, e = adj.indptr[i], adj.indptr[i + 1]
            if s == e:
                continue
            ci, ki = int(memb[i]), float(deg[i])
            uniq_c, inv = np.unique(memb[adj.indices[s:e]], return_inverse=True)
            w_to_c = np.bincount(inv, weights=adj.data[s:e])
            w_cur = float(w_to_c[uniq_c == ci].sum())
            k_cur_without_i = float(comm_deg[ci]) - ki
            k_target = np.where(uniq_c == ci, k_cur_without_i, comm_deg[uniq_c])
            delta = (w_to_c - w_cur) - resolution * ki * (k_target - k_cur_without_i) / m2
            best_pos = int(np.argmax(delta))
            if delta[best_pos] > 1e-12:
                best_c = int(uniq_c[best_pos])
                comm_deg[ci] -= ki
                comm_deg[best_c] += ki
                memb[i] = best_c
                moved = True
        if not moved:
            break

    memb = _relabel_by_size(memb)
    in_w = float(weights[memb[edges[:, 0]] == memb[edges[:, 1]]].sum())
    c_deg = np.bincount(memb, weights=deg)
    return memb, float((2.0 * in_w) / m2 - resolution * np.sum((c_deg / m2) ** 2))


def cluster_ic_graph(
    n_nodes: int,
    edges: np.ndarray,
    weights: np.ndarray,
    *,
    resolution: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, float, str]:
    """Deterministic Leiden clustering on the IC kNN graph (with sparse NumPy fallback).

    Returns ``(membership, modularity, method)`` with clusters numbered by
    decreasing size.
    """
    if n_nodes == 0:
        return np.empty(0, dtype=np.int64), 0.0, "empty"
    if edges.shape[0] == 0:
        return np.arange(n_nodes, dtype=np.int64), 0.0, "isolated"
    try:
        import igraph as ig
        import leidenalg

        g = ig.Graph(n=int(n_nodes), edges=edges.tolist())
        g.es["weight"] = weights.tolist()
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=float(resolution),
            seed=int(seed),
        )
        memb = _relabel_by_size(np.asarray(part.membership, dtype=np.int64))
        mod = float(g.modularity(memb.tolist(), weights="weight", resolution=float(resolution)))
        return memb, mod, "leiden"
    except ImportError:
        warnings.warn(
            "igraph/leidenalg not installed; using built-in deterministic greedy modularity "
            "fallback for IC graph clustering. Install `programfinder[graph]` for Leiden.",
            UserWarning,
            stacklevel=3,
        )
        memb, mod = _greedy_modularity_fallback(
            n_nodes, edges, weights, resolution=float(resolution)
        )
        return memb, mod, "modularity_fallback"


def forceatlas2_layout(
    n_nodes: int,
    edges: np.ndarray,
    weights: np.ndarray,
    *,
    max_iter: int = 200,
    scaling_ratio: float = 2.0,
    gravity: float = 1.0,
    strong_gravity: bool = False,
    lin_log: bool = False,
    jitter_tolerance: float = 1.0,
    seed: int = 0,
    use_gpu: bool = True,
    backend: str = "auto",
) -> tuple[np.ndarray, str]:
    """Compute a 2-D ForceAtlas2 layout of the IC kNN graph.

    Parameters
    ----------
    backend : ``"auto"``, ``"cugraph"``, or ``"vectorized"``
        ``"auto"`` uses ``cugraph.force_atlas2`` when ``use_gpu=True``, CUDA is
        available, and RAPIDS (``cudf`` + ``cugraph``) is installed; otherwise
        runs the built-in vectorized NumPy / CuPy ForceAtlas2 implementation.
    """
    if backend not in ("auto", "cugraph", "vectorized"):
        raise ValueError(f"backend must be 'auto', 'cugraph', or 'vectorized', got {backend!r}")
    if backend == "cugraph" and not use_gpu:
        raise ValueError("backend='cugraph' requires use_gpu=True (pass device='gpu' or 'auto')")
    if n_nodes <= 1:
        return np.zeros((n_nodes, 2), dtype=np.float64), "numpy_fa2"

    # Only dispatch to cuGraph when every vertex has an incident edge (edgelist
    # graphs omit isolated vertices) and a CUDA GPU is actually available.
    has_edges = edges.shape[0] > 0
    has_isolated = (not has_edges) or np.unique(edges).size < n_nodes
    if backend == "cugraph" and has_isolated:
        raise ValueError(
            "backend='cugraph' cannot lay out graphs with isolated vertices; "
            "use backend='auto' or 'vectorized'"
        )
    if (
        not has_isolated
        and use_gpu
        and (backend == "cugraph" or (backend == "auto" and gpu_available()))
    ):
        try:
            import cudf
            import cugraph

            G = cugraph.Graph()
            G.from_cudf_edgelist(
                cudf.DataFrame(
                    {
                        "src": edges[:, 0].astype(np.int32),
                        "dst": edges[:, 1].astype(np.int32),
                        "w": weights.astype(np.float32),
                    }
                ),
                source="src",
                destination="dst",
                edge_attr="w",
            )
            init = (
                np.random.default_rng(int(seed))
                .uniform(-1000.0, 1000.0, size=(n_nodes, 2))
                .astype(np.float32)
            )
            pos_list = cudf.DataFrame(
                {"vertex": np.arange(n_nodes, dtype=np.int32), "x": init[:, 0], "y": init[:, 1]}
            )
            layout = (
                cugraph.force_atlas2(
                    G,
                    max_iter=int(max_iter),
                    pos_list=pos_list,
                    scaling_ratio=float(scaling_ratio),
                    gravity=float(gravity),
                    strong_gravity_mode=bool(strong_gravity),
                    lin_log_mode=bool(lin_log),
                    jitter_tolerance=float(jitter_tolerance),
                    random_state=int(seed),
                )
                .to_pandas()
                .sort_values("vertex")
            )
            coords = layout[["x", "y"]].to_numpy(dtype=np.float64)
            coords -= coords.mean(axis=0, keepdims=True)
            return coords, "cugraph"
        except ImportError:
            if backend == "cugraph":
                raise ImportError(
                    "backend='cugraph' requires RAPIDS (`programfinder[rapids-cu12]` "
                    "or `programfinder[rapids-cu13]`)."
                ) from None
        except Exception as exc:
            if backend == "cugraph":
                raise
            warnings.warn(
                f"cugraph.force_atlas2 failed ({exc}); falling back to vectorized ForceAtlas2.",
                UserWarning,
                stacklevel=2,
            )

    # Built-in vectorized ForceAtlas2 (Jacomy et al. 2014) in NumPy or CuPy
    xp, on_gpu = array_module(use_gpu)
    scale_init = max(1.0, float(np.sqrt(n_nodes)))
    pos = xp.asarray(
        np.random.default_rng(int(seed)).normal(0.0, scale_init, size=(n_nodes, 2)), dtype=xp.float64
    )
    deg = np.bincount(edges.ravel(), minlength=n_nodes).astype(np.float64) if has_edges else np.zeros(n_nodes)
    mass = xp.asarray(deg + 1.0, dtype=xp.float64)
    if has_edges:
        u = xp.asarray(edges[:, 0], dtype=xp.int64)
        v = xp.asarray(edges[:, 1], dtype=xp.int64)
        w = xp.asarray(weights, dtype=xp.float64)

    fx_prev = xp.zeros(n_nodes, dtype=xp.float64)
    fy_prev = xp.zeros(n_nodes, dtype=xp.float64)
    speed, speed_efficiency = 1.0, 1.0
    max_step = max(10.0, 2.0 * scale_init)
    chunk = min(1024, n_nodes)

    for _ in range(int(max_iter)):
        fx = xp.zeros(n_nodes, dtype=xp.float64)
        fy = xp.zeros(n_nodes, dtype=xp.float64)
        x_all, y_all = pos[:, 0], pos[:, 1]

        # 1. Exact chunked pairwise repulsion
        for start in range(0, n_nodes, chunk):
            end = min(start + chunk, n_nodes)
            dx = x_all[start:end, None] - x_all[None, :]
            dy = y_all[start:end, None] - y_all[None, :]
            dist2 = dx * dx + dy * dy
            m_prod = mass[start:end, None] * mass[None, :]
            blk_idx = xp.arange(end - start)
            dist2[blk_idx, blk_idx + start] = 1.0
            m_prod[blk_idx, blk_idx + start] = 0.0
            inv_d2 = float(scaling_ratio) * m_prod / xp.maximum(dist2, 1e-6)
            fx[start:end] = (inv_d2 * dx).sum(axis=1)
            fy[start:end] = (inv_d2 * dy).sum(axis=1)

        # 2. Vectorized edge attraction (xp.add.at works on both NumPy and CuPy 14+)
        if has_edges:
            edx, edy = x_all[u] - x_all[v], y_all[u] - y_all[v]
            if lin_log:
                dist = xp.sqrt(xp.maximum(edx * edx + edy * edy, 1e-12))
                att = w * xp.log1p(dist) / dist
            else:
                att = w
            afx, afy = att * edx, att * edy
            xp.add.at(fx, u, -afx)
            xp.add.at(fy, u, -afy)
            xp.add.at(fx, v, afx)
            xp.add.at(fy, v, afy)

        # 3. Central gravity
        if float(gravity) > 0.0:
            if strong_gravity:
                fx -= float(gravity) * mass * x_all
                fy -= float(gravity) * mass * y_all
            else:
                r = xp.hypot(x_all, y_all)
                inv_r = xp.where(r > 1e-12, float(gravity) * mass / xp.maximum(r, 1e-12), 0.0)
                fx -= inv_r * x_all
                fy -= inv_r * y_all

        # 4. Adaptive global speed & per-node swinging/traction damping
        swing = xp.hypot(fx - fx_prev, fy - fy_prev)
        tract = 0.5 * xp.hypot(fx + fx_prev, fy + fy_prev)
        total_swing = float(to_host((mass * swing).sum(), xp))
        total_tract = float(to_host((mass * tract).sum(), xp))
        target_jt = float(jitter_tolerance) * max(0.05, min(1.0, np.sqrt(total_tract) / n_nodes))
        if total_swing > 1e-12:
            if total_swing > target_jt * total_tract:
                speed_efficiency *= 0.7
            elif speed_efficiency < 10.0:
                speed_efficiency *= 1.3
            speed_efficiency = float(np.clip(speed_efficiency, 0.05, 10.0))
            speed = float(min(speed_efficiency * target_jt * total_tract / total_swing, 1.5 * speed))
        else:
            speed = float(min(1.5 * speed, 10.0))

        node_speed = speed / (1.0 + speed * xp.sqrt(xp.maximum(swing, 0.0)))
        step_x, step_y = fx * node_speed, fy * node_speed
        step_norm = xp.hypot(step_x, step_y)
        clip_scale = xp.where(step_norm > max_step, max_step / xp.maximum(step_norm, 1e-12), 1.0)
        pos[:, 0] += step_x * clip_scale
        pos[:, 1] += step_y * clip_scale
        fx_prev, fy_prev = fx, fy

    coords = np.asarray(to_host(pos, xp), dtype=np.float64)
    coords -= coords.mean(axis=0, keepdims=True)
    return coords, ("cupy_fa2" if on_gpu else "numpy_fa2")


def connected_component_groups(
    n_clusters: int,
    home_cluster: np.ndarray,
    bridges_a: np.ndarray,
    bridges_b: np.ndarray,
    bridges_n: np.ndarray,
    *,
    supported: np.ndarray,
    bridge_min_edges: int = 5,
) -> list[dict]:
    """Connected components of Leiden clusters joined by >= ``bridge_min_edges`` bridges.

    Returns multi-program groups (each with >= 2 supported reference programs,
    whether merged into one Leiden cluster or bridged across clusters), sorted
    largest-first.
    """
    nc = int(n_clusters)
    if nc <= 0:
        return []
    keep = np.asarray(bridges_n, dtype=np.int64) >= int(bridge_min_edges)
    ba = np.asarray(bridges_a, dtype=np.int64)[keep]
    bb = np.asarray(bridges_b, dtype=np.int64)[keep]
    bn = np.asarray(bridges_n, dtype=np.int64)[keep]
    adj = sparse.coo_matrix((np.ones(ba.size), (ba, bb)), shape=(nc, nc))
    n_cc, labels = connected_components(adj, directed=False)

    hc = np.asarray(home_cluster, dtype=np.int64)
    sup = np.asarray(supported, dtype=bool)
    groups: list[dict] = []
    for cid in range(n_cc):
        comp = np.flatnonzero(labels == cid)
        members = np.flatnonzero(sup & np.isin(hc, comp)).tolist()
        if len(members) >= 2:
            groups.append({
                "members": members,
                "clusters": comp.tolist(),
                "bridge_edges": int(bn[labels[ba] == cid].sum()),
            })
    groups.sort(key=lambda rec: (-len(rec["members"]), rec["members"]))
    return groups


def pack_groups_result(
    *,
    mode: str,
    gate: float,
    max_below_fraction: float,
    n_runs: int,
    records: list[dict],
    chosen: list[dict | None],
    verdict: list[str],
    bridge_min_edges: int | None = None,
) -> dict:
    """Serialize group-recovery results strictly as HDF5/h5ad-safe flat arrays."""
    rec_names = np.array(
        ["+".join(f"c{int(m)}" for m in rec["members"]) for rec in records], dtype=str
    )
    rec_id_map = {id(rec): idx for idx, rec in enumerate(records)}
    group_id = np.array([-1 if g is None else rec_id_map[id(g)] for g in chosen], dtype=np.int64)
    out = {
        "mode": str(mode),
        "gate": float(gate),
        "max_below_fraction": float(max_below_fraction),
        "n_runs": int(n_runs),
        "record_group": rec_names,
        "record_n_members": np.array([len(rec["members"]) for rec in records], dtype=np.int64),
        "record_clusters": np.array(
            [",".join(str(int(c)) for c in rec.get("clusters", [])) for rec in records], dtype=str
        ),
        "record_bridge_edges": np.array(
            [int(rec.get("bridge_edges", 0)) for rec in records], dtype=np.int64
        ),
        "record_worst": np.array([float(rec["worst"]) for rec in records], dtype=np.float64),
        "record_median": np.array([float(rec["median"]) for rec in records], dtype=np.float64),
        "record_below_gate": np.array([int(rec["below_gate"]) for rec in records], dtype=np.int64),
        "record_full_span": np.array(
            [bool(rec.get("full_span", False)) for rec in records], dtype=bool
        ),
        "group_id": group_id,
        "group_of": np.array(
            ["" if gid < 0 else str(rec_names[gid]) for gid in group_id], dtype=str
        ),
        "group_worst": np.array(
            [np.nan if g is None else float(g["worst"]) for g in chosen], dtype=np.float64
        ),
        "group_below_gate": np.array(
            [-1 if g is None else int(g["below_gate"]) for g in chosen], dtype=np.int64
        ),
        "verdict": np.asarray(verdict, dtype=str),
    }
    if bridge_min_edges is not None:
        out["bridge_min_edges"] = int(bridge_min_edges)
    return out


def score_program_groups(
    reference: np.ndarray,
    refit_activities,
    groups: list[list[int]],
    bootstrap_matched_r: np.ndarray,
    supported: np.ndarray,
    *,
    mode: str,
    gate: float = 0.9,
    max_below_fraction: float = 0.10,
    bootstrap_axis: str = "features",
    use_gpu: bool = True,
    extra_meta: list[dict] | None = None,
    bridge_min_edges: int | None = None,
) -> dict:
    """Score candidate program groups, assign component verdicts, and pack h5ad-safe arrays."""
    B, r = int(refit_activities.shape[0]), int(reference.shape[1])
    max_below = float(max_below_fraction) * B + 1e-12
    records: list[dict] = []
    chosen: list[dict | None] = [None] * r

    def _passes(rec: dict) -> bool:
        return (not rec["full_span"]) and rec["below_gate"] <= max_below

    if groups:
        rec_spans = group_recovery(reference, refit_activities, groups, gate=gate, use_gpu=use_gpu)
        metas = extra_meta if extra_meta is not None else [{}] * len(rec_spans)
        for span, meta in zip(rec_spans, metas):
            # Under feature bootstraps every refit spans the exact same fixed r-D PCA
            # subspace, so a group spanning all r components recovers min_sv == 1 trivially.
            merged = {
                **span,
                **{k: meta[k] for k in ("clusters", "bridge_edges") if k in meta},
                "full_span": bootstrap_axis == "features" and len(span["members"]) >= r,
            }
            records.append(merged)
            new_key = (_passes(merged), merged["worst"])
            for m in merged["members"]:
                if chosen[m] is None or new_key > (_passes(chosen[m]), chosen[m]["worst"]):
                    chosen[m] = merged

    matched_r = np.asarray(bootstrap_matched_r, dtype=np.float64)
    axis_below = (
        (matched_r < gate).sum(axis=0) if matched_r.ndim == 2 else np.where(matched_r < gate, B, 0)
    )
    verdict = [
        "low support"
        if not supported[k]
        else "axis"
        if axis_below[k] <= max_below
        else "group"
        if (chosen[k] is not None and _passes(chosen[k]))
        else "unresolved"
        for k in range(r)
    ]
    return pack_groups_result(
        mode=mode,
        gate=gate,
        max_below_fraction=max_below_fraction,
        n_runs=B,
        records=records,
        chosen=chosen,
        verdict=verdict,
        bridge_min_edges=bridge_min_edges,
    )


def build_ic_map(
    refit_activities,
    reference: np.ndarray,
    effective_support: np.ndarray,
    bootstrap_matched_r: np.ndarray,
    *,
    n_neighbors: int = 15,
    leiden_resolution: float = 1.0,
    bridge_min_edges: int | None = None,
    fa2_max_iter: int = 200,
    fa2_backend: str = "auto",
    min_support: int = 100,
    group_gate: float = 0.9,
    max_below_fraction: float = 0.10,
    bootstrap_axis: str = "features",
    score_groups: bool = True,
    seed: int = 0,
    use_gpu: bool = True,
) -> tuple[dict, dict | None]:
    """Build the IC kNN / Leiden / FA2 stability map and score connected-component groups.

    Returns ``(ic_map_dict, groups_dict_or_None)`` ready to store under
    ``adata.uns[key]["stability"]``.
    """
    if not hasattr(refit_activities, "shape"):
        refit_activities = np.asarray(refit_activities, dtype=np.float32)
    B, _, r = map(int, refit_activities.shape)
    if B < 2:
        raise ValueError(
            f"build_map=True requires bootstraps >= 2 for cross-run recurrence, got {B}"
        )
    n_nodes = B * r
    min_b = (
        max(2, int(round(0.25 * B)))
        if bridge_min_edges is None
        else max(1, int(bridge_min_edges))
    )
    k_eff = min(max(int(n_neighbors), 1), max(1, B - 1))

    R, run_idx, slot_idx = abs_corr_matrix(refit_activities, use_gpu=use_gpu)
    edges, weights = knn_union_graph(R, n_neighbors=k_eff, run_idx=run_idx)
    membership, modularity, cluster_method = cluster_ic_graph(
        n_nodes, edges, weights, resolution=leiden_resolution, seed=seed
    )
    n_clusters = int(membership.max()) + 1 if n_nodes > 0 else 0
    coords, layout_backend = forceatlas2_layout(
        n_nodes, edges, weights, max_iter=fa2_max_iter, seed=seed, use_gpu=use_gpu, backend=fa2_backend
    )

    counts = np.zeros((r, max(n_clusters, 1)), dtype=np.int64)
    np.add.at(counts, (slot_idx, membership), 1)
    home_cluster = np.argmax(counts, axis=1).astype(np.int64)
    home_fraction = counts[np.arange(r), home_cluster] / max(B, 1)

    ca, cb = membership[edges[:, 0]], membership[edges[:, 1]]
    cross = ca != cb
    ua, ub = np.minimum(ca[cross], cb[cross]), np.maximum(ca[cross], cb[cross])
    uniq_keys, inv = np.unique(ua * np.int64(n_clusters) + ub, return_inverse=True)
    bridges_a = (uniq_keys // np.int64(n_clusters)).astype(np.int64)
    bridges_b = (uniq_keys % np.int64(n_clusters)).astype(np.int64)
    bridges_n = np.bincount(inv).astype(np.int64)
    bridges_mean_r = np.bincount(inv, weights=weights[cross]).astype(np.float64) / bridges_n
    order = np.lexsort((bridges_b, bridges_a, -bridges_n))
    bridges_a, bridges_b = bridges_a[order], bridges_b[order]
    bridges_n, bridges_mean_r = bridges_n[order], bridges_mean_r[order]

    cluster_sizes = np.bincount(membership, minlength=n_clusters).astype(np.int64)
    cluster_n_runs = np.zeros(n_clusters, dtype=np.int64)
    cluster_intra_r = np.full(n_clusters, np.nan, dtype=np.float64)
    cluster_centroids = np.zeros((n_clusters, 2), dtype=np.float64)
    for c in range(n_clusters):
        idx = np.flatnonzero(membership == c)
        cluster_n_runs[c] = int(np.unique(run_idx[idx]).size)
        cluster_centroids[c] = coords[idx].mean(axis=0)
        if idx.size > 1:
            sub = R[np.ix_(idx, idx)]
            cluster_intra_r[c] = float((sub.sum() - idx.size) / (idx.size * (idx.size - 1)))

    ic_map = {
        "n_runs": B,
        "n_comps": r,
        "run": run_idx,
        "slot": slot_idx,
        "cluster": membership,
        "fa2": coords.astype(np.float32),
        "n_clusters": n_clusters,
        "cluster_size": cluster_sizes,
        "cluster_n_runs": cluster_n_runs,
        "cluster_intra_abs_r": cluster_intra_r,
        "cluster_centroid": cluster_centroids.astype(np.float32),
        "home_cluster": home_cluster,
        "home_fraction": home_fraction,
        "bridges_a": bridges_a,
        "bridges_b": bridges_b,
        "bridges_n_edges": bridges_n,
        "bridges_mean_abs_r": bridges_mean_r,
        "modularity": float(modularity),
        "cluster_method": cluster_method,
        "layout_backend": layout_backend,
        "params": {
            "n_neighbors": int(k_eff),
            "leiden_resolution": float(leiden_resolution),
            "bridge_min_edges": int(min_b),
            "fa2_max_iter": int(fa2_max_iter),
            "seed": int(seed),
        },
    }
    if not score_groups:
        return ic_map, None

    supported = np.asarray(effective_support, dtype=np.float64) >= float(min_support)
    cc_groups = connected_component_groups(
        n_clusters, home_cluster, bridges_a, bridges_b, bridges_n,
        supported=supported, bridge_min_edges=min_b,
    )
    groups_res = score_program_groups(
        reference,
        refit_activities,
        [g["members"] for g in cc_groups],
        bootstrap_matched_r,
        supported,
        mode="ic_map",
        gate=group_gate,
        max_below_fraction=max_below_fraction,
        bootstrap_axis=bootstrap_axis,
        use_gpu=use_gpu,
        extra_meta=cc_groups,
        bridge_min_edges=min_b,
    )
    return ic_map, groups_res
