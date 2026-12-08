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
from collections import deque

import numpy as np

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
]


def abs_corr_matrix(refit_activities, *, use_gpu: bool = True, cell_chunk: int = 32768):
    """Pairwise ``|Pearson r|`` between all ``B * r`` refit IC activity vectors.

    Accumulates means, norms, and the ``(B*r, B*r)`` Gram matrix over cell
    chunks so memmapped ``(B, n_cells, r)`` arrays are never materialized whole
    in host RAM or GPU VRAM. Node index ``b * r + k`` corresponds to bootstrap
    ``b`` and reference slot ``k``. Returns ``(R, run_idx, slot_idx)`` on host.
    """
    shape = getattr(refit_activities, "shape", None)
    if shape is None:
        refit_activities = np.asarray(refit_activities, dtype=np.float32)
        shape = refit_activities.shape
    if len(shape) != 3 or shape[0] == 0 or shape[1] == 0 or shape[2] == 0:
        raise ValueError(
            f"refit_activities must have shape (B, n_cells, r) with B, n_cells, r > 0, got {shape}"
        )
    B, n_cells, r = int(shape[0]), int(shape[1]), int(shape[2])
    n_nodes = B * r
    chunk = max(1, min(int(cell_chunk), n_cells))
    xp, _ = array_module(use_gpu)

    # Pass 1: exact per-node means over cell chunks (float64 accumulators)
    sums = np.zeros(n_nodes, dtype=np.float64)
    for start in range(0, n_cells, chunk):
        end = min(start + chunk, n_cells)
        # (B, chunk_len, r) -> (chunk_len, B*r)
        blk = np.asarray(refit_activities[:, start:end, :], dtype=np.float32)
        flat = blk.transpose(1, 0, 2).reshape(end - start, n_nodes)
        sums += flat.sum(axis=0, dtype=np.float64)
    means = (sums / n_cells).astype(np.float32)

    # Pass 2: accumulate centred Gram matrix X_c^T X_c in a single pass per chunk
    means_xp = xp.asarray(means, dtype=xp.float32)[None, :]
    gram = xp.zeros((n_nodes, n_nodes), dtype=xp.float64)
    for start in range(0, n_cells, chunk):
        end = min(start + chunk, n_cells)
        blk = np.asarray(refit_activities[:, start:end, :], dtype=np.float32)
        flat = blk.transpose(1, 0, 2).reshape(end - start, n_nodes)
        Xc = xp.asarray(flat, dtype=xp.float32) - means_xp
        gram += (Xc.T @ Xc).astype(xp.float64)
        del Xc

    G = np.asarray(to_host(gram, xp), dtype=np.float64)
    norms = np.sqrt(np.maximum(np.diag(G), 0.0))
    denom = np.maximum(np.outer(norms, norms), 1e-300)
    R = np.clip(np.abs(G) / denom, 0.0, 1.0)
    np.fill_diagonal(R, 1.0)
    run_idx = np.repeat(np.arange(B, dtype=np.int64), r)
    slot_idx = np.tile(np.arange(r, dtype=np.int64), B)
    return R, run_idx, slot_idx


def knn_union_graph(R: np.ndarray, *, n_neighbors: int = 15, run_idx: np.ndarray | None = None):
    """Undirected union ``k``-NN graph (``u < v``) weighted by ``|r|``.

    When ``run_idx`` is provided, same-run ICs are masked out so neighbor edges
    capture strictly cross-run recurrence.
    """
    R = np.asarray(R, dtype=np.float64)
    n = R.shape[0]
    if n < 2:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float64)
    A = R.copy()
    if run_idx is not None:
        ridx = np.asarray(run_idx, dtype=np.int64)
        same_run = ridx[:, None] == ridx[None, :]
        A[same_run] = -np.inf
        valid_per_row = int((~same_run).sum(axis=1).min())
        if valid_per_row <= 0:
            return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float64)
        k = min(max(int(n_neighbors), 1), valid_per_row)
    else:
        np.fill_diagonal(A, -np.inf)
        k = min(max(int(n_neighbors), 1), n - 1)

    part = np.argpartition(-A, kth=k - 1, axis=1)[:, :k]
    src = np.repeat(np.arange(n, dtype=np.int64), k)
    dst = part.ravel().astype(np.int64)
    u = np.minimum(src, dst)
    v = np.maximum(src, dst)
    keys = u * np.int64(n) + v
    uniq = np.unique(keys)
    eu = uniq // np.int64(n)
    ev = uniq % np.int64(n)
    edges = np.stack([eu, ev], axis=1)
    weights = np.maximum(R[eu, ev], 1e-12)
    return edges, weights


def _relabel_by_size(membership: np.ndarray) -> np.ndarray:
    """Number clusters ``0 .. C-1`` by decreasing size (ties: lowest node index first)."""
    _, inv = np.unique(membership, return_inverse=True)
    sizes = np.bincount(inv)
    first = np.array([int(np.flatnonzero(inv == c)[0]) for c in range(len(sizes))], dtype=np.int64)
    order = np.lexsort((first, -sizes))
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order), dtype=np.int64)
    return remap[inv]


def _greedy_modularity_fallback(
    n_nodes: int, edges: np.ndarray, weights: np.ndarray, *, resolution: float = 1.0
) -> tuple[np.ndarray, float]:
    """Deterministic greedy RB-modularity partitioning on sparse adjacency lists."""
    if edges.shape[0] == 0:
        return np.arange(n_nodes, dtype=np.int64), 0.0
    m2 = float(2.0 * weights.sum())
    if m2 <= 0.0:
        return np.arange(n_nodes, dtype=np.int64), 0.0

    # Sparse adjacency lists (O(|E|) memory and per-pass work)
    nbr_lists: list[list[int]] = [[] for _ in range(n_nodes)]
    w_lists: list[list[float]] = [[] for _ in range(n_nodes)]
    deg = np.zeros(n_nodes, dtype=np.float64)
    for (u, v), w in zip(edges, weights):
        iu, iv, fw = int(u), int(v), float(w)
        nbr_lists[iu].append(iv)
        w_lists[iu].append(fw)
        nbr_lists[iv].append(iu)
        w_lists[iv].append(fw)
        deg[iu] += fw
        deg[iv] += fw

    nbr_arr = [np.asarray(nl, dtype=np.int64) for nl in nbr_lists]
    w_arr = [np.asarray(wl, dtype=np.float64) for wl in w_lists]

    memb = np.arange(n_nodes, dtype=np.int64)
    comm_deg = deg.copy()

    for _ in range(50):
        moved = False
        for i in range(n_nodes):
            nbrs = nbr_arr[i]
            if nbrs.size == 0:
                continue
            ci = int(memb[i])
            ki = float(deg[i])
            nbr_comms = memb[nbrs]
            uniq_c, inv = np.unique(nbr_comms, return_inverse=True)
            w_to_c = np.bincount(inv, weights=w_arr[i])

            cur_pos = np.flatnonzero(uniq_c == ci)
            w_cur = float(w_to_c[cur_pos[0]]) if cur_pos.size else 0.0
            k_cur_without_i = float(comm_deg[ci]) - ki

            k_target = np.where(uniq_c == ci, k_cur_without_i, comm_deg[uniq_c])
            delta = (w_to_c - w_cur) - resolution * ki * (k_target - k_cur_without_i) / m2
            best_pos = int(np.argmax(delta))
            if delta[best_pos] > 1e-12:
                best_c = int(uniq_c[best_pos])
                if best_c != ci:
                    comm_deg[ci] -= ki
                    comm_deg[best_c] += ki
                    memb[i] = best_c
                    moved = True
        if not moved:
            break

    memb = _relabel_by_size(memb)
    same = memb[edges[:, 0]] == memb[edges[:, 1]]
    in_w = float(weights[same].sum())
    c_deg = np.bincount(memb, weights=deg)
    mod = float((2.0 * in_w) / m2 - resolution * np.sum((c_deg / m2) ** 2))
    return memb, mod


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


def _vectorized_forceatlas2(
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
    use_gpu: bool = False,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, str]:
    """Fully vectorized ForceAtlas2 (Jacomy et al. 2014) in NumPy or CuPy.

    Computes exact chunked pairwise repulsion, vectorized edge attraction,
    central gravity, and per-node swinging / traction adaptive step sizing
    without any per-node or per-edge Python loops.
    """
    if n_nodes == 0:
        return np.empty((0, 2), dtype=np.float64), "numpy_fa2"
    if n_nodes == 1:
        return np.zeros((1, 2), dtype=np.float64), "numpy_fa2"

    xp, on_gpu = array_module(use_gpu)
    backend_name = "cupy_fa2" if on_gpu else "numpy_fa2"

    rng = np.random.default_rng(int(seed))
    scale_init = max(1.0, float(np.sqrt(n_nodes)))
    pos = xp.asarray(rng.normal(0.0, scale_init, size=(n_nodes, 2)), dtype=xp.float64)

    deg = np.zeros(n_nodes, dtype=np.float64)
    if edges.shape[0] > 0:
        np.add.at(deg, edges[:, 0], 1.0)
        np.add.at(deg, edges[:, 1], 1.0)
    mass = xp.asarray(deg + 1.0, dtype=xp.float64)

    has_edges = edges.shape[0] > 0
    if has_edges:
        u = xp.asarray(edges[:, 0], dtype=xp.int64)
        v = xp.asarray(edges[:, 1], dtype=xp.int64)
        w = xp.asarray(weights, dtype=xp.float64)

    fx_prev = xp.zeros(n_nodes, dtype=xp.float64)
    fy_prev = xp.zeros(n_nodes, dtype=xp.float64)

    speed = 1.0
    speed_efficiency = 1.0
    jt = float(jitter_tolerance)
    kr = float(scaling_ratio)
    g_coeff = float(gravity)
    chunk = max(1, min(int(chunk_size), n_nodes))

    for _ in range(int(max_iter)):
        fx = xp.zeros(n_nodes, dtype=xp.float64)
        fy = xp.zeros(n_nodes, dtype=xp.float64)

        # 1. Exact pairwise repulsion (chunked over rows to bound peak memory)
        x_all = pos[:, 0]
        y_all = pos[:, 1]
        for start in range(0, n_nodes, chunk):
            end = min(start + chunk, n_nodes)
            dx = x_all[start:end, None] - x_all[None, :]
            dy = y_all[start:end, None] - y_all[None, :]
            dist2 = dx * dx + dy * dy
            m_prod = mass[start:end, None] * mass[None, :]
            blk_idx = xp.arange(end - start)
            dist2[blk_idx, blk_idx + start] = 1.0
            m_prod[blk_idx, blk_idx + start] = 0.0
            inv_d2 = kr * m_prod / xp.maximum(dist2, 1e-6)
            fx[start:end] = (inv_d2 * dx).sum(axis=1)
            fy[start:end] = (inv_d2 * dy).sum(axis=1)

        # 2. Vectorized edge attraction (xp.add.at works on both NumPy and CuPy 14+)
        if has_edges:
            edx = x_all[u] - x_all[v]
            edy = y_all[u] - y_all[v]
            if lin_log:
                dist = xp.sqrt(xp.maximum(edx * edx + edy * edy, 1e-12))
                att = w * xp.log1p(dist) / dist
            else:
                att = w
            afx = att * edx
            afy = att * edy
            xp.add.at(fx, u, -afx)
            xp.add.at(fy, u, -afy)
            xp.add.at(fx, v, afx)
            xp.add.at(fy, v, afy)

        # 3. Central gravity
        if g_coeff > 0.0:
            if strong_gravity:
                fx -= g_coeff * mass * x_all
                fy -= g_coeff * mass * y_all
            else:
                r = xp.hypot(x_all, y_all)
                inv_r = xp.where(r > 1e-12, g_coeff * mass / xp.maximum(r, 1e-12), 0.0)
                fx -= inv_r * x_all
                fy -= inv_r * y_all

        # 4. Adaptive global speed & per-node swinging/traction damping
        swing = xp.hypot(fx - fx_prev, fy - fy_prev)
        tract = 0.5 * xp.hypot(fx + fx_prev, fy + fy_prev)
        total_swing = float(to_host((mass * swing).sum(), xp))
        total_tract = float(to_host((mass * tract).sum(), xp))

        target_jt = jt * max(0.05, min(1.0, np.sqrt(total_tract) / max(n_nodes, 1)))
        min_jt = 0.05
        if total_swing > 1e-12:
            if total_swing > target_jt * total_tract:
                speed_efficiency *= 0.7
            elif speed_efficiency < 10.0:
                speed_efficiency *= 1.3
            speed_efficiency = float(np.clip(speed_efficiency, min_jt, 10.0))
            target_speed = speed_efficiency * target_jt * total_tract / total_swing
            speed = float(min(target_speed, 1.5 * speed))
        else:
            speed = float(min(1.5 * speed, 10.0))

        node_speed = speed / (1.0 + speed * xp.sqrt(xp.maximum(swing, 0.0)))
        step_x = fx * node_speed
        step_y = fy * node_speed
        step_norm = xp.hypot(step_x, step_y)
        max_step = max(10.0, 2.0 * scale_init)
        clip_scale = xp.where(step_norm > max_step, max_step / xp.maximum(step_norm, 1e-12), 1.0)
        pos[:, 0] += step_x * clip_scale
        pos[:, 1] += step_y * clip_scale

        fx_prev = fx
        fy_prev = fy

    coords = np.asarray(to_host(pos, xp), dtype=np.float64)
    coords -= coords.mean(axis=0, keepdims=True)
    return coords, backend_name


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
    if n_nodes == 0:
        return np.empty((0, 2), dtype=np.float64), "numpy_fa2"
    if n_nodes == 1:
        return np.zeros((1, 2), dtype=np.float64), "numpy_fa2"

    # Only dispatch to cuGraph when every vertex has an incident edge (edgelist
    # graphs omit isolated vertices) and a CUDA GPU is actually available.
    has_isolated = edges.shape[0] == 0 or np.unique(edges).size < n_nodes
    if backend == "cugraph" and has_isolated:
        raise ValueError(
            "backend='cugraph' cannot lay out graphs with isolated vertices; "
            "use backend='auto' or 'vectorized'"
        )
    try_cugraph = (
        not has_isolated
        and use_gpu
        and (backend == "cugraph" or (backend == "auto" and gpu_available()))
    )
    if try_cugraph:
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

    return _vectorized_forceatlas2(
        n_nodes,
        edges,
        weights,
        max_iter=max_iter,
        scaling_ratio=scaling_ratio,
        gravity=gravity,
        strong_gravity=strong_gravity,
        lin_log=lin_log,
        jitter_tolerance=jitter_tolerance,
        seed=seed,
        use_gpu=use_gpu,
    )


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
    adj: dict[int, list[tuple[int, int]]] = {c: [] for c in range(int(n_clusters))}
    for a, b, cnt in zip(bridges_a, bridges_b, bridges_n):
        if int(cnt) >= int(bridge_min_edges):
            ia, ib, ic = int(a), int(b), int(cnt)
            adj[ia].append((ib, ic))
            adj[ib].append((ia, ic))

    cluster_programs: dict[int, list[int]] = {c: [] for c in range(int(n_clusters))}
    for k, c in enumerate(home_cluster):
        if supported[k]:
            cluster_programs[int(c)].append(int(k))

    visited: set[int] = set()
    groups: list[dict] = []
    for start in range(int(n_clusters)):
        if start in visited:
            continue
        comp: list[int] = []
        q = deque([start])
        visited.add(start)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt, _ in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        comp_set = set(comp)
        members = sorted({p for c in comp for p in cluster_programs[c]})
        if len(members) >= 2:
            bridge_edges = int(
                sum(
                    int(cnt)
                    for a, b, cnt in zip(bridges_a, bridges_b, bridges_n)
                    if int(cnt) >= int(bridge_min_edges)
                    and int(a) in comp_set
                    and int(b) in comp_set
                )
            )
            groups.append(
                {
                    "members": members,
                    "clusters": sorted(comp),
                    "bridge_edges": bridge_edges,
                }
            )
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
    rec_group = np.array(
        ["+".join(f"c{int(m)}" for m in rec["members"]) for rec in records], dtype=str
    )
    rec_n_members = np.array([len(rec["members"]) for rec in records], dtype=np.int64)
    rec_clusters = np.array(
        [",".join(str(int(c)) for c in rec.get("clusters", [])) for rec in records], dtype=str
    )
    rec_bridges = np.array([int(rec.get("bridge_edges", 0)) for rec in records], dtype=np.int64)
    rec_worst = np.array([float(rec["worst"]) for rec in records], dtype=np.float64)
    rec_median = np.array([float(rec["median"]) for rec in records], dtype=np.float64)
    rec_below = np.array([int(rec["below_gate"]) for rec in records], dtype=np.int64)
    rec_full_span = np.array(
        [bool(rec.get("full_span", False)) for rec in records], dtype=bool
    )

    rec_id_map = {id(rec): idx for idx, rec in enumerate(records)}
    group_id = np.array(
        [-1 if g is None else rec_id_map[id(g)] for g in chosen], dtype=np.int64
    )
    group_of = np.array(
        ["" if g is None else "+".join(f"c{int(m)}" for m in g["members"]) for g in chosen],
        dtype=str,
    )
    group_worst = np.array(
        [np.nan if g is None else float(g["worst"]) for g in chosen], dtype=np.float64
    )
    group_below = np.array(
        [-1 if g is None else int(g["below_gate"]) for g in chosen], dtype=np.int64
    )

    out = {
        "mode": str(mode),
        "gate": float(gate),
        "max_below_fraction": float(max_below_fraction),
        "n_runs": int(n_runs),
        "record_group": rec_group,
        "record_n_members": rec_n_members,
        "record_clusters": rec_clusters,
        "record_bridge_edges": rec_bridges,
        "record_worst": rec_worst,
        "record_median": rec_median,
        "record_below_gate": rec_below,
        "record_full_span": rec_full_span,
        "group_id": group_id,
        "group_of": group_of,
        "group_worst": group_worst,
        "group_below_gate": group_below,
        "verdict": np.asarray(verdict, dtype=str),
    }
    if bridge_min_edges is not None:
        out["bridge_min_edges"] = int(bridge_min_edges)
    return out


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
    shape = getattr(refit_activities, "shape", None)
    if shape is None:
        refit_activities = np.asarray(refit_activities, dtype=np.float32)
        shape = refit_activities.shape
    B, _, r = int(shape[0]), int(shape[1]), int(shape[2])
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
        n_nodes,
        edges,
        weights,
        max_iter=fa2_max_iter,
        seed=seed,
        use_gpu=use_gpu,
        backend=fa2_backend,
    )

    home_cluster = np.zeros(r, dtype=np.int64)
    home_fraction = np.zeros(r, dtype=np.float64)
    for k in range(r):
        cm = membership[slot_idx == k]
        counts = np.bincount(cm, minlength=n_clusters)
        best = int(np.argmax(counts))
        home_cluster[k] = best
        home_fraction[k] = float(counts[best]) / max(len(cm), 1)

    if edges.shape[0] > 0:
        ca = membership[edges[:, 0]]
        cb = membership[edges[:, 1]]
        cross = ca != cb
        if np.any(cross):
            ua = np.minimum(ca[cross], cb[cross])
            ub = np.maximum(ca[cross], cb[cross])
            cw = weights[cross]
            pair_keys = ua * np.int64(n_clusters) + ub
            uniq_keys, inv = np.unique(pair_keys, return_inverse=True)
            bridges_a = (uniq_keys // np.int64(n_clusters)).astype(np.int64)
            bridges_b = (uniq_keys % np.int64(n_clusters)).astype(np.int64)
            bridges_n = np.bincount(inv).astype(np.int64)
            bridges_mean_r = np.bincount(inv, weights=cw) / np.maximum(bridges_n, 1)
            order = np.lexsort((bridges_b, bridges_a, -bridges_n))
            bridges_a = bridges_a[order]
            bridges_b = bridges_b[order]
            bridges_n = bridges_n[order]
            bridges_mean_r = bridges_mean_r[order]
        else:
            bridges_a = np.empty(0, dtype=np.int64)
            bridges_b = np.empty(0, dtype=np.int64)
            bridges_n = np.empty(0, dtype=np.int64)
            bridges_mean_r = np.empty(0, dtype=np.float64)
    else:
        bridges_a = np.empty(0, dtype=np.int64)
        bridges_b = np.empty(0, dtype=np.int64)
        bridges_n = np.empty(0, dtype=np.int64)
        bridges_mean_r = np.empty(0, dtype=np.float64)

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
        "n_runs": int(B),
        "n_comps": int(r),
        "run": run_idx,
        "slot": slot_idx,
        "cluster": membership,
        "fa2": coords.astype(np.float32),
        "n_clusters": int(n_clusters),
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
        n_clusters,
        home_cluster,
        bridges_a,
        bridges_b,
        bridges_n,
        supported=supported,
        bridge_min_edges=min_b,
    )

    max_below = float(max_below_fraction) * B + 1e-12
    records: list[dict] = []
    chosen: list[dict | None] = [None] * r
    if cc_groups:
        rec_spans = group_recovery(
            reference,
            refit_activities,
            [g["members"] for g in cc_groups],
            gate=group_gate,
            use_gpu=use_gpu,
        )
        for cc, span in zip(cc_groups, rec_spans):
            # Under feature bootstraps every refit spans the exact same fixed r-D PCA
            # subspace, so a group spanning all r components recovers min_sv == 1 trivially.
            is_full_span = bootstrap_axis == "features" and len(span["members"]) >= r
            merged = {
                **span,
                "clusters": cc["clusters"],
                "bridge_edges": cc["bridge_edges"],
                "full_span": is_full_span,
            }
            records.append(merged)
            for m in merged["members"]:
                cur = chosen[m]
                if cur is None:
                    chosen[m] = merged
                else:
                    cur_pass = (not cur["full_span"]) and cur["below_gate"] <= max_below
                    new_pass = (not merged["full_span"]) and merged["below_gate"] <= max_below
                    if (new_pass and not cur_pass) or (
                        new_pass == cur_pass and merged["worst"] > cur["worst"]
                    ):
                        chosen[m] = merged

    matched_r = np.asarray(bootstrap_matched_r, dtype=np.float64)
    if matched_r.ndim == 2:
        axis_below = (matched_r < group_gate).sum(axis=0)
    else:
        axis_below = np.where(matched_r < group_gate, B, 0)

    verdict: list[str] = []
    for k in range(r):
        if not supported[k]:
            verdict.append("low support")
        elif axis_below[k] <= max_below:
            verdict.append("axis")
        elif (
            chosen[k] is not None
            and not chosen[k]["full_span"]
            and chosen[k]["below_gate"] <= max_below
        ):
            verdict.append("group")
        else:
            verdict.append("unresolved")

    groups_res = pack_groups_result(
        mode="ic_map",
        gate=group_gate,
        max_below_fraction=max_below_fraction,
        n_runs=B,
        records=records,
        chosen=chosen,
        verdict=verdict,
        bridge_min_edges=min_b,
    )
    return ic_map, groups_res
