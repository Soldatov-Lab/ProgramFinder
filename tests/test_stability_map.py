"""Tests for bootstrap IC stability maps (feature & cell bootstraps, Leiden, FA2, bridge groups)."""

import matplotlib
matplotlib.use("Agg")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import sparse

import programfinder as pf
from programfinder import _ic_map


def _planted_unimodal(seed=0, n=600, N=500, r=4):
    rng = np.random.default_rng(seed)
    L = np.zeros((n, r))
    for k in range(r):
        cells = rng.choice(n, n // 5, replace=False)
        L[cells, k] = rng.gamma(2.0, 1.0, cells.size)
    F = rng.laplace(size=(N, r)) * (rng.random((N, r)) < 0.18)
    depth = rng.lognormal(3.0, 0.25, n)
    rate = np.exp(np.clip(-3.2 + 0.65 * L @ F.T, -12, 4)) * depth[:, None]
    X = sparse.csr_matrix(rng.poisson(rate).astype(np.float32))
    adata = ad.AnnData(X=X)
    adata.obs_names = [f"cell{i}" for i in range(n)]
    adata.var_names = [f"g{j}" for j in range(N)]
    return adata


def _planted_multiome(seed=7, n=500, n_genes=320, n_peaks=480, r=4):
    rng = np.random.default_rng(seed)
    L = np.zeros((n, r))
    for k in range(r):
        cells = rng.choice(n, n // 4, replace=False)
        L[cells, k] = rng.gamma(2.0, 1.0, cells.size)
    Fr = rng.laplace(size=(n_genes, r)) * (rng.random((n_genes, r)) < 0.20)
    depth_r = rng.lognormal(3.0, 0.2, n)
    rate_r = np.exp(np.clip(-3.2 + 0.6 * L @ Fr.T, -12, 4)) * depth_r[:, None]
    rna = ad.AnnData(X=sparse.csr_matrix(rng.poisson(rate_r).astype(np.float32)))
    rna.obs_names = [f"cell{i}" for i in range(n)]
    rna.var_names = [f"g{j}" for j in range(n_genes)]

    Fa = rng.laplace(size=(n_peaks, r)) * (rng.random((n_peaks, r)) < 0.18)
    depth_a = rng.lognormal(7.5, 0.25, n)
    logits = -2.2 + 0.55 * L @ Fa.T + 0.3 * (np.log(depth_a) - np.log(depth_a).mean())[:, None]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -10, 10)))
    atac = ad.AnnData(X=sparse.csr_matrix((rng.random(probs.shape) < probs).astype(np.float32)))
    atac.obs_names = rna.obs_names.copy()
    atac.var_names = [f"chr1:{j * 2000}-{j * 2000 + 500}" for j in range(n_peaks)]
    atac.obs["n_frags"] = depth_a
    return rna, atac


def test_vectorized_forceatlas2_separates_two_cliques_deterministically():
    # Two dense 10-node cliques with a single weak bridge
    edges = []
    weights = []
    for base in (0, 10):
        for i in range(base, base + 10):
            for j in range(i + 1, base + 10):
                edges.append((i, j))
                weights.append(0.95)
    edges.append((0, 10))
    weights.append(0.05)
    edges = np.asarray(edges, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)

    c1, b1 = _ic_map.forceatlas2_layout(
        20, edges, weights, max_iter=120, seed=42, use_gpu=False, backend="vectorized"
    )
    c2, b2 = _ic_map.forceatlas2_layout(
        20, edges, weights, max_iter=120, seed=42, use_gpu=False, backend="vectorized"
    )
    assert b1 == b2 == "numpy_fa2"
    assert c1.shape == (20, 2)
    assert np.all(np.isfinite(c1))
    np.testing.assert_array_equal(c1, c2)

    # Inter-clique centroid distance should far exceed intra-clique spread
    mu0, mu1 = c1[:10].mean(0), c1[10:].mean(0)
    inter = float(np.linalg.norm(mu0 - mu1))
    intra = float(
        0.5 * (np.linalg.norm(c1[:10] - mu0, axis=1).mean() + np.linalg.norm(c1[10:] - mu1, axis=1).mean())
    )
    assert inter > 2.5 * intra


def test_ic_map_recovers_single_axes_and_rotating_subspace_group():
    # Synthetic refits: 3 crisp axes + 2 components rotating randomly inside a 2-D plane
    rng = np.random.default_rng(1)
    B, n_cells, r = 16, 400, 5
    base = rng.standard_normal((n_cells, r))
    base, _ = np.linalg.qr(base)
    base *= np.sqrt(n_cells)

    refits = np.empty((B, n_cells, r), dtype=np.float32)
    for b in range(B):
        noise = rng.normal(0.0, 0.05, size=(n_cells, 3))
        refits[b, :, :3] = base[:, :3] + noise
        # Random orthogonal rotation in the (3, 4) plane
        theta = rng.uniform(0.0, 2.0 * np.pi)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        refits[b, :, 3:] = base[:, 3:] @ rot + rng.normal(0.0, 0.04, size=(n_cells, 2))

    # Per-slot worst |r| vs reference
    worst = np.min(
        [
            [abs(np.corrcoef(base[:, k], refits[b, :, k])[0, 1]) for k in range(r)]
            for b in range(B)
        ],
        axis=0,
    )
    support = np.full(r, 300.0)
    ic_map, groups = _ic_map.build_ic_map(
        refits,
        base,
        support,
        worst,
        n_neighbors=10,
        leiden_resolution=1.0,
        bridge_min_edges=2,
        fa2_max_iter=80,
        min_support=50,
        group_gate=0.9,
        seed=0,
        use_gpu=False,
    )
    assert ic_map["fa2"].shape == (B * r, 2)
    assert ic_map["layout_backend"] == "numpy_fa2"
    assert ic_map["cluster_method"] in ("leiden", "modularity_fallback")
    assert list(groups["verdict"][:3]) == ["axis", "axis", "axis"]
    assert list(groups["verdict"][3:]) == ["group", "group"]
    assert any(rec["members"] == [3, 4] and rec["worst"] > 0.95 for rec in groups["records"])


def test_greedy_modularity_fallback_splits_two_cliques():
    edges = [(i, j) for base in (0, 8) for i in range(base, base + 8) for j in range(i + 1, base + 8)]
    weights = np.ones(len(edges), dtype=np.float64)
    memb, mod = _ic_map._greedy_modularity_fallback(16, np.asarray(edges, dtype=np.int64), weights)
    assert mod > 0.4
    assert len(np.unique(memb[:8])) == 1
    assert len(np.unique(memb[8:])) == 1
    assert memb[0] != memb[8]


def test_unimodal_feature_and_cell_bootstrap_end_to_end():
    adata = _planted_unimodal()
    pf.pp.residual_null(adata, model="nb", depth_bins=8, device="cpu")
    pf.tl.pca(adata, n_comps=4, device="cpu", probe_blocks=0, n_power=6)
    pf.tl.gica(adata, n_comps=4, contrast="jade", device="cpu")

    # Legacy dependence API removed
    assert not hasattr(pf.tl, "gica_dependence")
    with pytest.raises(ValueError, match="no longer supported"):
        pf.tl.gica_stability(adata, bootstraps=2, groups="partners", device="cpu")

    # Feature bootstrap + built-in IC map
    pf.tl.gica_stability(
        adata,
        schedules=(1, 2),
        bootstraps=6,
        bootstrap_axis="features",
        fa2_max_iter=40,
        min_support=20,
        device="cpu",
    )
    stab = adata.uns["pf_gica"]["stability"]
    assert stab["bootstrap"]["axis"] == "features"
    assert stab["ic_map"]["fa2"].shape == (24, 2)
    tbl = pf.get.stability_table(adata)
    assert {"bootstrap_worst_abs_r", "bootstrap_median_abs_r", "ic_cluster", "verdict"} <= set(
        tbl.columns
    )
    assert "top_partner" not in tbl.columns
    gtbl = pf.get.stability_groups(adata)
    assert {"group", "n_members", "clusters", "bridge_edges", "worst_min_cancorr", "passes_gate"} <= set(
        gtbl.columns
    )

    # Plotting helper works in verdict and cluster modes
    fig1 = pf.pl.stability_map(adata, color_by="verdict", labels={0: "Prog0"})
    fig2 = pf.pl.stability_map(adata, color_by="cluster", show_bridges=True)
    plt.close(fig1)
    plt.close(fig2)

    # Cell bootstrap + built-in IC map (including an ultra-rare gene that goes all-zero in some draws)
    X_lil = adata.X.tolil()
    X_lil[:, -1] = 0.0
    X_lil[0, -1] = 1.0
    X_lil[1, -1] = 1.0
    adata.X = X_lil.tocsr()
    pf.pp.residual_null(adata, model="nb", depth_bins=8, device="cpu")
    pf.tl.pca(adata, n_comps=4, device="cpu", probe_blocks=0, n_power=6)
    pf.tl.gica(adata, n_comps=4, contrast="jade", device="cpu")

    pf.tl.gica_stability(
        adata,
        schedules=(),
        bootstraps=4,
        bootstrap_axis="cells",
        fa2_max_iter=40,
        min_support=20,
        device="cpu",
    )
    stab_cells = adata.uns["pf_gica"]["stability"]
    assert stab_cells["bootstrap"]["axis"] == "cells"
    assert stab_cells["ic_map"]["fa2"].shape == (16, 2)
    assert stab_cells["bootstrap"]["worst_abs_r"].shape == (4,)
    assert np.all(np.isfinite(stab_cells["bootstrap"]["worst_abs_r"]))


def test_multiome_feature_and_cell_bootstrap():
    rna, atac = _planted_multiome()
    pf.pp.residual_null(rna, model="nb", depth_bins=8, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="n_frags", depth_bins=8, device="cpu")
    joint = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=4, w=0.5, n_power=6, n_noise=2, device="cpu"
    )
    pf.tl.gica(
        joint, use_key="pf_joint_pca", n_comps=4, contrast="jade", modality_weights="balanced", device="cpu"
    )

    # Feature bootstrap (stratified per modality)
    pf.tl.gica_stability(
        joint,
        schedules=(),
        bootstraps=4,
        bootstrap_axis="features",
        fa2_max_iter=30,
        min_support=20,
        device="cpu",
    )
    assert joint.uns["pf_gica"]["stability"]["ic_map"]["fa2"].shape == (16, 2)

    # Cell bootstrap requires adatas=
    with pytest.raises(ValueError, match="adatas="):
        pf.tl.gica_stability(joint, schedules=(), bootstraps=2, bootstrap_axis="cells", device="cpu")

    pf.tl.gica_stability(
        joint,
        adatas={"rna": rna, "atac": atac},
        schedules=(),
        bootstraps=3,
        bootstrap_axis="cells",
        fa2_max_iter=30,
        min_support=20,
        device="cpu",
    )
    assert joint.uns["pf_gica"]["stability"]["bootstrap"]["axis"] == "cells"
    assert joint.uns["pf_gica"]["stability"]["ic_map"]["fa2"].shape == (12, 2)
