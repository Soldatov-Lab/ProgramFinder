"""Tests for bootstrap IC stability maps (feature & cell bootstraps, Leiden, FA2, bridge groups)."""

import matplotlib
matplotlib.use("Agg")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import sparse

import programfinder as pf
from programfinder import _ic_map, _stability
from programfinder._backend import gpu_available

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="no CUDA device")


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

    mu0, mu1 = c1[:10].mean(0), c1[10:].mean(0)
    inter = float(np.linalg.norm(mu0 - mu1))
    intra = float(
        0.5 * (np.linalg.norm(c1[:10] - mu0, axis=1).mean() + np.linalg.norm(c1[10:] - mu1, axis=1).mean())
    )
    assert inter > 2.5 * intra

    # Edge cases: empty / 1-node / isolated vertices
    c0, _ = _ic_map.forceatlas2_layout(0, np.empty((0, 2), np.int64), np.empty(0), use_gpu=False)
    assert c0.shape == (0, 2)
    c_one, _ = _ic_map.forceatlas2_layout(1, np.empty((0, 2), np.int64), np.empty(0), use_gpu=False)
    assert c_one.shape == (1, 2)
    c_iso, _ = _ic_map.forceatlas2_layout(4, np.empty((0, 2), np.int64), np.empty(0), max_iter=10, use_gpu=False)
    assert c_iso.shape == (4, 2) and np.all(np.isfinite(c_iso))


@requires_gpu
def test_cupy_vectorized_forceatlas2_matches_cpu_and_labels_backend():
    edges = np.asarray(
        [(i, j) for base in (0, 8) for i in range(base, base + 8) for j in range(i + 1, base + 8)]
        + [(0, 8)],
        dtype=np.int64,
    )
    weights = np.full(len(edges), 0.9, dtype=np.float64)
    weights[-1] = 0.05

    c_cpu, b_cpu = _ic_map.forceatlas2_layout(
        16, edges, weights, max_iter=60, seed=7, use_gpu=False, backend="vectorized"
    )
    c_gpu, b_gpu = _ic_map.forceatlas2_layout(
        16, edges, weights, max_iter=60, seed=7, use_gpu=True, backend="vectorized"
    )
    assert b_cpu == "numpy_fa2"
    assert b_gpu == "cupy_fa2"
    np.testing.assert_allclose(c_gpu, c_cpu, atol=1e-6, rtol=1e-5)


def test_knn_union_graph_masks_same_run_edges():
    R = np.ones((8, 8), dtype=np.float64)
    run_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    edges, _ = _ic_map.knn_union_graph(R, n_neighbors=3, run_idx=run_idx)
    assert edges.shape[0] > 0
    assert np.all(run_idx[edges[:, 0]] != run_idx[edges[:, 1]])

    # Chunked abs_corr_matrix matches single-chunk exact correlations
    rng = np.random.default_rng(11)
    refits = rng.standard_normal((5, 200, 3)).astype(np.float32)
    R_full, _, _ = _ic_map.abs_corr_matrix(refits, use_gpu=False, cell_chunk=500)
    R_chunked, _, _ = _ic_map.abs_corr_matrix(refits, use_gpu=False, cell_chunk=37)
    np.testing.assert_allclose(R_chunked, R_full, atol=1e-6)

    # cugraph backend refuses CPU mode explicitly
    with pytest.raises(ValueError, match="use_gpu=True"):
        _ic_map.forceatlas2_layout(4, np.array([[0, 1]], dtype=np.int64), np.array([1.0]), use_gpu=False, backend="cugraph")


def test_ic_map_recovers_axes_rotating_group_and_outlier_tolerance():
    rng = np.random.default_rng(1)
    B, n_cells, r = 16, 400, 5
    base, _ = np.linalg.qr(rng.standard_normal((n_cells, r)))
    base *= np.sqrt(n_cells)

    refits = np.empty((B, n_cells, r), dtype=np.float32)
    for b in range(B):
        refits[b, :, :3] = base[:, :3] + rng.normal(0.0, 0.05, size=(n_cells, 3))
        theta = rng.uniform(0.0, 2.0 * np.pi)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        refits[b, :, 3:] = base[:, 3:] @ rot + rng.normal(0.0, 0.04, size=(n_cells, 2))

    # Full 2-D matched_abs_r matrix (with one outlier dip on slot 0 to test max_below_fraction=0.10)
    matched_r = np.array(
        [
            [abs(np.corrcoef(base[:, k], refits[b, :, k])[0, 1]) for k in range(r)]
            for b in range(B)
        ],
        dtype=np.float64,
    )
    matched_r[0, 0] = 0.80  # 1/16 = 6.25% <= 10% -> still passes as "axis"
    support = np.array([300.0, 300.0, 20.0, 300.0, 300.0])  # slot 2 is low support
    ic_map, groups = _ic_map.build_ic_map(
        refits,
        base,
        support,
        matched_r,
        n_neighbors=10,
        leiden_resolution=1.0,
        bridge_min_edges=2,
        fa2_max_iter=80,
        min_support=50,
        group_gate=0.9,
        max_below_fraction=0.10,
        seed=0,
        use_gpu=False,
    )
    assert ic_map["fa2"].shape == (B * r, 2)
    assert ic_map["layout_backend"] == "numpy_fa2"
    assert ic_map["cluster_method"] in ("leiden", "modularity_fallback")
    assert list(groups["verdict"]) == ["axis", "axis", "low support", "group", "group"]
    assert "c3+c4" in list(groups["record_group"])
    idx = list(groups["record_group"]).index("c3+c4")
    assert groups["record_worst"][idx] > 0.95
    assert not groups["record_full_span"][idx]


def test_full_span_feature_bootstrap_group_flagged_not_awarded_group_verdict():
    rng = np.random.default_rng(2)
    B, n_cells, r = 10, 300, 3
    base, _ = np.linalg.qr(rng.standard_normal((n_cells, r)))
    base *= np.sqrt(n_cells)
    # Every draw applies a random 3x3 orthogonal rotation of the entire fixed 3-D span
    refits = np.empty((B, n_cells, r), dtype=np.float32)
    for b in range(B):
        Q, _ = np.linalg.qr(rng.standard_normal((r, r)))
        refits[b] = (base @ Q).astype(np.float32)
    matched_r = np.full((B, r), 0.5, dtype=np.float64)
    _, groups = _ic_map.build_ic_map(
        refits,
        base,
        np.full(r, 250.0),
        matched_r,
        n_neighbors=8,
        bridge_min_edges=1,
        fa2_max_iter=30,
        min_support=50,
        group_gate=0.9,
        bootstrap_axis="features",
        seed=0,
        use_gpu=False,
    )
    # Even if all 3 components form one connected component spanning the entire r=3 space,
    # it must be flagged full_span=True and not awarded "group".
    assert all(v == "unresolved" for v in groups["verdict"])
    if len(groups["record_full_span"]) > 0:
        assert groups["record_full_span"].all()


def test_greedy_modularity_fallback_splits_two_cliques():
    edges = [(i, j) for base in (0, 8) for i in range(base, base + 8) for j in range(i + 1, base + 8)]
    weights = np.ones(len(edges), dtype=np.float64)
    memb, mod = _ic_map._greedy_modularity_fallback(16, np.asarray(edges, dtype=np.int64), weights)
    assert mod > 0.4
    assert len(np.unique(memb[:8])) == 1
    assert len(np.unique(memb[8:])) == 1
    assert memb[0] != memb[8]


def test_group_recovery_and_custom_group_selection_and_validation():
    rng = np.random.default_rng(3)
    B, n_cells, r = 10, 200, 4
    base, _ = np.linalg.qr(rng.standard_normal((n_cells, r)))
    refits = np.stack([base for _ in range(B)], axis=0).astype(np.float32)

    recs = _stability.group_recovery(base, refits, [[0, 1], [0, 1]], gate=0.9, use_gpu=False)
    assert len(recs) == 2
    assert recs[0]["per_refit"].shape == (B,)
    assert recs[0]["worst"] > 0.999

    with pytest.raises(ValueError, match="at least one"):
        _stability.group_recovery(base, refits, [[]], use_gpu=False)
    with pytest.raises(ValueError, match="duplicate"):
        _stability.group_recovery(base, refits, [[0, 0]], use_gpu=False)
    with pytest.raises(IndexError, match="out of range"):
        _stability.group_recovery(base, refits, [[0, 9]], use_gpu=False)

    # Overlapping custom groups: group [0, 1] fails twice (0.88) while [0, 2] fails once (0.70)
    # With max_below_fraction=0.10 (<=1 failure allowed), [0, 2] passes and must be selected for c0!
    from programfinder.tl.decomposition import _score_custom_groups

    alt = refits.copy()
    # Perturb c1 on draws 0 & 1 so [0, 1] has min_cancorr ~0.85 twice
    noise = rng.standard_normal((n_cells, 1))
    noise -= base @ (base.T @ noise)
    noise /= np.linalg.norm(noise)
    for b in (0, 1):
        alt[b, :, 1] = 0.85 * base[:, 1] + np.sqrt(1 - 0.85**2) * noise[:, 0]
    # Perturb c2 on draw 0 only so [0, 2] has min_cancorr ~0.70 once (1/10 <= 10% -> passes)
    alt[0, :, 2] = 0.70 * base[:, 2] + np.sqrt(1 - 0.70**2) * noise[:, 0]

    matched_r = np.full((B, r), 0.5, dtype=np.float64)
    grp = _score_custom_groups(
        base, alt, matched_r, np.ones(r, dtype=bool), [[0, 1], [0, 2]], 0.9, 0.10, "cells", False
    )
    assert grp["group_of"][0] == "c0+c2"
    assert grp["verdict"][0] == "group"


def test_rank_deficient_cell_bootstrap_draw_raises():
    ref = np.ones((20, 4), dtype=np.float64)
    with pytest.raises(RuntimeError, match="rank-deficient"):
        _stability.cell_bootstrap_stability(
            lambda idx, seed: np.ones((20, 3), dtype=np.float64),
            ref,
            n_bootstraps=2,
            seed=0,
        )


def test_unimodal_feature_cell_bootstrap_h5ad_roundtrip_and_plotting(tmp_path):
    adata = _planted_unimodal()
    pf.pp.residual_null(adata, model="nb", depth_bins=8, device="cpu")
    pf.tl.pca(adata, n_comps=4, device="cpu", probe_blocks=0, n_power=6)
    pf.tl.gica(adata, n_comps=4, contrast="jade", device="cpu")

    # Legacy dependence API removed; early validation guards
    assert not hasattr(pf.tl, "gica_dependence")
    with pytest.raises(ValueError, match="no longer supported"):
        pf.tl.gica_stability(adata, bootstraps=2, groups="partners", device="cpu")
    with pytest.raises(ValueError, match="bootstraps >= 2"):
        pf.tl.gica_stability(adata, bootstraps=1, build_map=True, device="cpu")
    with pytest.raises(ValueError, match="fa2_backend"):
        pf.tl.gica_stability(adata, bootstraps=2, fa2_backend="bogus", device="cpu")
    with pytest.raises(ValueError, match="fa2_backend='cugraph'"):
        pf.tl.gica_stability(adata, bootstraps=2, fa2_backend="cugraph", device="cpu")
    with pytest.raises(ValueError, match="bootstraps > 0"):
        pf.tl.gica_stability(adata, bootstraps=0, groups=[[0, 1]], device="cpu")
    with pytest.raises(TypeError, match="integers"):
        pf.tl.gica_stability(adata, bootstraps=2, groups=[[0.9, 1]], device="cpu")

    # Feature bootstrap + memmapped keep_refits + built-in IC map
    refits_path = tmp_path / "refits.npy"
    pf.tl.gica_stability(
        adata,
        schedules=(1, 2),
        bootstraps=5,
        bootstrap_axis="features",
        fa2_max_iter=40,
        min_support=20,
        keep_refits=refits_path,
        device="cpu",
    )
    assert refits_path.exists()
    stab = adata.uns["pf_gica"]["stability"]
    assert stab["bootstrap"]["axis"] == "features"
    assert stab["ic_map"]["fa2"].shape == (20, 2)

    # Full h5ad round-trip persistence check
    h5_path = tmp_path / "stability_roundtrip.h5ad"
    adata.write_h5ad(h5_path)
    reloaded = ad.read_h5ad(h5_path)
    tbl = pf.get.stability_table(reloaded)
    gtbl = pf.get.stability_groups(reloaded)
    assert {"bootstrap_worst_abs_r", "bootstrap_median_abs_r", "ic_cluster", "verdict"} <= set(
        tbl.columns
    )
    assert "top_partner" not in tbl.columns
    assert {"group", "n_members", "clusters", "bridge_edges", "worst_min_cancorr", "full_span", "passes_gate"} <= set(
        gtbl.columns
    )

    # Plotting helper works across verdict, cluster, slot, string keys, and save=
    png_path = tmp_path / "map.png"
    fig1 = pf.pl.stability_map(reloaded, color_by="verdict", labels={"c0": "Prog0"}, save=png_path)
    fig2 = pf.pl.stability_map(reloaded, color_by="cluster", show_bridges=True)
    fig3 = pf.pl.stability_map(reloaded, color_by="slot")
    assert png_path.exists() and png_path.stat().st_size > 0
    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)

    # Custom groups + build_map=True also round-trips cleanly
    pf.tl.gica_stability(
        adata,
        schedules=(),
        bootstraps=4,
        groups=[[0, 1]],
        fa2_max_iter=30,
        min_support=20,
        device="cpu",
    )
    assert pf.get.stability_groups(adata)["group"].tolist() == ["c0+c1"]
    adata.write_h5ad(tmp_path / "custom_groups.h5ad")

    # color_by="verdict" raises cleanly when groups are missing without leaking a figure
    adata_nogrp = adata.copy()
    del adata_nogrp.uns["pf_gica"]["stability"]["groups"]
    figs_before = len(plt.get_fignums())
    with pytest.raises(KeyError, match="verdict"):
        pf.pl.stability_map(adata_nogrp, color_by="verdict")
    assert len(plt.get_fignums()) == figs_before

    # Cell bootstrap with ultra-rare 2-cell gene (uses frozen draw null cleanly)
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


def test_multiome_feature_cell_bootstrap_and_alignment_guards():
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

    # Cell bootstrap alignment guards
    with pytest.raises(ValueError, match="adatas="):
        pf.tl.gica_stability(joint, schedules=(), bootstraps=2, bootstrap_axis="cells", device="cpu")

    perm = np.arange(rna.n_obs)[::-1]
    with pytest.raises(ValueError, match="obs_names do not match joint"):
        pf.tl.gica_stability(
            joint,
            adatas={"rna": rna[perm].copy(), "atac": atac[perm].copy()},
            schedules=(),
            bootstraps=2,
            bootstrap_axis="cells",
            device="cpu",
        )

    rna_rev = rna[:, ::-1].copy()
    with pytest.raises(ValueError, match="var_names do not match joint"):
        pf.tl.gica_stability(
            joint,
            adatas={"rna": rna_rev, "atac": atac},
            schedules=(),
            bootstraps=2,
            bootstrap_axis="cells",
            device="cpu",
        )

    # Valid multiome cell bootstrap (using frozen draw nulls & boot_stack.slices)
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
