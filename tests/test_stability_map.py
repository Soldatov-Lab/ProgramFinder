"""Tests for bootstrap IC stability maps (feature & cell bootstraps, Leiden, FA2, bridge groups)."""

from functools import partial
from itertools import combinations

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
_run_stability = partial(
    pf.tl.gica_stability, schedules=(), fa2_max_iter=30, min_support=20, device="cpu"
)


def _planted_rna(rng, n, N, r, *, frac_div=5, feat_p=0.18, scale=0.65, depth_sd=0.25):
    L = np.zeros((n, r))
    for k in range(r):
        cells = rng.choice(n, n // frac_div, replace=False)
        L[cells, k] = rng.gamma(2.0, 1.0, cells.size)
    F = rng.laplace(size=(N, r)) * (rng.random((N, r)) < feat_p)
    depth = rng.lognormal(3.0, depth_sd, n)
    rate = np.exp(np.clip(-3.2 + scale * L @ F.T, -12, 4)) * depth[:, None]
    adata = ad.AnnData(X=sparse.csr_matrix(rng.poisson(rate).astype(np.float32)))
    adata.obs_names = [f"cell{i}" for i in range(n)]
    adata.var_names = [f"g{j}" for j in range(N)]
    return adata, L


def _planted_unimodal(seed=0, n=600, N=500, r=4):
    return _planted_rna(np.random.default_rng(seed), n, N, r)[0]


def _planted_multiome(seed=7, n=500, n_genes=320, n_peaks=480, r=4):
    rng = np.random.default_rng(seed)
    rna, L = _planted_rna(rng, n, n_genes, r, frac_div=4, feat_p=0.20, scale=0.6, depth_sd=0.2)
    Fa = rng.laplace(size=(n_peaks, r)) * (rng.random((n_peaks, r)) < 0.18)
    depth_a = rng.lognormal(7.5, 0.25, n)
    logits = -2.2 + 0.55 * L @ Fa.T + 0.3 * (np.log(depth_a) - np.log(depth_a).mean())[:, None]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -10, 10)))
    atac = ad.AnnData(X=sparse.csr_matrix((rng.random(probs.shape) < probs).astype(np.float32)))
    atac.obs_names = rna.obs_names.copy()
    atac.var_names = [f"chr1:{j * 2000}-{j * 2000 + 500}" for j in range(n_peaks)]
    atac.obs["n_frags"] = depth_a
    return rna, atac


def _two_cliques(size, w_in=0.95, w_bridge=None):
    edges = [e for base in (0, size) for e in combinations(range(base, base + size), 2)]
    weights = [w_in] * len(edges)
    if w_bridge is not None:
        edges.append((0, size))
        weights.append(w_bridge)
    return np.asarray(edges, dtype=np.int64), np.asarray(weights, dtype=np.float64)


def _fit_unimodal_gica(adata):
    pf.pp.residual_null(adata, model="nb", depth_bins=8, device="cpu")
    pf.tl.pca(adata, n_comps=4, device="cpu", probe_blocks=0, n_power=6)
    pf.tl.gica(adata, n_comps=4, contrast="jade", device="cpu")


def test_vectorized_forceatlas2_separates_two_cliques_deterministically():
    edges, weights = _two_cliques(10, w_in=0.95, w_bridge=0.05)
    c1, b1 = _ic_map.forceatlas2_layout(
        20, edges, weights, max_iter=120, seed=42, use_gpu=False, backend="vectorized"
    )
    c2, b2 = _ic_map.forceatlas2_layout(
        20, edges, weights, max_iter=120, seed=42, use_gpu=False, backend="vectorized"
    )
    assert b1 == b2 == "numpy_fa2"
    assert c1.shape == (20, 2) and np.all(np.isfinite(c1))
    np.testing.assert_array_equal(c1, c2)

    mu0, mu1 = c1[:10].mean(0), c1[10:].mean(0)
    inter = float(np.linalg.norm(mu0 - mu1))
    intra = float(
        0.5 * (np.linalg.norm(c1[:10] - mu0, axis=1).mean() + np.linalg.norm(c1[10:] - mu1, axis=1).mean())
    )
    assert inter > 2.5 * intra

    # Edge cases: empty / 1-node / isolated vertices
    empty_e, empty_w = np.empty((0, 2), np.int64), np.empty(0)
    for n in (0, 1, 4):
        c, _ = _ic_map.forceatlas2_layout(n, empty_e, empty_w, max_iter=10, use_gpu=False)
        assert c.shape == (n, 2) and np.all(np.isfinite(c))


@requires_gpu
def test_cupy_vectorized_forceatlas2_matches_cpu_and_labels_backend():
    edges, weights = _two_cliques(8, w_in=0.9, w_bridge=0.05)
    c_cpu, b_cpu = _ic_map.forceatlas2_layout(
        16, edges, weights, max_iter=60, seed=7, use_gpu=False, backend="vectorized"
    )
    c_gpu, b_gpu = _ic_map.forceatlas2_layout(
        16, edges, weights, max_iter=60, seed=7, use_gpu=True, backend="vectorized"
    )
    assert b_cpu == "numpy_fa2" and b_gpu == "cupy_fa2"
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
        [[abs(np.corrcoef(base[:, k], refits[b, :, k])[0, 1]) for k in range(r)] for b in range(B)],
        dtype=np.float64,
    )
    matched_r[0, 0] = 0.80  # 1/16 = 6.25% <= 10% -> still passes as "axis"
    support = np.array([300.0, 300.0, 20.0, 300.0, 300.0])  # slot 2 is low support
    ic_map, groups = _ic_map.build_ic_map(
        refits, base, support, matched_r, n_neighbors=10, bridge_min_edges=2,
        fa2_max_iter=80, min_support=50, max_below_fraction=0.10, use_gpu=False,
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
    _, groups = _ic_map.build_ic_map(
        refits, base, np.full(r, 250.0), np.full((B, r), 0.5),
        n_neighbors=8, bridge_min_edges=1, fa2_max_iter=30, min_support=50,
        bootstrap_axis="features", use_gpu=False,
    )
    # Even if all 3 components form one connected component spanning the entire r=3 space,
    # it must be flagged full_span=True and not awarded "group".
    assert all(v == "unresolved" for v in groups["verdict"])
    if len(groups["record_full_span"]) > 0:
        assert groups["record_full_span"].all()


def test_greedy_modularity_fallback_splits_two_cliques():
    edges, weights = _two_cliques(8, w_in=1.0)
    memb, mod = _ic_map._greedy_modularity_fallback(16, edges, weights)
    assert mod > 0.4
    assert len(np.unique(memb[:8])) == 1 and len(np.unique(memb[8:])) == 1
    assert memb[0] != memb[8]


def test_group_recovery_and_custom_group_selection_and_validation():
    rng = np.random.default_rng(3)
    B, n_cells, r = 10, 200, 4
    base, _ = np.linalg.qr(rng.standard_normal((n_cells, r)))
    refits = np.stack([base for _ in range(B)], axis=0).astype(np.float32)

    recs = _stability.group_recovery(base, refits, [[0, 1], [0, 1]], gate=0.9, use_gpu=False)
    assert len(recs) == 2 and recs[0]["per_refit"].shape == (B,) and recs[0]["worst"] > 0.999

    for bad, exc, match in [
        ([[]], ValueError, "at least one"),
        ([[0, 0]], ValueError, "duplicate"),
        ([[0, 9]], IndexError, "out of range"),
    ]:
        with pytest.raises(exc, match=match):
            _stability.group_recovery(base, refits, bad, use_gpu=False)

    # Overlapping custom groups: group [0, 1] fails twice (0.85) while [0, 2] fails once (0.70)
    # With max_below_fraction=0.10 (<=1 failure allowed), [0, 2] passes and must be selected for c0!
    alt = refits.copy()
    noise = rng.standard_normal((n_cells, 1))
    noise -= base @ (base.T @ noise)
    noise /= np.linalg.norm(noise)
    for b in (0, 1):
        alt[b, :, 1] = 0.85 * base[:, 1] + np.sqrt(1 - 0.85**2) * noise[:, 0]
    alt[0, :, 2] = 0.70 * base[:, 2] + np.sqrt(1 - 0.70**2) * noise[:, 0]

    grp = _ic_map.score_program_groups(
        base, alt, [[0, 1], [0, 2]], np.full((B, r), 0.5), np.ones(r, dtype=bool),
        mode="given", gate=0.9, max_below_fraction=0.10, bootstrap_axis="cells", use_gpu=False,
    )
    assert grp["group_of"][0] == "c0+c2"
    assert grp["verdict"][0] == "group"


def test_rank_deficient_cell_bootstrap_draw_raises():
    with pytest.raises(RuntimeError, match="rank-deficient"):
        _stability.cell_bootstrap_stability(
            lambda idx, seed: np.ones((20, 3)), np.ones((20, 4)), n_bootstraps=2, seed=0
        )


def test_unimodal_feature_cell_bootstrap_h5ad_roundtrip_and_plotting(tmp_path):
    adata = _planted_unimodal()
    _fit_unimodal_gica(adata)

    # Legacy dependence API removed; early validation guards
    assert not hasattr(pf.tl, "gica_dependence")
    for exc, match, kw in [
        (ValueError, "no longer supported", dict(bootstraps=2, groups="partners")),
        (ValueError, "bootstraps >= 2", dict(bootstraps=1, build_map=True)),
        (ValueError, "fa2_backend", dict(bootstraps=2, fa2_backend="bogus")),
        (ValueError, "fa2_backend='cugraph'", dict(bootstraps=2, fa2_backend="cugraph")),
        (ValueError, "bootstraps > 0", dict(bootstraps=0, groups=[[0, 1]])),
        (TypeError, "integers", dict(bootstraps=2, groups=[[0.9, 1]])),
    ]:
        with pytest.raises(exc, match=match):
            pf.tl.gica_stability(adata, device="cpu", **kw)

    # Feature bootstrap + memmapped keep_refits + built-in IC map
    refits_path = tmp_path / "refits.npy"
    _run_stability(adata, schedules=(1, 2), bootstraps=5, fa2_max_iter=40, keep_refits=refits_path)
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
    assert {"bootstrap_worst_abs_r", "bootstrap_median_abs_r", "ic_cluster", "verdict"} <= set(tbl.columns)
    assert "top_partner" not in tbl.columns
    assert {"group", "n_members", "clusters", "bridge_edges", "worst_min_cancorr", "full_span", "passes_gate"} <= set(gtbl.columns)

    # Plotting helper works across verdict, cluster, slot, string keys, and save=
    png_path = tmp_path / "map.png"
    for kw in [
        dict(color_by="verdict", labels={"c0": "Prog0"}, save=png_path),
        dict(color_by="cluster"),
        dict(color_by="slot"),
    ]:
        plt.close(pf.pl.stability_map(reloaded, **kw))
    assert png_path.exists() and png_path.stat().st_size > 0

    # Custom groups + build_map=True also round-trips cleanly
    _run_stability(adata, bootstraps=4, groups=[[0, 1]])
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
    X_lil[:2, -1] = 1.0
    adata.X = X_lil.tocsr()
    _fit_unimodal_gica(adata)

    _run_stability(adata, bootstraps=4, bootstrap_axis="cells", fa2_max_iter=40)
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
    _run_stability(joint, bootstraps=4)
    assert joint.uns["pf_gica"]["stability"]["ic_map"]["fa2"].shape == (16, 2)

    # Cell bootstrap alignment guards
    perm = np.arange(rna.n_obs)[::-1]
    for match, bad_adatas in [
        ("adatas=", None),
        ("obs_names do not match joint", {"rna": rna[perm].copy(), "atac": atac[perm].copy()}),
        ("var_names do not match joint", {"rna": rna[:, ::-1].copy(), "atac": atac}),
    ]:
        with pytest.raises(ValueError, match=match):
            _run_stability(joint, adatas=bad_adatas, bootstraps=2, bootstrap_axis="cells")

    # Valid multiome cell bootstrap (using frozen draw nulls & boot_stack.slices)
    _run_stability(joint, adatas={"rna": rna, "atac": atac}, bootstraps=3, bootstrap_axis="cells")
    assert joint.uns["pf_gica"]["stability"]["bootstrap"]["axis"] == "cells"
    assert joint.uns["pf_gica"]["stability"]["ic_map"]["fa2"].shape == (12, 2)
