"""Tests for ICA rank screening: GLM hits (cuglm), merging, splitting, kNN, cross-split."""

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

import programfinder as pf
from programfinder import _screen
from programfinder._backend import gpu_available
from programfinder._residual import NBResidualOperator

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="no CUDA device")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _planted_nb_adata(seed=0, n=600, N=300, r=4):
    """Biological programs on NB/Poisson counts (paired when r=4 for under/exact/over tests)."""
    rng = np.random.default_rng(seed)
    L = np.zeros((n, r), dtype=np.float64)
    F = np.zeros((N, r), dtype=np.float64)
    block_genes = 25
    half = n // 2
    for k in range(r):
        if r == 4:
            base = 0 if k < 2 else half
            core = np.arange(base, base + half // 3)
            spec_lo = base + half // 3 + (k % 2) * (half // 3)
            spec = np.arange(spec_lo, min(spec_lo + half // 3, base + half))
            L[np.concatenate([core, spec]), k] = 1.0
        else:
            L[k * (n // r):(k + 1) * (n // r), k] = 1.0
        F[k * block_genes:(k + 1) * block_genes, k] = rng.uniform(1.0, 1.5, block_genes)
    depth = rng.lognormal(2.5, 0.25, n)
    rate = np.exp(np.clip(-2.8 + 1.1 * (L @ F.T), -10.0, 4.0)) * depth[:, None]
    adata = ad.AnnData(X=sparse.csr_matrix(rng.poisson(rate).astype(np.float32)))
    adata.obs["depth"] = depth
    adata.obs["donor"] = rng.choice(["d0", "d1", "d2"], size=n)
    adata.obs["score"] = rng.standard_normal(n)
    adata.obs["const_cat"] = "only"
    adata.obs_names = [f"cell{i}" for i in range(n)]
    adata.var_names = [f"g{j}" for j in range(N)]
    return adata, L, F


def _planted_atac_adata(seed=53, n=600, N=300):
    """Two disjoint binary ATAC peak programs under a depth-adjusted cloglog null."""
    rng = np.random.default_rng(seed)
    frags = rng.integers(800, 4000, n).astype(np.float64)
    sf = frags / frags.mean()
    c0 = (np.arange(n) < n // 3).astype(np.float64)
    c1 = ((np.arange(n) >= n // 3) & (np.arange(n) < 2 * n // 3)).astype(np.float64)
    eta = np.full((n, N), -2.4) + np.log(sf)[:, None]
    eta[:, :45] += 1.8 * c0[:, None]
    eta[:, 45:90] += 1.8 * c1[:, None]
    p = -np.expm1(-np.exp(eta))
    adata = ad.AnnData(X=sparse.csr_matrix((rng.random((n, N)) < p).astype(np.float32)))
    adata.obs["frags"] = frags
    return adata


def _plot_smoke(adata, path, *, key="pf_rank_screen", expected_axes=2, **kwargs):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = pf.pl.rank_screen(adata, key=key, save=path, **kwargs)
    assert len(fig.axes) == expected_axes
    assert path.exists() and path.stat().st_size > 0
    plt.close(fig)


def _assert_h5ad_roundtrip(adata, path, *, key="pf_rank_screen"):
    adata.write_h5ad(path)
    reloaded = ad.read_h5ad(path)
    np.testing.assert_allclose(
        pf.get.rank_screen_table(adata, key=key).to_numpy(dtype=float),
        pf.get.rank_screen_table(reloaded, key=key).to_numpy(dtype=float),
        equal_nan=True,
    )
    return reloaded


# --------------------------------------------------------------------------
# Unit tests: 1. BH & GLM hits (cuglm)
# --------------------------------------------------------------------------

def test_bh_adjust_matches_exact_and_preserves_nans():
    p = np.array([0.001, 0.04, 0.03, np.nan, 0.8])
    q = _screen.bh_adjust(p)
    assert np.isnan(q[3])
    np.testing.assert_allclose(q[[0, 2, 1, 4]], [0.004, 0.16 / 3.0, 0.16 / 3.0, 0.8], rtol=1e-12)
    assert np.isnan(_screen.bh_adjust([np.nan, np.nan])).all()


@pytest.mark.parametrize("mode,test,dispersion", [
    pytest.param("marginal", "lrt", None, id="marginal-lrt-auto-disp"),
    pytest.param("marginal", "wald", 0.1, id="marginal-wald"),
    pytest.param("joint", "wald", 0.1, id="joint-wald"),
    pytest.param("joint", "lrt", 0.1, id="joint-lrt"),
])
def test_glm_hits_nb_detects_planted_and_rejects_noise(mode, test, dispersion):
    rng = np.random.default_rng(7)
    n, N = 400, 150
    a0, a1, noise = rng.standard_normal((3, n))
    beta = np.zeros((N, 2))
    beta[:25, 0] = 0.9
    beta[25:50, 1] = -0.9
    sf = rng.lognormal(0.0, 0.3, n)
    sf /= sf.mean()
    mu = np.exp(-0.5 + np.column_stack([a0, a1]) @ beta.T) * sf[:, None]
    counts = sparse.csr_matrix(rng.poisson(mu).astype(np.float32))
    disp = np.full(N, dispersion) if dispersion is not None else None

    res = _screen.glm_hits(
        counts, np.column_stack([a0, a1, noise]), family="nb", dispersion=disp,
        size_factors=sf, mode=mode, test=test, alpha=0.05, min_hits=5, device="cpu",
    )
    assert res["n_hits"][0] >= 15 and res["n_hits"][1] >= 15 and res["n_hits"][2] < 5
    np.testing.assert_array_equal(res["pass_mask"], [True, True, False])


def test_glm_hits_covariates_families_and_degenerate_columns():
    rng = np.random.default_rng(11)
    n, N = 400, 100
    batch = (np.arange(n) >= n // 2).astype(np.float64)
    prog = rng.standard_normal(n)
    eta = -0.5 + np.outer(batch, np.r_[np.full(30, 1.2), np.zeros(N - 30)])
    eta += np.outer(prog, np.r_[np.zeros(30), np.full(30, 0.9), np.zeros(N - 60)])
    counts = sparse.csr_matrix(rng.poisson(np.exp(eta)).astype(np.float32))
    batch_ic = batch + 0.05 * rng.standard_normal(n)
    acts = np.column_stack([batch_ic, prog, np.zeros(n), batch])

    uncontrolled = _screen.glm_hits(counts, acts[:, :2], family="poisson", device="cpu")
    controlled = _screen.glm_hits(counts, acts, family="poisson", covariates=batch, device="cpu")
    assert uncontrolled["n_hits"][0] >= 20
    assert controlled["n_hits"][0] < 5 and controlled["n_hits"][1] >= 20
    # Zero-variance column (2) and exact-collinear column (3) skipped safely in marginal mode
    assert controlled["n_hits"][2] == 0 and controlled["n_hits"][3] == 0

    # Binomial cloglog with dense counts > 1 (triggers dense binarization) and Gaussian LRT (F-test)
    sf = rng.lognormal(0.0, 0.3, n)
    sf /= sf.mean()
    eta_b = -2.0 + np.log(sf)[:, None] + np.outer(prog, np.r_[np.full(30, 1.0), np.zeros(N - 30)])
    p = -np.expm1(-np.exp(eta_b))
    Y_bin = (rng.random((n, N)) < p).astype(np.float32) * 2.0
    for Y_in in (sparse.csr_matrix(Y_bin), Y_bin):
        res_b = _screen.glm_hits(
            Y_in, np.column_stack([prog, rng.standard_normal(n)]),
            family="binomial", link="cloglog", size_factors=sf, device="cpu",
        )
        assert res_b["n_hits"][0] >= 15 and res_b["n_hits"][1] < 5

    Y_gauss = rng.standard_normal((n, 60))
    Y_gauss[:, :25] += 1.2 * prog[:, None]
    res_g = _screen.glm_hits(
        Y_gauss, np.column_stack([prog, rng.standard_normal(n)]),
        family="gaussian", mode="marginal", test="lrt", device="cpu",
    )
    assert res_g["n_hits"][0] >= 20 and res_g["n_hits"][1] < 5


# --------------------------------------------------------------------------
# Unit tests: 2. Merging (effective rank + loading coherence)
# --------------------------------------------------------------------------

def test_effective_rank_and_merge_effective_rank():
    m = 30
    C1 = np.full((m, m), 0.25)
    np.fill_diagonal(C1, 1.0)
    assert _screen.effective_rank(C1, n_obs=2000, noise_floor="mp") == pytest.approx(1.0, abs=1e-12)
    assert _screen.effective_rank(C1, noise_floor="unit") == pytest.approx(1.0, abs=1e-12)
    blk = np.full((15, 15), 0.25)
    np.fill_diagonal(blk, 1.0)
    C2 = np.block([[blk, np.zeros((15, 15))], [np.zeros((15, 15)), blk]])
    assert _screen.effective_rank(C2, n_obs=2000, noise_floor="mp") == pytest.approx(2.0, abs=1e-12)
    assert np.isnan(_screen.effective_rank(np.eye(m), n_obs=2000, noise_floor="mp"))
    assert np.isnan(_screen.effective_rank(np.ones((1, 1))))
    assert _screen.effective_rank(np.eye(m), noise_floor=0.0) == pytest.approx(float(m), rel=1e-12)

    # Pure vs unipolar merge vs bipolar merge vs noise + constant-feature IC
    rng = np.random.default_rng(21)
    n, N = 1500, 120
    zA, zB = rng.standard_normal((2, n))
    X = rng.standard_normal((n, N))
    X[:, 0:30] += 1.2 * zA[:, None]
    X[:, 30:60] += 1.2 * zB[:, None]
    X[:, 90:120] = 0.0  # constant columns

    loadings = np.zeros((5, N))
    loadings[0, 0:30] = 1.0
    loadings[1, 0:15] = loadings[1, 30:45] = 1.0
    loadings[2, 0:15] = 1.0
    loadings[2, 30:45] = -1.0
    loadings[3, 60:90] = 1.0
    loadings[4, 90:120] = 1.0

    er = _screen.merge_effective_rank(loadings, X, top_n=30, use_gpu=False)["effective_rank"]
    assert er[0] == pytest.approx(1.0, abs=0.15)
    assert er[1] > 1.85 and er[2] > 1.85
    assert np.isnan(er[3]) and np.isnan(er[4])

    # Sparse CSR and exact-mode NBResidualOperator (depth_bins=None) column materialization
    counts = sparse.csr_matrix(rng.poisson(1.5, size=(120, 40)).astype(np.float32))
    L_small = rng.standard_normal((2, 40))
    res_sp = _screen.merge_effective_rank(L_small, counts, top_n=10, use_gpu=False)
    assert res_sp["top_eigenvalue"].shape == (2,)
    exact_op = NBResidualOperator(counts, depth_bins=None, clip=10.0, device="cpu")
    res_ex = _screen.merge_effective_rank(L_small, exact_op, top_n=10, use_gpu=False)
    assert res_ex["top_eigenvalue"].shape == (2,)


def test_loading_coherence_separates_pure_merged_and_noise():
    rng = np.random.default_rng(23)
    N, d = 300, 20
    V = rng.standard_normal((N, d)) * 0.25
    uA, uB = np.eye(2, d)
    V[0:30] = uA[None, :] + 0.1 * rng.standard_normal((30, d))
    V[30:60] = uB[None, :] + 0.1 * rng.standard_normal((30, d))
    V[270:] = 0.0  # zero-norm rows

    loadings = np.zeros((4, N))
    loadings[0, 0:30] = 1.0
    loadings[1, 0:15] = loadings[1, 30:45] = 1.0
    loadings[2, 100:130] = 1.0
    loadings[3, 270:300] = 1.0

    null = _screen.loading_coherence_null(V, top_n=30, n_random=100, seed=5, use_gpu=False)
    res_inline = _screen.loading_coherence(
        loadings, V, top_n=30, n_random=100, seed=5, use_gpu=False
    )
    res_cached = _screen.loading_coherence(loadings, V, top_n=30, null=null, use_gpu=False)
    np.testing.assert_allclose(res_inline["coherence_z"], res_cached["coherence_z"], equal_nan=True)
    assert res_inline["coherence"][0] > 0.8
    assert res_inline["coherence"][0] > res_inline["coherence"][1] + 0.25
    assert res_inline["coherence"][1] > res_inline["coherence"][2] + 0.1
    assert abs(res_inline["coherence_z"][2]) < 3.0
    assert np.isnan(res_inline["coherence"][3])

    # Degenerate null (n_random=0 -> NaN z & ratio)
    deg = _screen.loading_coherence(loadings[:1], V, top_n=10, n_random=0, use_gpu=False)
    assert np.isnan(deg["coherence_z"]).all() and np.isnan(deg["coherence_ratio"]).all()


# --------------------------------------------------------------------------
# Unit tests: 3. Splitting, cross-rank matching, kNN coherence
# --------------------------------------------------------------------------

def test_activity_splitting_and_match_previous_rank():
    rng = np.random.default_rng(31)
    n = 500
    a0 = rng.standard_normal(n)
    a1 = a0 + 0.25 * rng.standard_normal(n)
    a2 = -a0 + 0.35 * rng.standard_normal(n)
    a3 = rng.standard_normal(n)
    res = _screen.activity_splitting(np.column_stack([a0, a1, a2, a3, np.zeros(n)]), split_r=0.5)
    assert res["partner_r"][0] > 0.9 and res["partner_r"][1] > 0.9
    assert res["partner_r"][2] < -0.8 and res["max_abs_r"][2] > 0.8
    assert res["max_abs_r"][3] < 0.2
    assert np.isnan(res["max_abs_r"][4]) and np.isnan(res["partner_r"][4])
    np.testing.assert_array_equal(res["partner"][:3], [1, 0, 0])
    np.testing.assert_array_equal(res["split_mask"], [True, True, True, False, False])

    one = _screen.activity_splitting(a0[:, None], split_r=0.5)
    np.testing.assert_array_equal(one["max_abs_r"], [0.0])
    np.testing.assert_array_equal(one["partner"], [-1])

    prev = np.column_stack([a0, a3])
    curr = np.column_stack([rng.standard_normal(n), a3, a1, a0])
    step = _screen.match_previous_rank(prev, curr)
    np.testing.assert_array_equal(step["is_new"], [True, False, True, False])
    np.testing.assert_array_equal(step["prev_match"], [-1, 1, -1, 0])
    assert step["prev_match_r"][1] > 0.999 and step["prev_match_r"][3] > 0.999
    assert np.isnan(step["prev_match_r"][0]) and np.isnan(step["prev_match_r"][2])
    assert step["prev_max_abs_r"][0] < 0.2 and step["prev_max_abs_r"][2] > 0.9

    # summarize_rank_step without is_new falls back to summarize_rank
    base_sum = _screen.summarize_rank_step({"glm_n_hits": [10, 0], "glm_pass": [True, False]})
    assert base_sum["n_glm_pass"] == 1 and "n_new" not in base_sum


def test_knn_coherence_identifies_salt_and_pepper_and_removes_self_loops():
    rng = np.random.default_rng(41)
    n = 400
    emb = np.vstack([
        rng.normal(loc=[-4.0, 0.0], scale=0.6, size=(n // 2, 2)),
        rng.normal(loc=[+4.0, 0.0], scale=0.6, size=(n // 2, 2)),
    ])
    spike = np.zeros(n)
    spike[0] = 10.0
    acts = np.column_stack([
        np.r_[np.zeros(n // 2), np.ones(n // 2)], emb[:, 1], rng.standard_normal(n), spike,
    ])

    W = _screen.build_knn_graph(emb, n_neighbors=15, use_gpu=False)
    assert W.diagonal().sum() == 0.0
    np.testing.assert_allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0)
    assert _screen.build_knn_graph(emb[:1], n_neighbors=5, use_gpu=False).shape == (1, 1)

    res = _screen.knn_coherence(acts, W, knn_min=0.15, use_gpu=False)
    assert res["coherence"][0] > 0.9 and res["coherence"][1] > 0.7
    assert abs(res["coherence"][2]) < 0.15 and abs(res["coherence"][3]) < 0.15
    np.testing.assert_array_equal(res["salt_and_pepper"], [False, False, True, True])

    W_norm = _screen.row_normalize_graph(W + sparse.eye(n, format="csr"))
    np.testing.assert_allclose(
        _screen.knn_coherence(acts, W_norm, knn_min=0.15, use_gpu=False)["coherence"],
        res["coherence"],
    )


def test_binomial_count_split_preserves_totals_and_validates():
    rng = np.random.default_rng(7)
    dense = rng.poisson(2.5, size=(60, 40)).astype(np.float32)
    x_fit, x_test = _screen.binomial_count_split(dense, 0.7, seed=0)
    np.testing.assert_array_equal(x_fit + x_test, dense)
    assert 0.65 < x_fit.sum() / dense.sum() < 0.75

    sp = sparse.csr_matrix(dense)
    sf_fit, sf_test = _screen.binomial_count_split(sp, 0.5, seed=1)
    assert sparse.issparse(sf_fit) and sparse.issparse(sf_test)
    np.testing.assert_array_equal((sf_fit + sf_test).toarray(), dense)

    for bad_p in (1.0, True, "half"):
        with pytest.raises(ValueError, match="count_split"):
            _screen.binomial_count_split(sp, bad_p)
    for bad_x in (dense + 0.25, dense - 1.0, sparse.csr_matrix(dense + 0.5)):
        with pytest.raises(ValueError, match="integer"):
            _screen.binomial_count_split(bad_x, 0.5)


def test_cross_project_activities_and_cross_split_match_unit():
    from programfinder import _pca
    from programfinder._basis import feature_ica

    adata, _, _ = _planted_nb_adata(seed=23, n=300, N=180, r=3)
    pf.pp.residual_null(adata, model="nb", depth_bins=6, device="cpu")
    op = _pca.CentredOperator(pf.pp.residual_operator(adata, device="cpu"))
    pca = _pca.randomized_pca(op, 3, oversample=16, n_power=12, seed=0, xp=np)
    fit = feature_ica(pca["scores"], pca["components"], contrast="jade", use_gpu=False, seed=0)

    proj_self = _screen.cross_project_activities(op, pca["components"], fit["score_to_activity"])
    matched_self = _screen.cross_split_match(
        fit["activities"], fit["activities"], proj_self, proj_self
    )
    np.testing.assert_allclose(matched_self["r_sym"], np.ones(3), atol=1e-3)
    np.testing.assert_allclose(matched_self["r_min"], np.ones(3), atol=1e-3)

    # Plain ndarray operator fallback (no .matmat)
    dense_proj = _screen.cross_project_activities(
        np.ones((10, 180), dtype=np.float32), pca["components"], fit["score_to_activity"]
    )
    assert dense_proj.shape == (10, 3)

    rng = np.random.default_rng(29)
    n = 400
    a0, a1, a2 = rng.standard_normal((3, n))
    act_a = np.column_stack([a0, a1, a2])
    act_b = np.column_stack([a2, a0, rng.standard_normal(n)])
    proj_ba = np.column_stack([
        act_b[:, 1] + 0.1 * rng.standard_normal(n),
        rng.standard_normal(n),
        act_b[:, 0] + 0.3 * rng.standard_normal(n),
    ])
    proj_ab = np.column_stack([
        a2 + 0.25 * rng.standard_normal(n),
        a0 + 0.1 * rng.standard_normal(n),
        rng.standard_normal(n),
    ])
    res = _screen.cross_split_match(act_a, act_b, proj_ba, proj_ab)
    assert np.all(np.diff(res["r_sym"]) <= 1e-12)
    assert res["r_sym"][0] > 0.95 and res["r_sym"][1] > 0.90 and res["r_sym"][2] < 0.25
    np.testing.assert_array_equal(res["pairs"][:2], [[0, 1], [2, 0]])


# --------------------------------------------------------------------------
# End-to-end AnnData API tests
# --------------------------------------------------------------------------

def test_end_to_end_gica_screen_rank_screen_h5ad_and_plot(tmp_path):
    adata, _, _ = _planted_nb_adata(seed=0, n=600, N=400, r=4)
    adata.layers["raw"] = adata.X.copy()
    pf.pp.residual_null(
        adata, model="nb", depth_key="depth", clip="auto", depth_bins=8, device="cpu"
    )
    pf.tl.pca(adata, n_comps=8, device="cpu", probe_blocks=0)
    pca_before = adata.obsm["X_pf_pca"].copy()

    # Single-fit gica_screen
    pf.tl.gica(adata, n_comps=4, contrast="jade", device="cpu")
    pf.tl.gica_screen(adata, device="cpu", top_n=40, n_random=40)
    tbl = pf.get.screen_table(adata)
    assert list(tbl.index) == ["c0", "c1", "c2", "c3"]
    assert {
        "glm_n_hits", "glm_pass", "merge_effective_rank",
        "loading_coherence", "loading_coherence_z",
        "split_partner", "split_partner_r", "split_max_abs_r", "split_mask",
        "knn_coherence", "salt_and_pepper",
    } <= set(tbl.columns)
    assert tbl["glm_pass"].sum() == 4
    assert tbl["merge_effective_rank"].mean() < 1.35
    assert tbl["knn_coherence"].median() > 0.35

    # Multi-rank count-split GLM plateau across under / exact / over ranks
    pf.tl.rank_screen(
        adata, ranks=[2, 4, 6], device="cpu", keep_fits=True,
        covariates_key=["donor", "score", "const_cat"],
    )
    np.testing.assert_array_equal(adata.obsm["X_pf_pca"], pca_before)
    assert adata.uns["pf_rank_screen"]["params"]["count_split"] == 0.5
    assert adata.uns["pf_rank_screen"]["n_plateau_programs"] == 4
    assert adata.uns["pf_rank_screen"]["plateau_rank"] == 4

    rtbl = pf.get.rank_screen_table(adata)
    assert list(rtbl.index) == [2, 4, 6] and rtbl.index.name == "rank"
    assert rtbl.loc[2, "n_glm_pass"] <= 2
    assert rtbl.loc[4, "n_glm_pass"] == 4 and rtbl.loc[6, "n_glm_pass"] == 4

    per4 = pf.get.screen_table(adata, key="pf_rank_screen", rank=4)
    per6 = pf.get.screen_table(adata, key="pf_rank_screen", rank=6)
    assert list(per4.columns) == [
        "glm_n_hits", "glm_pass", "is_new", "prev_match", "prev_match_r", "prev_max_abs_r"
    ]
    assert int(per4["is_new"].sum()) == 2 and int(per6["is_new"].sum()) == 2
    assert int(per6.loc[per6["is_new"], "glm_n_hits"].max()) < 5

    new_tbl = pf.get.rank_screen_table(adata, scope="new")
    all_tbl = pf.get.rank_screen_table(adata, scope="all")
    np.testing.assert_array_equal(new_tbl["n_new"], [2, 2, 2])
    assert new_tbl.loc[6, "new_n_glm_pass"] == 0
    assert "n_new" not in all_tbl.columns and "n_glm_pass" not in new_tbl.columns
    assert "X_pf_rank_screen_r4" in adata.obsm and "pf_rank_screen_r4_loadings" in adata.varm

    # copy=True + marginal LRT null reuse + explicit layer / size_factors / dispersion
    out = pf.tl.rank_screen(
        adata, ranks=[3, 4], key_added="copied_screen", layer="raw",
        family="nb", dispersion="glmgampoi", size_factors_key="pf_residual_depth",
        glm_mode="marginal", count_split=True, device="cpu", copy=True,
    )
    assert "copied_screen" in out.uns and "copied_screen" not in adata.uns
    assert out.uns["copied_screen"]["params"]["glm_test"] == "lrt"
    assert out.uns["copied_screen"]["n_plateau_programs"] == 4

    # Precomputed neighbors_key, residual_key=None fallback, and gaussian family (sf=None)
    adata.obsp["connectivities"] = _screen.build_knn_graph(
        adata.obsm["X_pf_pca"], n_neighbors=12, use_gpu=False
    )
    pf.tl.gica_screen(
        adata, neighbors_key="connectivities", residual_key=None, device="cpu", n_random=20
    )
    assert adata.uns["pf_gica"]["screen"]["params"]["neighbors_key"] == "connectivities"
    pf.tl.gica_screen(
        adata, residual_key=None, family="gaussian", covariates_key="const_cat",
        device="cpu", n_random=10,
    )
    assert adata.uns["pf_gica"]["screen"]["params"]["family"] == "gaussian"

    # h5ad round-trip and GLM plot (both highlight_new=True and False)
    reloaded = _assert_h5ad_roundtrip(adata, tmp_path / "screened.h5ad")
    assert reloaded.uns["pf_rank_screen"]["params"]["count_split"] == 0.5
    _plot_smoke(adata, tmp_path / "rank_screen.png", expected_axes=2)
    _plot_smoke(adata, tmp_path / "rank_screen_no_hi.png", expected_axes=2, highlight_new=False)


def test_rank_screen_null_cross_split_both_and_deviance(tmp_path):
    # 1. Pure Poisson noise: both count-split GLM and cross_split report 0 passing ICs
    rng = np.random.default_rng(31)
    ad_null = ad.AnnData(X=sparse.csr_matrix(rng.poisson(1.0, size=(600, 600)).astype(np.float32)))
    pf.pp.residual_null(ad_null, model="nb", residual="deviance", depth_bins=6, device="cpu")
    pf.tl.rank_screen(
        ad_null, ranks=[3, 5], method="both", n_splits=2, min_r=0.30, seed=0, device="cpu",
    )
    t_null = pf.get.rank_screen_table(ad_null)
    assert int(t_null.loc[5, "n_glm_pass"]) == 0
    assert np.all(t_null["n_cross_split_pass"].to_numpy() == 0.0)
    assert ad_null.uns["pf_rank_screen"]["n_cross_split_plateau_programs"] == 0.0

    # 2. Planted 4-program NB: cross_split standalone and method="both" recover plateau = 4
    adata, _, _ = _planted_nb_adata(seed=13, n=600, N=300, r=4)
    pf.pp.residual_null(
        adata, model="nb", depth_key="depth", clip="auto", depth_bins=8, device="cpu"
    )
    pf.tl.rank_screen(
        adata, ranks=[2, 4, 6], method="cross_split", n_splits=2, min_r=0.30,
        seed=0, device="cpu", key_added="cs_only",
    )
    assert adata.uns["cs_only"]["method"] == "cross_split"
    assert adata.uns["cs_only"]["n_plateau_programs"] == 4.0
    assert adata.uns["cs_only"]["plateau_rank"] == 4
    t_cs = pf.get.rank_screen_table(adata, key="cs_only")
    assert t_cs.loc[2, "n_cross_split_pass"] == 2.0
    assert t_cs.loc[4, "n_cross_split_pass"] == 4.0 and t_cs.loc[6, "n_cross_split_pass"] == 4.0
    per6_cs = pf.get.screen_table(adata, key="cs_only", rank=6)
    assert {"cross_split_mean_r_sym", "cross_split_std_r_sym",
            "cross_split_mean_r_min", "cross_split_pass"} <= set(per6_cs.columns)
    assert int(per6_cs["cross_split_pass"].sum()) == 4

    pf.tl.rank_screen(
        adata, ranks=[2, 4, 6], method="both", n_splits=2, min_r=0.30,
        seed=0, device="cpu", key_added="both_screen",
    )
    spec_both = adata.uns["both_screen"]
    assert spec_both["n_plateau_programs"] == 4 and spec_both["plateau_rank"] == 4
    assert spec_both["n_cross_split_plateau_programs"] == 4.0
    assert spec_both["cross_split_plateau_rank"] == 4
    t_both = pf.get.rank_screen_table(adata, key="both_screen")
    assert t_both.loc[4, "n_glm_pass"] == 4 and t_both.loc[6, "n_cross_split_pass"] == 4.0

    # Exercise nonzero cross-split std shading & degenerate beeswarm offsets in pl.rank_screen
    adata.uns["cs_only"]["summary"]["n_cross_split_pass_std"] = np.array([0.0, 0.5, 0.5])
    _plot_smoke(adata, tmp_path / "cs_only.png", key="cs_only", expected_axes=2)
    _plot_smoke(adata, tmp_path / "both.png", key="both_screen", expected_axes=3)
    _assert_h5ad_roundtrip(adata, tmp_path / "both_screen.h5ad", key="both_screen")

    from programfinder.pl.screen import _swarm_offsets
    np.testing.assert_array_equal(_swarm_offsets([1.0]), [0.0])
    np.testing.assert_allclose(_swarm_offsets([2.0, 2.0, 2.0], max_width=0.3), [-0.3, 0.0, 0.3])


def test_rank_screen_bernoulli_atac_glm_and_cross_split():
    adata = _planted_atac_adata(seed=53, n=600, N=300)
    pf.pp.residual_null(adata, model="bernoulli", depth_key="frags", depth_bins=6, device="cpu")
    pf.tl.pca(adata, n_comps=4, device="cpu", probe_blocks=0)
    pf.tl.rank_screen(
        adata, ranks=[2, 4], method="both", n_splits=2, min_r=0.30, seed=0, device="cpu"
    )

    params = adata.uns["pf_rank_screen"]["params"]
    assert params["family"] == "binomial" and params["link"] == "cloglog"
    assert params["count_split"] is None
    rtbl = pf.get.rank_screen_table(adata)
    assert rtbl.loc[2, "n_glm_pass"] >= 1
    assert rtbl.loc[2, "n_cross_split_pass"] == 2.0
    assert rtbl.loc[4, "n_cross_split_pass"] == 2.0
    assert adata.uns["pf_rank_screen"]["cross_split_plateau_rank"] == 2

    with pytest.raises(ValueError, match="count_split"):
        pf.tl.rank_screen(adata, ranks=[2, 3], count_split=0.5, device="cpu")


# --------------------------------------------------------------------------
# Validation & error-handling tests
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def _small_nb_adata():
    rng = np.random.default_rng(1)
    adata = ad.AnnData(X=sparse.csr_matrix(rng.poisson(1.5, size=(40, 15)).astype(np.float32)))
    pf.pp.residual_null(adata, model="nb", depth_bins=4, device="cpu")
    pf.tl.pca(adata, n_comps=4, device="cpu", probe_blocks=0)
    return adata


@pytest.mark.parametrize("kwargs,match", [
    pytest.param({"ranks": [1, 2]}, ">= 2", id="rank-lt-2"),
    pytest.param({"ranks": [2, 5], "count_split": False}, "exceeds", id="rank-gt-pca"),
    pytest.param({"ranks": [2, 4], "method": "bogus"}, "method must be one of", id="bad-method"),
    pytest.param(
        {"ranks": [2, 4], "contrast": "bogus"}, "contrast must be one of", id="bad-contrast"
    ),
    pytest.param({"ranks": [2, 4], "count_split": 1.5}, "count_split", id="bad-count-split"),
    pytest.param(
        {"ranks": [2, 4], "method": "cross_split", "keep_fits": True}, "keep_fits", id="cs-fits"
    ),
    pytest.param(
        {"ranks": [2, 4], "method": "cross_split", "n_splits": 0}, "n_splits", id="cs-n-splits"
    ),
    pytest.param({"ranks": [2, 4], "method": "cross_split", "min_r": 1.0}, "min_r", id="cs-min-r"),
    pytest.param(
        {"ranks": [2, 25], "method": "cross_split"}, r"2 \* max", id="cs-too-few-cells"
    ),
    pytest.param(
        {"ranks": [2, 20], "method": "cross_split"}, "exceeds n_vars", id="cs-rank-gt-vars"
    ),
])
def test_rank_screen_validation_errors(_small_nb_adata, kwargs, match):
    with pytest.raises(ValueError, match=match):
        pf.tl.rank_screen(_small_nb_adata, device="cpu", **kwargs)


def test_core_and_accessor_validation_errors():
    rng = np.random.default_rng(0)
    X = rng.poisson(1.0, size=(20, 10)).astype(np.float32)
    A = rng.standard_normal((20, 2))

    core_cases = [
        ("mode", lambda: _screen.glm_hits(X, A, mode="bad", device="cpu")),
        ("test", lambda: _screen.glm_hits(X, A, test="bad", device="cpu")),
        ("cells", lambda: _screen.glm_hits(X, A[:10], device="cpu")),
        ("rows", lambda: _screen.glm_hits(X, A, covariates=np.ones(10), device="cpu")),
        ("rank-deficient", lambda: _screen.glm_hits(
            X, np.c_[A[:, 0], A[:, 0]], mode="joint", device="cpu"
        )),
        ("pole", lambda: _screen.top_feature_indices(np.ones((2, 5)), pole="neg")),
        ("2D", lambda: _screen.top_feature_indices(np.ones(5))),
        ("at least 2", lambda: _screen.top_feature_indices(np.ones((2, 5)), top_n=1)),
        ("non-negative", lambda: _screen.effective_rank(np.eye(4), noise_floor=-1.0)),
        ("2D", lambda: _screen.loading_coherence_null(np.ones(5))),
        ("2D", lambda: _screen.build_knn_graph(np.ones(5), use_gpu=False)),
        (">= 1", lambda: _screen.build_knn_graph(A, n_neighbors=0, use_gpu=False)),
        ("square", lambda: _screen.row_normalize_graph(sparse.eye(5, 6))),
        ("shape", lambda: _screen.knn_coherence(A, sparse.eye(10), use_gpu=False)),
        ("previous rank", lambda: _screen.match_previous_rank(np.ones((10, 3)), np.ones((10, 2)))),
        ("row count", lambda: _screen.match_previous_rank(np.ones((10, 2)), np.ones((9, 2)))),
        ("2-D", lambda: _screen.cross_project_activities(X, np.ones(10), np.eye(2))),
        ("score_to_activity", lambda: _screen.cross_project_activities(
            X, np.ones((2, 10)), np.eye(3)
        )),
        ("2-D", lambda: _screen.cross_split_match(np.ones(10), A, A, A)),
        ("incompatible", lambda: _screen.cross_split_match(A, A, A[:, :1], A)),
    ]
    for match, fn in core_cases:
        with pytest.raises(ValueError, match=match):
            fn()

    adata = ad.AnnData(X=sparse.csr_matrix(X))
    adata.obs["bad_cov"] = np.r_[np.nan, np.zeros(19)]
    for exc, match, fn in [
        (KeyError, "tl.gica", lambda: pf.tl.gica_screen(adata, device="cpu")),
        (KeyError, "tl.rank_screen", lambda: pf.get.rank_screen_table(adata)),
        (ValueError, "scope", lambda: pf.get.rank_screen_table(adata, scope="bad")),
        (KeyError, "not found", lambda: pf.get.screen_table(adata, key="missing")),
        (KeyError, "tl.rank_screen", lambda: pf.pl.rank_screen(adata)),
    ]:
        with pytest.raises(exc, match=match):
            fn()

    adata.uns["pf_gica"] = {"params": {"use_key": "pf_pca"}}
    adata.obsm["X_pf_gica"] = A
    adata.varm["pf_gica_loadings"] = np.ones((10, 2))
    for exc, match, fn in [
        (KeyError, "tl.gica_screen", lambda: pf.get.screen_table(adata)),
        (KeyError, "tl.rank_screen", lambda: pf.get.screen_table(adata, rank=2)),
        (KeyError, "missing_cov", lambda: pf.tl.gica_screen(
            adata, covariates_key="missing_cov", residual_key=None, device="cpu"
        )),
        (ValueError, "non-finite", lambda: pf.tl.gica_screen(
            adata, covariates_key="bad_cov", residual_key=None, device="cpu"
        )),
        (KeyError, "tl.pca", lambda: pf.tl.gica_screen(adata, residual_key=None, device="cpu")),
    ]:
        with pytest.raises(exc, match=match):
            fn()

    adata.varm["pf_pca_components"] = np.ones((10, 2))
    adata.uns["bad_screen"] = {"screen": {}, "per_rank": {"2": {}}, "summary": {}, "ranks": [2]}
    for match, fn in [
        ("tl.pca", lambda: pf.tl.gica_screen(adata, residual_key=None, device="cpu")),
        ("obsp", lambda: pf.tl.gica_screen(
            adata, neighbors_key="missing_knn", residual_key=None, device="cpu"
        )),
        ("unrecognized", lambda: pf.get.screen_table(adata, key="bad_screen")),
        ("available ranks", lambda: pf.get.screen_table(adata, key="bad_screen", rank=9)),
        ("no GLM or cross-split", lambda: pf.pl.rank_screen(adata, key="bad_screen")),
    ]:
        with pytest.raises(KeyError, match=match):
            fn()


# --------------------------------------------------------------------------
# GPU parity tests
# --------------------------------------------------------------------------

@requires_gpu
def test_screen_gpu_matches_cpu():
    adata, _, _ = _planted_nb_adata(seed=3, n=400, N=300, r=3)
    pf.pp.residual_null(adata, model="nb", depth_bins=6, device="cpu")
    pf.tl.pca(adata, n_comps=5, device="cpu", probe_blocks=0)
    pf.tl.gica(adata, n_comps=4, device="cpu")

    cpu = pf.tl.gica_screen(adata, device="cpu", n_random=40, seed=0, copy=True)
    gpu = pf.tl.gica_screen(adata, device="gpu", n_random=40, seed=0, copy=True)
    tc, tg = pf.get.screen_table(cpu), pf.get.screen_table(gpu)

    np.testing.assert_array_equal(tc["glm_n_hits"], tg["glm_n_hits"])
    for col, tol in (
        ("merge_effective_rank", 1e-4),
        ("loading_coherence", 1e-5),
        ("loading_coherence_z", 1e-4),
        ("split_max_abs_r", 1e-6),
        ("knn_coherence", 1e-4),
    ):
        np.testing.assert_allclose(tc[col], tg[col], rtol=tol, atol=tol, equal_nan=True)


@requires_gpu
def test_rank_screen_gpu_matches_cpu():
    adata, _, _ = _planted_nb_adata(seed=19, n=400, N=200, r=4)
    pf.pp.residual_null(adata, model="nb", clip="auto", depth_bins=6, device="cpu")
    cpu = pf.tl.rank_screen(
        adata, ranks=[2, 4, 6], method="both", n_splits=2, seed=0, device="cpu", copy=True
    )
    gpu = pf.tl.rank_screen(
        adata, ranks=[2, 4, 6], method="both", n_splits=2, seed=0, device="gpu", copy=True
    )
    tc, tg = pf.get.rank_screen_table(cpu), pf.get.rank_screen_table(gpu)
    np.testing.assert_array_equal(tc["n_glm_pass"], tg["n_glm_pass"])
    np.testing.assert_allclose(tc["median_glm_hits"], tg["median_glm_hits"], rtol=0.05, atol=2.0)
    np.testing.assert_allclose(tc["n_cross_split_pass"], tg["n_cross_split_pass"], atol=1e-6)
    np.testing.assert_allclose(
        tc["median_cross_split_r"], tg["median_cross_split_r"], rtol=1e-3, atol=1e-3
    )
