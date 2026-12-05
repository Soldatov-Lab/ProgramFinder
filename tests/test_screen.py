"""Tests for ICA rank screening: GLM hits (cuglm), merging, splitting, kNN coherence."""

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

import programfinder as pf
from programfinder import _screen
from programfinder._backend import gpu_available

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="no CUDA device")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _planted_nb_adata(seed=0, n=800, N=600, r=4):
    """Four biological programs on NB/Poisson counts.

    Programs are arranged in two loosely co-occurring pairs (0+1 and 2+3) so
    that under-factorising at r=2 genuinely merges paired programs into the
    leading 2 PCs, exact r=4 cleanly separates all four, and over-factorising
    at r=6 adds genuine noise / salt-and-pepper components.
    """
    rng = np.random.default_rng(seed)
    L = np.zeros((n, r), dtype=np.float64)
    F = np.zeros((N, r), dtype=np.float64)
    block_genes = 25
    # Two broad cell states (halves), each hosting two distinct sub-programs
    # that co-occur in part of the half and act independently elsewhere.
    half = n // 2
    for k in range(r):
        if r == 4:
            base = 0 if k < 2 else half
            # Shared core of 1/4 cells + sub-program-specific 1/4 cells
            core = np.arange(base, base + half // 3)
            spec_lo = base + half // 3 + (k % 2) * (half // 3)
            spec = np.arange(spec_lo, min(spec_lo + half // 3, base + half))
            cells = np.concatenate([core, spec])
            L[cells, k] = 1.0
        else:
            lo_c, hi_c = k * (n // r), (k + 1) * (n // r)
            L[lo_c:hi_c, k] = 1.0
        lo_g, hi_g = k * block_genes, (k + 1) * block_genes
        F[lo_g:hi_g, k] = rng.uniform(1.0, 1.5, block_genes)
    depth = rng.lognormal(2.5, 0.25, n)
    eta = np.clip(-2.8 + 1.1 * (L @ F.T), -10.0, 4.0)
    rate = np.exp(eta) * depth[:, None]
    counts = sparse.csr_matrix(rng.poisson(rate).astype(np.float32))
    adata = ad.AnnData(X=counts)
    adata.obs["depth"] = depth
    adata.obs["donor"] = rng.choice(["d0", "d1", "d2"], size=n)
    adata.obs_names = [f"cell{i}" for i in range(n)]
    adata.var_names = [f"g{j}" for j in range(N)]
    return adata, L, F


# --------------------------------------------------------------------------
# Unit tests: 1. BH & GLM hits (cuglm)
# --------------------------------------------------------------------------

def test_bh_adjust_matches_exact_and_preserves_nans():
    p = np.array([0.001, 0.04, 0.03, np.nan, 0.8])
    q = _screen.bh_adjust(p)
    assert np.isnan(q[3])
    # m = 4 finite values: sorted [0.001, 0.03, 0.04, 0.8] -> [0.004, 0.06, 0.0533, 0.8]
    # cumulative min from right -> [0.004, 0.053333..., 0.053333..., 0.8]
    np.testing.assert_allclose(q[[0, 2, 1, 4]], [0.004, 0.16 / 3.0, 0.16 / 3.0, 0.8], rtol=1e-12)
    assert np.isnan(_screen.bh_adjust([np.nan, np.nan])).all()


@pytest.mark.parametrize("mode,test", [
    ("marginal", "lrt"),
    ("marginal", "wald"),
    ("joint", "wald"),
    ("joint", "lrt"),
])
def test_glm_hits_nb_detects_planted_and_rejects_noise(mode, test):
    rng = np.random.default_rng(7)
    n, N = 400, 150
    a0 = rng.standard_normal(n)
    a1 = rng.standard_normal(n)
    noise = rng.standard_normal(n)
    beta = np.zeros((N, 2))
    beta[:25, 0] = 0.9
    beta[25:50, 1] = -0.9
    sf = rng.lognormal(0.0, 0.3, n)
    sf /= sf.mean()
    mu = np.exp(-0.5 + np.column_stack([a0, a1]) @ beta.T) * sf[:, None]
    counts = sparse.csr_matrix(rng.poisson(mu).astype(np.float32))
    activities = np.column_stack([a0, a1, noise])

    res = _screen.glm_hits(
        counts,
        activities,
        family="nb",
        dispersion=np.full(N, 0.1),
        size_factors=sf,
        mode=mode,
        test=test,
        alpha=0.05,
        min_hits=5,
        device="cpu",
    )
    assert res["n_hits"][0] >= 15
    assert res["n_hits"][1] >= 15
    assert res["n_hits"][2] < 5
    np.testing.assert_array_equal(res["pass_mask"], [True, True, False])


def test_glm_hits_controls_for_covariates():
    rng = np.random.default_rng(11)
    n = 400
    batch = (np.arange(n) >= n // 2).astype(np.float64)
    prog = rng.standard_normal(n)
    # Genes 0..29 depend only on batch; genes 30..59 depend on prog.
    eta = -0.5 + np.outer(batch, np.r_[np.full(30, 1.2), np.zeros(70)])
    eta += np.outer(prog, np.r_[np.zeros(30), np.full(30, 0.9), np.zeros(40)])
    counts = sparse.csr_matrix(rng.poisson(np.exp(eta)).astype(np.float32))
    # IC0 is pure batch (slightly jittered so full rank with batch), IC1 is prog
    batch_ic = batch + 0.05 * rng.standard_normal(n)
    acts = np.column_stack([batch_ic, prog])

    uncontrolled = _screen.glm_hits(counts, acts, family="poisson", device="cpu")
    controlled = _screen.glm_hits(counts, acts, family="poisson", covariates=batch, device="cpu")
    assert uncontrolled["n_hits"][0] >= 20
    assert controlled["n_hits"][0] < 5
    assert controlled["n_hits"][1] >= 20


def test_glm_hits_binomial_cloglog_for_atac():
    rng = np.random.default_rng(13)
    n, N = 500, 120
    depth = rng.lognormal(0.0, 0.3, n)
    sf = depth / depth.mean()
    sig = rng.standard_normal(n)
    noise = rng.standard_normal(n)
    beta = np.r_[np.full(30, 1.0), np.zeros(N - 30)]
    eta = -2.0 + np.log(sf)[:, None] + np.outer(sig, beta)
    p = -np.expm1(-np.exp(eta))
    # Include some counts > 1 to confirm binarization before binomial GLM
    Y = sparse.csr_matrix((rng.random((n, N)) < p).astype(np.float32) * 2.0)

    res = _screen.glm_hits(
        Y,
        np.column_stack([sig, noise]),
        family="binomial",
        link="cloglog",
        size_factors=sf,
        device="cpu",
    )
    assert res["n_hits"][0] >= 15
    assert res["n_hits"][1] < 5
    np.testing.assert_array_equal(res["pass_mask"], [True, False])


# --------------------------------------------------------------------------
# Unit tests: 2. Merging (effective rank + loading coherence)
# --------------------------------------------------------------------------

def test_effective_rank_analytic_blocks():
    m = 30
    # 1 pure module with uniform correlation 0.25 -> excess above 1 is rank 1
    C1 = np.full((m, m), 0.25)
    np.fill_diagonal(C1, 1.0)
    assert _screen.effective_rank(C1, n_obs=2000, noise_floor="mp") == pytest.approx(1.0, abs=1e-12)

    # 2 equal uncorrelated modules of 15 genes each -> excess rank 2
    blk = np.full((15, 15), 0.25)
    np.fill_diagonal(blk, 1.0)
    C2 = np.block([[blk, np.zeros((15, 15))], [np.zeros((15, 15)), blk]])
    assert _screen.effective_rank(C2, n_obs=2000, noise_floor="mp") == pytest.approx(2.0, abs=1e-12)

    # Identity (pure noise) -> NaN above MP floor, m at floor=0
    assert np.isnan(_screen.effective_rank(np.eye(m), n_obs=2000, noise_floor="mp"))
    assert _screen.effective_rank(np.eye(m), noise_floor=0.0) == pytest.approx(float(m), rel=1e-12)


def test_merge_effective_rank_separates_pure_unipolar_bipolar_and_noise():
    rng = np.random.default_rng(21)
    n, N = 1500, 120
    zA = rng.standard_normal(n)
    zB = rng.standard_normal(n)
    X = rng.standard_normal((n, N))
    X[:, 0:30] += 1.2 * zA[:, None]       # Module A
    X[:, 30:60] += 1.2 * zB[:, None]      # Module B (independent of A)
    # Genes 60..119 are pure noise

    loadings = np.zeros((4, N))
    loadings[0, 0:30] = 1.0               # IC0: pure module A
    loadings[1, 0:15] = 1.0               # IC1: unipolar merge (A + B positive)
    loadings[1, 30:45] = 1.0
    loadings[2, 0:15] = 1.0               # IC2: bipolar merge (A positive, B negative)
    loadings[2, 30:45] = -1.0
    loadings[3, 60:90] = 1.0              # IC3: pure noise genes

    res = _screen.merge_effective_rank(loadings, X, top_n=30, use_gpu=False)
    er = res["effective_rank"]
    assert er[0] == pytest.approx(1.0, abs=0.15)
    assert er[1] > 1.85
    assert er[2] > 1.85
    assert np.isnan(er[3])


def test_loading_coherence_separates_pure_merged_and_noise():
    rng = np.random.default_rng(23)
    N, d = 300, 20
    # Background genes point in random directions in R^d
    V = rng.standard_normal((N, d)) * 0.25
    uA = np.zeros(d)
    uA[0] = 1.0
    uB = np.zeros(d)
    uB[1] = 1.0
    V[0:30] = uA[None, :] + 0.1 * rng.standard_normal((30, d))
    V[30:60] = uB[None, :] + 0.1 * rng.standard_normal((30, d))

    loadings = np.zeros((3, N))
    loadings[0, 0:30] = 1.0               # pure module A
    loadings[1, 0:15] = 1.0               # merged A + B
    loadings[1, 30:45] = 1.0
    loadings[2, 100:130] = 1.0            # random background genes

    null = _screen.loading_coherence_null(V, top_n=30, n_random=100, seed=5, use_gpu=False)
    res_inline = _screen.loading_coherence(
        loadings, V, top_n=30, n_random=100, seed=5, use_gpu=False
    )
    res_cached = _screen.loading_coherence(
        loadings, V, top_n=30, null=null, use_gpu=False
    )
    np.testing.assert_allclose(res_inline["coherence_z"], res_cached["coherence_z"])
    # Pure > Merged > Noise, and noise z sits near 0
    assert res_inline["coherence"][0] > 0.8
    assert res_inline["coherence"][0] > res_inline["coherence"][1] + 0.25
    assert res_inline["coherence"][1] > res_inline["coherence"][2] + 0.1
    assert abs(res_inline["coherence_z"][2]) < 3.0


# --------------------------------------------------------------------------
# Unit tests: 3. Splitting (cell activity correlation)
# --------------------------------------------------------------------------

def test_activity_splitting():
    rng = np.random.default_rng(31)
    n = 500
    a0 = rng.standard_normal(n)
    a1 = a0 + 0.25 * rng.standard_normal(n)    # positive split copy of a0
    a2 = -a0 + 0.35 * rng.standard_normal(n)   # anti-correlated copy of a0
    a3 = rng.standard_normal(n)                # independent
    res = _screen.activity_splitting(np.column_stack([a0, a1, a2, a3]), split_r=0.5)
    assert res["partner_r"][0] > 0.9
    assert res["partner_r"][1] > 0.9
    assert res["partner_r"][2] < -0.8
    assert res["max_abs_r"][2] > 0.8
    assert res["max_abs_r"][3] < 0.2
    np.testing.assert_array_equal(res["partner"][:3], [1, 0, 0])
    np.testing.assert_array_equal(res["split_mask"], [True, True, True, False])

    # Single-component edge case
    one = _screen.activity_splitting(a0[:, None], split_r=0.5)
    np.testing.assert_array_equal(one["max_abs_r"], [0.0])
    np.testing.assert_array_equal(one["partner_r"], [0.0])
    np.testing.assert_array_equal(one["partner"], [-1])
    np.testing.assert_array_equal(one["split_mask"], [False])


def test_match_previous_rank_identifies_new_and_carried_ics():
    rng = np.random.default_rng(37)
    n = 400
    a0 = rng.standard_normal(n)
    a1 = rng.standard_normal(n)
    prev = np.column_stack([a0, a1])
    # Next rank permutes carried-over ICs, adds one split of a0 and one orthogonal new IC
    split_new = a0 + 0.3 * rng.standard_normal(n)
    ortho_new = rng.standard_normal(n)
    curr = np.column_stack([ortho_new, a1, split_new, a0])

    step = _screen.match_previous_rank(prev, curr)
    np.testing.assert_array_equal(step["is_new"], [True, False, True, False])
    np.testing.assert_array_equal(step["prev_match"], [-1, 1, -1, 0])
    assert step["prev_match_r"][1] > 0.999
    assert step["prev_match_r"][3] > 0.999
    assert np.isnan(step["prev_match_r"][0]) and np.isnan(step["prev_match_r"][2])
    assert step["prev_max_abs_r"][0] < 0.2   # orthogonal new direction
    assert step["prev_max_abs_r"][2] > 0.9   # split of previous a0


# --------------------------------------------------------------------------
# Unit tests: 4. kNN coherence (salt-and-pepper)
# --------------------------------------------------------------------------

def test_knn_coherence_identifies_salt_and_pepper_and_removes_self_loops():
    rng = np.random.default_rng(41)
    n = 400
    # Two clean clusters along x0, plus continuous gradient along x1
    emb = np.vstack([
        rng.normal(loc=[-4.0, 0.0], scale=0.6, size=(n // 2, 2)),
        rng.normal(loc=[+4.0, 0.0], scale=0.6, size=(n // 2, 2)),
    ])
    cluster_ic = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    grad_ic = emb[:, 1]
    salt_pepper = rng.standard_normal(n)
    spike = np.zeros(n)
    spike[0] = 10.0

    W = _screen.build_knn_graph(emb, n_neighbors=15, use_gpu=False)
    assert W.diagonal().sum() == 0.0
    np.testing.assert_allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0)

    acts = np.column_stack([cluster_ic, grad_ic, salt_pepper, spike])
    res = _screen.knn_coherence(acts, W, knn_min=0.15, use_gpu=False)
    assert res["coherence"][0] > 0.9
    assert res["coherence"][1] > 0.7
    assert abs(res["coherence"][2]) < 0.15
    assert abs(res["coherence"][3]) < 0.15
    np.testing.assert_array_equal(res["salt_and_pepper"], [False, False, True, True])

    # Self-loops in a caller-supplied graph must be zeroed so a spike still scores ~0
    W_with_self = W + sparse.eye(n, format="csr")
    W_norm = _screen.row_normalize_graph(W_with_self)
    res_norm = _screen.knn_coherence(acts, W_norm, knn_min=0.15, use_gpu=False)
    np.testing.assert_allclose(res_norm["coherence"], res["coherence"])


# --------------------------------------------------------------------------
# End-to-end AnnData API tests
# --------------------------------------------------------------------------

def test_end_to_end_gica_screen_rank_screen_h5ad_and_plot(tmp_path):
    adata, _, _ = _planted_nb_adata(seed=0, n=600, N=400, r=4)
    pf.pp.residual_null(adata, model="nb", depth_key="depth", depth_bins=8, device="cpu")
    pf.tl.pca(adata, n_comps=8, device="cpu", probe_blocks=0)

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

    # Multi-rank screen (count-split GLM-hit plateau) across under/exact/over ranks
    pf.tl.rank_screen(
        adata,
        ranks=[2, 4, 6],
        device="cpu",
        keep_fits=True,
        covariates_key="donor",
    )
    rtbl = pf.get.rank_screen_table(adata)
    assert list(rtbl.index) == [2, 4, 6]
    assert rtbl.index.name == "rank"
    assert {"n_glm_pass", "frac_glm_pass", "median_glm_hits"} <= set(rtbl.columns)
    assert adata.uns["pf_rank_screen"]["n_plateau_programs"] == 4
    assert adata.uns["pf_rank_screen"]["plateau_rank"] == 4

    # Under-factorised r=2 has <=2 passing ICs; exact r=4 passes all 4;
    # over-factorised r=6 plateaus at 4 while the 2 newly added noise ICs fail.
    assert rtbl.loc[2, "n_glm_pass"] <= 2
    assert rtbl.loc[4, "n_glm_pass"] == 4
    assert rtbl.loc[6, "n_glm_pass"] == 4
    per4 = pf.get.screen_table(adata, key="pf_rank_screen", rank=4)
    per6 = pf.get.screen_table(adata, key="pf_rank_screen", rank=6)
    assert int(per6.loc[per6["is_new"], "glm_n_hits"].max()) < 5

    # Per-IC inspection for a specific rank, new-IC tracking, and keep_fits artifacts
    assert len(per4) == 4
    assert {"is_new", "prev_match", "prev_match_r", "prev_max_abs_r"} <= set(per4.columns)
    assert int(per4["is_new"].sum()) == 2
    assert int(per6["is_new"].sum()) == 2
    new_tbl = pf.get.rank_screen_table(adata, scope="new")
    all_tbl = pf.get.rank_screen_table(adata, scope="all")
    np.testing.assert_array_equal(new_tbl["n_new"], [2, 2, 2])
    assert new_tbl.loc[6, "new_n_glm_pass"] == 0
    assert "n_new" not in all_tbl.columns and "n_glm_pass" not in new_tbl.columns
    assert "X_pf_rank_screen_r4" in adata.obsm
    assert "pf_rank_screen_r4_loadings" in adata.varm

    # copy=True leaves input untouched
    out = pf.tl.rank_screen(adata, ranks=[3, 4], key_added="copied_screen",
                            device="cpu", copy=True)
    assert "copied_screen" in out.uns and "copied_screen" not in adata.uns

    # Precomputed neighbors_key works on gica_screen
    W = _screen.build_knn_graph(adata.obsm["X_pf_pca"], n_neighbors=12, use_gpu=False)
    adata.obsp["connectivities"] = W
    pf.tl.gica_screen(adata, neighbors_key="connectivities", device="cpu", n_random=20)
    assert adata.uns["pf_gica"]["screen"]["params"]["neighbors_key"] == "connectivities"

    # h5ad round-trip
    h5 = tmp_path / "screened.h5ad"
    adata.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    pd_orig = pf.get.rank_screen_table(adata)
    pd_reloaded = pf.get.rank_screen_table(reloaded)
    np.testing.assert_allclose(pd_orig.to_numpy(dtype=float), pd_reloaded.to_numpy(dtype=float),
                               equal_nan=True)

    # Plotting smoke test (GLM-hit plateau figure)
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    png = tmp_path / "rank_screen.png"
    fig = pf.pl.rank_screen(adata, save=png)
    assert png.exists() and png.stat().st_size > 0
    plt.close(fig)


def test_rank_screen_bernoulli_atac_auto_binomial_cloglog():
    rng = np.random.default_rng(51)
    n, N = 500, 300
    frags = rng.integers(800, 4000, n).astype(np.float64)
    sf = frags / frags.mean()
    # Two disjoint clusters activating 40 peaks each
    c0 = (np.arange(n) < n // 2).astype(np.float64)
    c1 = 1.0 - c0
    eta = -2.4 + np.log(sf)[:, None]
    eta[:, :40] += 1.6 * c0[:, None]
    eta[:, 40:80] += 1.6 * c1[:, None]
    p = -np.expm1(-np.exp(eta))
    X = sparse.csr_matrix((rng.random((n, N)) < p).astype(np.float32))
    adata = ad.AnnData(X=X)
    adata.obs["frags"] = frags

    pf.pp.residual_null(adata, model="bernoulli", depth_key="frags", depth_bins=6, device="cpu")
    pf.tl.pca(adata, n_comps=4, device="cpu", probe_blocks=0)
    pf.tl.rank_screen(adata, ranks=[2, 4], device="cpu")

    params = adata.uns["pf_rank_screen"]["params"]
    assert params["family"] == "binomial"
    assert params["link"] == "cloglog"
    rtbl = pf.get.rank_screen_table(adata)
    assert rtbl.loc[2, "n_glm_pass"] >= 1


def test_rank_screen_validation_errors():
    adata, _, _ = _planted_nb_adata(seed=1, n=200, N=150, r=2)
    pf.pp.residual_null(adata, model="nb", depth_bins=6, device="cpu")
    pf.tl.pca(adata, n_comps=4, device="cpu", probe_blocks=0)
    with pytest.raises(ValueError, match=">= 2"):
        pf.tl.rank_screen(adata, ranks=[1, 2], device="cpu")
    with pytest.raises(ValueError, match="exceeds"):
        pf.tl.rank_screen(adata, ranks=[2, 5], count_split=False, device="cpu")
    with pytest.raises(KeyError, match="tl.rank_screen"):
        pf.get.rank_screen_table(adata)


# --------------------------------------------------------------------------
# GPU parity test
# --------------------------------------------------------------------------

@requires_gpu
def test_screen_gpu_matches_cpu():
    adata, _, _ = _planted_nb_adata(seed=3, n=400, N=300, r=3)
    pf.pp.residual_null(adata, model="nb", depth_bins=6, device="cpu")
    pf.tl.pca(adata, n_comps=5, device="cpu", probe_blocks=0)
    pf.tl.gica(adata, n_comps=4, device="cpu")

    cpu = pf.tl.gica_screen(adata, device="cpu", n_random=40, seed=0, copy=True)
    gpu = pf.tl.gica_screen(adata, device="gpu", n_random=40, seed=0, copy=True)
    tc = pf.get.screen_table(cpu)
    tg = pf.get.screen_table(gpu)

    np.testing.assert_array_equal(tc["glm_n_hits"], tg["glm_n_hits"])
    np.testing.assert_allclose(tc["merge_effective_rank"], tg["merge_effective_rank"],
                               rtol=1e-4, atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(tc["loading_coherence"], tg["loading_coherence"],
                               rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(tc["loading_coherence_z"], tg["loading_coherence_z"],
                               rtol=1e-4, atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(tc["split_max_abs_r"], tg["split_max_abs_r"],
                               rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tc["knn_coherence"], tg["knn_coherence"],
                               rtol=1e-4, atol=1e-4)


# --------------------------------------------------------------------------
# Count-splitting (double-dipping elimination)
# --------------------------------------------------------------------------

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

    with pytest.raises(ValueError, match="count_split"):
        _screen.binomial_count_split(sp, 1.0)
    with pytest.raises(ValueError, match="count_split"):
        _screen.binomial_count_split(sp, True)
    with pytest.raises(ValueError, match="integer"):
        _screen.binomial_count_split(dense + 0.25, 0.5)
    with pytest.raises(ValueError, match="integer"):
        _screen.binomial_count_split(dense - 1.0, 0.5)


def test_rank_screen_count_split_kills_pure_noise_and_keeps_planted_programs(tmp_path):
    # 1. Pure Poisson noise: count-split eliminates double-dipping (0 passing ICs)
    rng = np.random.default_rng(11)
    x_null = sparse.csr_matrix(rng.poisson(1.0, size=(300, 150)).astype(np.float32))
    ad_null = ad.AnnData(X=x_null)
    pf.pp.residual_null(ad_null, model="nb", depth_bins=6, device="cpu")
    pf.tl.rank_screen(ad_null, ranks=[3, 5], count_split=0.5, seed=0, device="cpu")
    t5 = pf.get.screen_table(ad_null, key="pf_rank_screen", rank=5)
    assert int(t5["glm_n_hits"].median()) <= 1
    assert int(t5["glm_pass"].sum()) == 0

    # 2. Planted 4-program NB dataset with default rank_screen (GLM plateau + auto count_split)
    adata, _, _ = _planted_nb_adata(seed=13, n=600, N=300, r=4)
    pf.pp.residual_null(adata, model="nb", clip="auto", depth_bins=8, device="cpu")
    pf.tl.pca(adata, n_comps=6, device="cpu", probe_blocks=0)
    pca_before = adata.obsm["X_pf_pca"].copy()

    pf.tl.rank_screen(adata, ranks=[2, 4, 6], seed=0, device="cpu")
    # Full-count PCA on adata must remain untouched
    np.testing.assert_array_equal(adata.obsm["X_pf_pca"], pca_before)
    assert adata.uns["pf_rank_screen"]["params"]["count_split"] == 0.5
    assert adata.uns["pf_rank_screen"]["n_plateau_programs"] == 4
    assert adata.uns["pf_rank_screen"]["plateau_rank"] == 4

    t4 = pf.get.screen_table(adata, key="pf_rank_screen", rank=4)
    t6_sig = pf.get.screen_table(adata, key="pf_rank_screen", rank=6)
    assert list(t4.columns) == [
        "glm_n_hits", "glm_pass", "is_new", "prev_match", "prev_match_r", "prev_max_abs_r"
    ]
    assert int(t4["glm_pass"].sum()) == 4
    assert int(t6_sig["glm_pass"].sum()) == 4
    assert int(t6_sig.loc[t6_sig["is_new"], "glm_n_hits"].max()) < 5

    # Default rank_screen plot (plateau) smoke test on GLM-only rank_screen
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plateau_png = tmp_path / "plateau.png"
    fig = pf.pl.rank_screen(adata, save=plateau_png)
    assert plateau_png.exists() and plateau_png.stat().st_size > 0
    plt.close(fig)

    # .h5ad round-trip
    out = tmp_path / "split_screen.h5ad"
    adata.write_h5ad(out)
    reloaded = ad.read_h5ad(out)
    assert reloaded.uns["pf_rank_screen"]["params"]["count_split"] == 0.5
    np.testing.assert_array_equal(
        pf.get.rank_screen_table(adata).values,
        pf.get.rank_screen_table(reloaded).values,
    )


def test_rank_screen_count_split_rejects_bernoulli():
    rng = np.random.default_rng(5)
    x = sparse.csr_matrix((rng.random((120, 80)) < 0.2).astype(np.float32))
    adata = ad.AnnData(X=x)
    adata.obs["depth"] = np.maximum(np.asarray(x.sum(axis=1)).ravel(), 1.0)
    pf.pp.residual_null(adata, model="bernoulli", depth_key="depth", depth_bins=6, device="cpu")
    with pytest.raises(ValueError, match="count_split"):
        pf.tl.rank_screen(adata, ranks=[2, 3], count_split=0.5, device="cpu")


@requires_gpu
def test_rank_screen_count_split_gpu_matches_cpu():
    adata, _, _ = _planted_nb_adata(seed=19, n=350, N=200, r=4)
    pf.pp.residual_null(adata, model="nb", clip="auto", depth_bins=6, device="cpu")
    cpu = pf.tl.rank_screen(adata, ranks=[2, 4, 6], seed=0, device="cpu", copy=True)
    gpu = pf.tl.rank_screen(adata, ranks=[2, 4, 6], seed=0, device="gpu", copy=True)
    tc = pf.get.rank_screen_table(cpu)
    tg = pf.get.rank_screen_table(gpu)
    np.testing.assert_array_equal(tc["n_glm_pass"], tg["n_glm_pass"])
    np.testing.assert_allclose(tc["median_glm_hits"], tg["median_glm_hits"], rtol=0.05, atol=2.0)


# --------------------------------------------------------------------------
# Cell-split cross-projection ICA
# --------------------------------------------------------------------------

def test_cross_project_activities_and_cross_split_match_unit():
    from programfinder import _pca
    from programfinder._basis import feature_ica

    adata, _, _ = _planted_nb_adata(seed=23, n=300, N=180, r=3)
    pf.pp.residual_null(adata, model="nb", depth_bins=6, device="cpu")
    op = _pca.CentredOperator(pf.pp.residual_operator(adata, device="cpu"))
    pca = _pca.randomized_pca(op, 3, oversample=16, n_power=12, seed=0, xp=np)
    fit = feature_ica(pca["scores"], pca["components"], contrast="jade", use_gpu=False, seed=0)

    # Exact self-projection must reproduce activities with |r| = 1
    proj_self = _screen.cross_project_activities(
        op, pca["components"], fit["score_to_activity"]
    )
    matched_self = _screen.cross_split_match(
        fit["activities"], fit["activities"], proj_self, proj_self
    )
    np.testing.assert_allclose(matched_self["r_sym"], np.ones(3), atol=1e-3)
    np.testing.assert_allclose(matched_self["r_min"], np.ones(3), atol=1e-3)

    # Permuted & noisy cross-split match orders descending by r_sym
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
    assert res["r_sym"][0] > 0.95
    assert res["r_sym"][1] > 0.90
    assert res["r_sym"][2] < 0.25
    np.testing.assert_array_equal(res["pairs"][0], [0, 1])
    np.testing.assert_array_equal(res["pairs"][1], [2, 0])


def test_rank_screen_cross_split_null_planted_and_both(tmp_path):
    # 1. Pure Poisson noise: 0 passing ICs under cross_split
    # (null subspace-overlap floor scales as ~sqrt(r / N); use n_half >= N/2 to stay in regime)
    rng = np.random.default_rng(31)
    x_null = sparse.csr_matrix(rng.poisson(1.0, size=(600, 600)).astype(np.float32))
    ad_null = ad.AnnData(X=x_null)
    pf.pp.residual_null(ad_null, model="nb", depth_bins=6, device="cpu")
    pf.tl.rank_screen(
        ad_null, ranks=[3, 5], method="cross_split", n_splits=2, min_r=0.30,
        seed=0, device="cpu",
    )
    assert ad_null.uns["pf_rank_screen"]["method"] == "cross_split"
    assert ad_null.uns["pf_rank_screen"]["n_plateau_programs"] == 0.0
    t_null = pf.get.rank_screen_table(ad_null)
    assert list(t_null.index) == [3, 5]
    assert np.all(t_null["n_cross_split_pass"].to_numpy() == 0.0)
    per5 = pf.get.screen_table(ad_null, key="pf_rank_screen", rank=5)
    assert {"cross_split_mean_r_sym", "cross_split_std_r_sym",
            "cross_split_mean_r_min", "cross_split_pass"} <= set(per5.columns)
    assert not per5["cross_split_pass"].any()

    # 2. Planted 4-program NB: standalone cross_split recovers plateau = 4
    adata, _, _ = _planted_nb_adata(seed=13, n=600, N=300, r=4)
    pf.pp.residual_null(adata, model="nb", clip="auto", depth_bins=8, device="cpu")
    pf.tl.rank_screen(
        adata, ranks=[2, 4, 6], method="cross_split", n_splits=2, min_r=0.30,
        seed=0, device="cpu", key_added="cs_only",
    )
    assert adata.uns["cs_only"]["n_plateau_programs"] == 4.0
    assert adata.uns["cs_only"]["plateau_rank"] == 4
    t_cs = pf.get.rank_screen_table(adata, key="cs_only")
    assert t_cs.loc[2, "n_cross_split_pass"] == 2.0
    assert t_cs.loc[4, "n_cross_split_pass"] == 4.0
    assert t_cs.loc[6, "n_cross_split_pass"] == 4.0

    # 3. Combined method="both": GLM and cross_split agree side by side
    pf.tl.rank_screen(
        adata, ranks=[2, 4, 6], method="both", n_splits=2, min_r=0.30,
        seed=0, device="cpu", key_added="both_screen",
    )
    spec_both = adata.uns["both_screen"]
    assert spec_both["method"] == "both"
    assert spec_both["n_plateau_programs"] == 4
    assert spec_both["plateau_rank"] == 4
    assert spec_both["n_cross_split_plateau_programs"] == 4.0
    assert spec_both["cross_split_plateau_rank"] == 4
    t_both = pf.get.rank_screen_table(adata, key="both_screen")
    assert {"n_glm_pass", "n_cross_split_pass", "median_cross_split_r"} <= set(t_both.columns)
    assert t_both.loc[4, "n_glm_pass"] == 4
    assert t_both.loc[4, "n_cross_split_pass"] == 4.0
    assert t_both.loc[6, "n_cross_split_pass"] == 4.0

    # Plotting smoke tests for both standalone cross_split (2 panels) and both (3 panels)
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_cs = pf.pl.rank_screen(adata, key="cs_only", save=tmp_path / "cs_only.png")
    assert len(fig_cs.axes) == 2
    assert (tmp_path / "cs_only.png").stat().st_size > 0
    plt.close(fig_cs)

    fig_both = pf.pl.rank_screen(adata, key="both_screen", save=tmp_path / "both.png")
    assert len(fig_both.axes) == 3
    assert (tmp_path / "both.png").stat().st_size > 0
    plt.close(fig_both)

    # .h5ad round-trip preserves both summaries
    h5 = tmp_path / "both_screen.h5ad"
    adata.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    np.testing.assert_allclose(
        pf.get.rank_screen_table(adata, key="both_screen").to_numpy(dtype=float),
        pf.get.rank_screen_table(reloaded, key="both_screen").to_numpy(dtype=float),
        equal_nan=True,
    )


def test_rank_screen_cross_split_bernoulli_atac():
    rng = np.random.default_rng(53)
    n, N = 600, 300
    frags = rng.integers(800, 4000, n).astype(np.float64)
    sf = frags / frags.mean()
    # Two orthogonal peak programs on disjoint cell subsets
    c0 = (np.arange(n) < n // 3).astype(np.float64)
    c1 = ((np.arange(n) >= n // 3) & (np.arange(n) < 2 * n // 3)).astype(np.float64)
    eta = np.full((n, N), -2.4) + np.log(sf)[:, None]
    eta[:, :45] += 1.8 * c0[:, None]
    eta[:, 45:90] += 1.8 * c1[:, None]
    p = -np.expm1(-np.exp(eta))
    X = sparse.csr_matrix((rng.random((n, N)) < p).astype(np.float32))
    adata = ad.AnnData(X=X)
    adata.obs["frags"] = frags

    pf.pp.residual_null(adata, model="bernoulli", depth_key="frags", depth_bins=6, device="cpu")
    pf.tl.rank_screen(
        adata, ranks=[2, 4], method="cross_split", n_splits=2, min_r=0.30,
        seed=0, device="cpu",
    )
    rtbl = pf.get.rank_screen_table(adata)
    assert rtbl.loc[2, "n_cross_split_pass"] == 2.0
    assert rtbl.loc[4, "n_cross_split_pass"] == 2.0
    assert adata.uns["pf_rank_screen"]["plateau_rank"] == 2


def test_rank_screen_cross_split_validation_errors():
    adata, _, _ = _planted_nb_adata(seed=1, n=40, N=60, r=2)
    pf.pp.residual_null(adata, model="nb", depth_bins=4, device="cpu")
    with pytest.raises(ValueError, match="method must be one of"):
        pf.tl.rank_screen(adata, ranks=[2, 4], method="bogus", device="cpu")
    with pytest.raises(ValueError, match="keep_fits"):
        pf.tl.rank_screen(adata, ranks=[2, 4], method="cross_split", keep_fits=True, device="cpu")
    with pytest.raises(ValueError, match="n_splits"):
        pf.tl.rank_screen(adata, ranks=[2, 4], method="cross_split", n_splits=0, device="cpu")
    with pytest.raises(ValueError, match="min_r"):
        pf.tl.rank_screen(adata, ranks=[2, 4], method="cross_split", min_r=1.0, device="cpu")
    with pytest.raises(ValueError, match="2 \\* max"):
        pf.tl.rank_screen(adata, ranks=[2, 25], method="cross_split", device="cpu")


@requires_gpu
def test_rank_screen_cross_split_gpu_matches_cpu():
    adata, _, _ = _planted_nb_adata(seed=19, n=400, N=200, r=4)
    pf.pp.residual_null(adata, model="nb", clip="auto", depth_bins=6, device="cpu")
    cpu = pf.tl.rank_screen(
        adata, ranks=[2, 4, 6], method="cross_split", n_splits=2, seed=0, device="cpu", copy=True
    )
    gpu = pf.tl.rank_screen(
        adata, ranks=[2, 4, 6], method="cross_split", n_splits=2, seed=0, device="gpu", copy=True
    )
    tc = pf.get.rank_screen_table(cpu)
    tg = pf.get.rank_screen_table(gpu)
    np.testing.assert_allclose(tc["n_cross_split_pass"], tg["n_cross_split_pass"], atol=1e-6)
    np.testing.assert_allclose(
        tc["median_cross_split_r"], tg["median_cross_split_r"], rtol=1e-3, atol=1e-3
    )
