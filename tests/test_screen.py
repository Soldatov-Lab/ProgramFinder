"""Tests for ICA rank screening: count-split GLM hits and cell-split cross-projection."""

from importlib.util import find_spec

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

import programfinder as pf
from programfinder import _screen
from programfinder._backend import gpu_available
from programfinder._residual import NBResidualOperator

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="no CUDA device")
requires_cuglm = pytest.mark.skipif(find_spec("cuglm") is None, reason="cuglm not installed")


# --------------------------------------------------------------------------
# Helpers & shared fixtures
# --------------------------------------------------------------------------

def _planted_count_adata(seed=0, n=600, N=300, r=4, phi=0.0):
    """Planted biological programs under Poisson (``phi=0``) or NB (``phi>0``) counts."""
    rng = np.random.default_rng(seed)
    L = np.zeros((n, r), dtype=np.float64)
    F = np.zeros((N, r), dtype=np.float64)
    block_cells = n // (r + 1)
    block_genes = min(25, N // r)
    for k in range(r):
        L[k * block_cells:(k + 1) * block_cells, k] = 1.0
        F[k * block_genes:(k + 1) * block_genes, k] = rng.uniform(1.1, 1.5, block_genes)
    depth = rng.lognormal(2.5, 0.25, n)
    mu = np.exp(np.clip(-2.8 + 1.1 * (L @ F.T), -10.0, 4.0)) * depth[:, None]
    if phi > 0.0:
        lam = rng.gamma(1.0 / phi, scale=mu * phi)
        X = rng.poisson(lam)
    else:
        X = rng.poisson(mu)
    adata = ad.AnnData(X=sparse.csr_matrix(X.astype(np.float32)))
    adata.obs["depth"] = depth
    adata.obs["donor"] = rng.choice(["d0", "d1", "d2"], size=n)
    adata.obs["score"] = rng.standard_normal(n)
    adata.obs["const_cat"] = "only"
    adata.obs_names = [f"cell{i}" for i in range(n)]
    adata.var_names = [f"g{j}" for j in range(N)]
    return adata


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


@pytest.fixture(scope="module")
def screened_both_adata():
    """Planted r=4 count dataset with residual null and method='both' screen (no tl.pca)."""
    adata = _planted_count_adata(seed=10, n=500, N=240, r=4)
    pf.pp.residual_null(adata, model="nb", clip=30, device="cpu")
    method = "both" if find_spec("cuglm") is not None else "cross_split"
    pf.tl.rank_screen(
        adata,
        ranks=[2, 4, 6],
        method=method,
        n_splits=2,
        min_r=0.35,
        seed=0,
        device="cpu",
    )
    return adata


# --------------------------------------------------------------------------
# Unit tests: 1. BH adjustment & Binomial count split
# --------------------------------------------------------------------------

def test_bh_adjust_exact_and_nans():
    p = np.array([0.001, 0.04, 0.03, np.nan, 0.8])
    q = _screen.bh_adjust(p)
    assert np.isnan(q[3])
    np.testing.assert_allclose(q[[0, 2, 1, 4]], [0.004, 0.16 / 3.0, 0.16 / 3.0, 0.8], rtol=1e-12)
    assert np.isnan(_screen.bh_adjust([np.nan, np.nan])).all()


def test_binomial_count_split_conservation_and_large_integers():
    rng = np.random.default_rng(7)
    X_sp = sparse.csr_matrix(rng.poisson(4.0, size=(80, 40)).astype(np.float32))
    xf, xt = _screen.binomial_count_split(X_sp, 0.5, seed=1)
    assert sparse.isspmatrix_csr(xf) and sparse.isspmatrix_csr(xt)
    np.testing.assert_array_equal((xf + xt).toarray(), X_sp.toarray().astype(np.int64))
    assert (xf.data >= 0).all() and (xt.data >= 0).all()

    # Exact integer conservation beyond float32's 2**24 precision limit (int32 & int64)
    mid = np.array([[2**25 + 1, 0], [2**25 + 3, 7]], dtype=np.int64)
    mf, mt = _screen.binomial_count_split(mid, 0.5, seed=2)
    assert mf.dtype == np.int32 and mt.dtype == np.int32
    np.testing.assert_array_equal(mf.astype(np.int64) + mt.astype(np.int64), mid)

    huge = np.array([[2**32 + 1, 0], [2**32 + 3, 7]], dtype=np.int64)
    hf, ht = _screen.binomial_count_split(huge, 0.5, seed=3)
    assert hf.dtype == np.int64 and ht.dtype == np.int64
    np.testing.assert_array_equal(hf + ht, huge)

    # Empty sparse matrix edge case
    empty = sparse.csr_matrix((10, 5), dtype=np.float32)
    ef, et = _screen.binomial_count_split(empty, 0.5, seed=0)
    assert ef.nnz == 0 and et.nnz == 0


# --------------------------------------------------------------------------
# Unit tests: 2. GLM hits (cuglm) against direct cuglm reference
# --------------------------------------------------------------------------

@requires_cuglm
@pytest.mark.parametrize("mode,test,dispersion", [
    ("marginal", "lrt", "glmgampoi"),
    ("marginal", "wald", "glmgampoi"),
    ("joint", "wald", "glmgampoi"),
    ("joint", "lrt", None),
])
def test_glm_hits_matches_direct_cuglm_reference(mode, test, dispersion):
    import cuglm

    rng = np.random.default_rng(1)
    n, N = 160, 40
    a0 = (np.arange(n) < n // 2).astype(np.float64)
    a1 = rng.standard_normal(n)
    mu = np.exp(-0.5 + 1.5 * a0[:, None] * (np.arange(N)[None, :] < 15))
    counts = rng.poisson(mu).astype(np.float64)
    counts[:, -1] = 0.0  # all-zero feature must be excluded cleanly
    A = np.column_stack([a0, a1])

    out = _screen.glm_hits(
        sparse.csr_matrix(counts), A, family="nb", dispersion=dispersion,
        mode=mode, test=test, alpha=0.05, min_hits=5, device="cpu",
    )
    assert out["test"] == (test or ("lrt" if mode == "marginal" else "wald"))
    assert out["n_hits"][0] >= 12 and out["pass_mask"][0]
    assert out["n_hits"][1] <= 2 and not out["pass_mask"][1]
    assert out["n_tested"][0] == N - 1

    # Verify exact agreement with direct cuglm.fit on standardized design
    A_std, _ = _screen._standardize_columns(A)
    X0 = np.ones((n, 1), dtype=np.float64)
    disp_arg = "glmgampoi" if dispersion is None else dispersion
    if mode == "marginal":
        null_res = cuglm.fit(counts, X0, family="nb", dispersion=disp_arg, device="cpu")
        fit0 = cuglm.fit(
            counts, np.column_stack([X0, A_std[:, 0]]),
            family="nb", dispersion=null_res.dispersion, device="cpu",
        )
        ref_p = fit0.lrt(X0)["pvalue"] if test == "lrt" else fit0.wald([0.0, 1.0])["pvalue"]
    else:
        full = cuglm.fit(
            counts, np.column_stack([X0, A_std]),
            family="nb", dispersion=disp_arg, device="cpu",
        )
        if test == "wald":
            ref_p = full.wald([0.0, 1.0, 0.0])["pvalue"]
        else:
            ref_p = full.lrt(np.column_stack([X0, A_std[:, 1]]))["pvalue"]
    ref_hits = int((_screen.bh_adjust(ref_p) <= 0.05).sum())
    assert out["n_hits"][0] == ref_hits


@requires_cuglm
def test_glm_hits_families_covariates_and_degenerate_ics():
    rng = np.random.default_rng(2)
    n, N = 140, 36
    sig = (np.arange(n) < n // 2).astype(np.float64)
    noise = rng.standard_normal(n)
    cov = rng.standard_normal(n)
    A = np.column_stack([sig, noise, np.full(n, 3.0)])  # 3rd IC constant -> 0 hits

    probs = 1.0 / (1.0 + np.exp(-(-1.8 + 2.4 * sig[:, None] * (np.arange(N)[None, :] < 16))))
    Y_bin = (rng.random((n, N)) < probs).astype(np.float32) * 3.0
    res_sp = _screen.glm_hits(
        sparse.csr_matrix(Y_bin), A, family="binomial", link="logit",
        covariates=cov, mode="marginal", test="lrt", device="cpu",
    )
    res_dn = _screen.glm_hits(
        Y_bin, A[:, :2], family="binomial", link="logit",
        covariates=cov, mode="joint", test="wald", device="cpu",
    )
    assert res_sp["n_hits"][0] >= 12 and res_sp["n_hits"][2] == 0
    assert res_dn["n_hits"][0] >= 12

    Y_g = 2.0 * sig[:, None] * (np.arange(N)[None, :] < 12) + rng.standard_normal((n, N))
    res_g = _screen.glm_hits(
        Y_g, A[:, :2], family="gaussian", mode="marginal", test="lrt", device="cpu",
    )
    assert res_g["n_hits"][0] >= 10 and res_g["n_hits"][1] <= 2

    A_col = np.column_stack([sig, cov])
    res_marg = _screen.glm_hits(
        Y_g, A_col, family="gaussian", covariates=cov, mode="marginal", test="wald", device="cpu",
    )
    assert res_marg["n_hits"][1] == 0
    with pytest.raises(ValueError, match="rank-deficient"):
        _screen.glm_hits(
            Y_g, A_col, family="gaussian", covariates=cov, mode="joint", test="wald", device="cpu",
        )


def test_import_cuglm_friendly_error_and_fail_fast(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _block_cuglm(name, *args, **kwargs):
        if name == "cuglm":
            raise ImportError("no cuglm")
        return real_import(name, *args, **kwargs)

    adata = _planted_count_adata(seed=19, n=80, N=40, r=2)
    pf.pp.residual_null(adata, model="nb", device="cpu")
    called = {"split": False}

    def _boom(*args, **kwargs):
        called["split"] = True
        raise AssertionError("binomial_count_split should not run when cuglm is missing")

    monkeypatch.setattr(builtins, "__import__", _block_cuglm)
    monkeypatch.setattr(_screen, "binomial_count_split", _boom)
    with pytest.raises(ImportError, match="method='cross_split'"):
        pf.tl.rank_screen(adata, ranks=[2], method="glm", device="cpu")
    assert not called["split"]


# --------------------------------------------------------------------------
# Unit tests: 3. Cross-rank matching, cross-projection & cross-split match
# --------------------------------------------------------------------------

def test_match_previous_rank_and_summarize_rank_step():
    rng = np.random.default_rng(14)
    A3 = rng.standard_normal((120, 3))
    A5 = np.column_stack([
        -A3[:, 2], rng.standard_normal(120), A3[:, 0], A3[:, 1], rng.standard_normal(120)
    ])
    m = _screen.match_previous_rank(A3, A5)
    assert m["is_new"].sum() == 2 and set(np.flatnonzero(m["is_new"])) == {1, 4}
    assert list(m["prev_match"]) == [2, -1, 0, 1, -1]
    assert np.allclose(m["prev_match_r"][~m["is_new"]], 1.0, atol=1e-12)

    s = _screen.summarize_rank_step({
        "glm_n_hits": np.array([20, 0, 18, 15, 2]),
        "glm_pass": np.array([True, False, True, True, False]),
        **m,
    })
    assert s["rank"] == 5 and s["n_glm_pass"] == 3 and s["n_new"] == 2 and s["new_n_glm_pass"] == 0
    assert np.isclose(s["carried_min_match_r"], 1.0)


def test_cross_project_pca_matches_direct_readout_and_cross_split_match():
    rng = np.random.default_rng(31)
    n, N, r_max, r = 60, 40, 5, 3
    counts = sparse.csr_matrix(rng.poisson(2.0, size=(n, N)).astype(np.float32))
    op = NBResidualOperator(counts, device="cpu", depth_bins=8)
    comps = rng.standard_normal((r_max, N))
    s2a = rng.standard_normal((r, r))

    proj_hoisted = _screen.cross_project_pca(op, comps)[:, :r] @ s2a
    readout = np.ascontiguousarray(comps[:r].T @ s2a, dtype=np.float32)
    proj_direct = np.asarray(op.matmat(readout), dtype=np.float64)
    np.testing.assert_allclose(proj_hoisted, proj_direct, rtol=1e-4, atol=1e-4)

    act_a = rng.standard_normal((120, 4))
    act_b = act_a[:, [2, 0, 3, 1]] * np.array([1.0, -1.0, 1.0, -1.0])
    matched = _screen.cross_split_match(act_a, act_b, act_a, act_b)
    np.testing.assert_allclose(matched["r_sym"], np.ones(4), atol=1e-12)
    assert np.all(np.diff(matched["r_sym"]) <= 1e-12)


# --------------------------------------------------------------------------
# Integration tests: tl.rank_screen, get.*, pl.rank_screen
# --------------------------------------------------------------------------

def test_rank_screen_both_accessors_h5ad_and_plots(screened_both_adata, tmp_path):
    adata = screened_both_adata
    tbl = pf.get.rank_screen_table(adata, scope="both")
    assert list(tbl.index) == [2, 4, 6]

    assert tbl.loc[4, "n_cross_split_pass"] >= 3.5
    cs_ic = pf.get.screen_table(adata, rank=4, method="cross_split")
    assert cs_ic.index.name == "match_rank"
    assert list(cs_ic.index) == ["match_1", "match_2", "match_3", "match_4"]
    assert cs_ic["cross_split_pass"].sum() >= 3

    if find_spec("cuglm") is not None:
        assert adata.uns["pf_rank_screen"]["method"] == "both"
        assert adata.uns["pf_rank_screen"]["plateau_rank"] == 4
        assert adata.uns["pf_rank_screen"]["n_plateau_programs"] == 4
        assert tbl.loc[4, "n_glm_pass"] == 4 and tbl.loc[6, "new_n_glm_pass"] == 0
        glm_ic = pf.get.screen_table(adata, rank=6, method="glm")
        assert glm_ic.index.name == "ic" and list(glm_ic.index)[0] == "c0"
        assert glm_ic["is_new"].sum() == 2
        default_ic = pf.get.screen_table(adata)
        assert len(default_ic) == 4 and default_ic.index.name == "ic"
        default_cs = pf.get.screen_table(adata, method="cross_split")
        assert len(default_cs) == int(adata.uns["pf_rank_screen"]["cross_split_plateau_rank"])
        assert default_cs.index.name == "match_rank"
        new_cols = set(pf.get.rank_screen_table(adata, scope="new").columns)
        assert {"n_new", "new_n_glm_pass"} <= new_cols
        assert "n_new" not in pf.get.rank_screen_table(adata, scope="all").columns
        _plot_smoke(adata, tmp_path / "both.png", expected_axes=3, highlight_new=False)
    else:
        _plot_smoke(adata, tmp_path / "cs.png", expected_axes=2)

    h5 = tmp_path / "screen.h5ad"
    adata.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    np.testing.assert_allclose(
        tbl.to_numpy(dtype=float),
        pf.get.rank_screen_table(reloaded, scope="both").to_numpy(dtype=float),
        equal_nan=True,
    )


@requires_cuglm
def test_rank_screen_dispersion_array_covariates_insample_and_reproducibility(tmp_path):
    adata = _planted_count_adata(seed=12, n=360, N=180, r=4)
    pf.pp.residual_null(adata, model="nb", residual="pearson", dispersion=0.0, device="cpu")
    pf.tl.pca(adata, n_comps=6, device="cpu")

    # Verify fixed Pearson dispersion=0.0 is preserved on split residual operator
    spec = adata.uns["pf_residual"]
    op_part = pf.tl.screen._build_part_residual_operator(
        adata, adata.X, residual_key="pf_residual", res_spec=spec, device="cpu"
    )
    np.testing.assert_allclose(op_part.dispersion, 0.0)

    # Per-feature dispersion NumPy array works for BOTH count_split=0.5 and count_split=False
    disp_vec = np.full(adata.n_vars, 0.05, dtype=np.float64)
    # Unused categorical levels from subsetting must not trigger rank-deficiency
    import pandas as pd

    adata.obs["sub_cat"] = pd.Categorical(
        adata.obs["donor"].to_numpy(), categories=["d0", "d1", "d2", "unused_level"]
    )
    out_a = pf.tl.rank_screen(
        adata, ranks=[2, 4], method="glm", count_split=0.5,
        dispersion=disp_vec, covariates_key=["sub_cat", "score", "const_cat"],
        size_factors_key="depth", seed=3, device="cpu", copy=True,
    )
    out_b = pf.tl.rank_screen(
        adata, ranks=[2, 4], method="glm", count_split=0.5,
        dispersion=disp_vec, covariates_key=["sub_cat", "score", "const_cat"],
        size_factors_key="depth", seed=3, device="cpu", copy=True,
    )
    assert out_a.uns["pf_rank_screen"]["params"]["dispersion"] == "array"
    with pytest.raises(KeyError, match="no cross-split"):
        pf.get.screen_table(out_a, rank=4, method="cross_split")
    np.testing.assert_array_equal(
        pf.get.screen_table(out_a, rank=4)["glm_n_hits"],
        pf.get.screen_table(out_b, rank=4)["glm_n_hits"],
    )
    _plot_smoke(out_a, tmp_path / "glm_only.png", expected_axes=2)

    pf.tl.rank_screen(
        adata, ranks=[2, 4], method="glm", count_split=False,
        dispersion=disp_vec, glm_mode="marginal", key_added="insample",
        seed=0, device="cpu",
    )
    assert adata.uns["insample"]["params"]["count_split"] is None
    assert pf.get.rank_screen_table(adata, key="insample").loc[4, "n_glm_pass"] == 4


@requires_cuglm
def test_rank_screen_null_calibration_poisson_and_overdispersed_nb():
    rng = np.random.default_rng(11)
    n, N = 400, 160
    mu = rng.lognormal(0.4, 0.25, n)[:, None] * rng.uniform(0.5, 2.0, N)[None, :]
    ad_pois = ad.AnnData(X=sparse.csr_matrix(rng.poisson(mu).astype(np.float32)))
    pf.pp.residual_null(ad_pois, model="nb", clip=30, device="cpu")
    pf.tl.rank_screen(ad_pois, ranks=[2, 4], method="glm", count_split=True, seed=0, device="cpu")
    assert pf.get.rank_screen_table(ad_pois)["n_glm_pass"].max() == 0

    # Overdispersed NB null (phi=0.15, modest depth): most noise ICs fail held-out gate
    lam = rng.gamma(1.0 / 0.15, scale=mu * 0.15)
    ad_nb = ad.AnnData(X=sparse.csr_matrix(rng.poisson(lam).astype(np.float32)))
    pf.pp.residual_null(ad_nb, model="nb", residual="deviance", clip="auto", device="cpu")
    pf.tl.rank_screen(ad_nb, ranks=[2, 4], method="glm", count_split=0.5, seed=0, device="cpu")
    tbl_nb = pf.get.rank_screen_table(ad_nb)
    assert tbl_nb["n_glm_pass"].max() <= 1

    # High-UMI int32 counts (>= 46,341) must not overflow in MoM dispersion estimation
    from programfinder._residual import _null_parameters

    hi = sparse.csr_matrix(
        np.vstack([
            np.full((4, 8), 60_000, dtype=np.int32),
            np.full((4, 8), 20_000, dtype=np.int32),
        ])
    )
    sf = np.ones(8, dtype=np.float64)
    _, phi_cast = _null_parameters(hi.astype(np.float64), sf)
    _, phi_ref = _null_parameters(sparse.csr_matrix(hi.toarray().astype(np.float64)), sf)
    np.testing.assert_allclose(phi_cast, phi_ref, rtol=1e-12)
    assert np.all(phi_cast > 0.1)  # int32 overflow would clamp phi to 1e-4


def test_rank_screen_cross_split_atac_bernoulli_and_plot(tmp_path):
    adata = _planted_atac_adata(seed=53, n=480, N=200)
    pf.pp.residual_null(
        adata, model="bernoulli", depth_key="frags", residual="deviance", device="cpu"
    )
    pf.tl.rank_screen(
        adata, ranks=[2, 4], method="cross_split", n_splits=2, min_r=0.35, seed=0, device="cpu"
    )
    tbl = pf.get.rank_screen_table(adata)
    assert tbl.loc[2, "n_cross_split_pass"] == 2.0
    assert tbl.loc[2, "median_cross_split_r"] > tbl.loc[4, "median_cross_split_r"]

    st = pf.get.screen_table(adata)
    assert st.index.name == "match_rank"
    adata.uns["pf_rank_screen"]["summary"]["n_cross_split_pass_std"] = np.array([0.2, 0.3])
    _plot_smoke(adata, tmp_path / "cs_atac.png", expected_axes=2)


@requires_cuglm
def test_count_split_auto_warnings_on_non_integer_and_bernoulli():
    adata = _planted_count_adata(seed=15, n=120, N=60, r=2)
    adata.X = sparse.csr_matrix(adata.X.toarray().astype(np.float32) + 0.25)
    pf.pp.residual_null(adata, model="nb", device="cpu")
    pf.tl.pca(adata, n_comps=3, device="cpu")
    with pytest.warns(UserWarning, match="non-integer"):
        pf.tl.rank_screen(adata, ranks=[2], method="glm", count_split="auto", device="cpu")

    ad_atac = _planted_atac_adata(seed=55, n=120, N=60)
    pf.pp.residual_null(ad_atac, model="bernoulli", depth_key="frags", device="cpu")
    pf.tl.pca(ad_atac, n_comps=3, device="cpu")
    with pytest.warns(UserWarning, match="does not apply"):
        pf.tl.rank_screen(ad_atac, ranks=[2], method="glm", count_split="auto", device="cpu")


def test_rank_screen_depth_key_inheritance_on_cell_split():
    adata = _planted_count_adata(seed=18, n=160, N=80, r=2)
    pf.pp.residual_null(adata, model="nb", depth_key="depth", device="cpu")
    pf.tl.rank_screen(adata, ranks=[2, 3], method="cross_split", n_splits=1, seed=0, device="cpu")
    assert pf.get.rank_screen_table(adata).shape[0] == 2


# --------------------------------------------------------------------------
# Validation errors
# --------------------------------------------------------------------------

def test_validation_errors():
    adata = _planted_count_adata(seed=30, n=60, N=40, r=2)
    with pytest.raises(KeyError, match="pp.residual_null"):
        pf.tl.rank_screen(adata, ranks=[2], method="cross_split", device="cpu")

    pf.pp.residual_null(adata, model="nb", device="cpu")
    adata.obs["bad_num"] = np.where(np.arange(adata.n_obs) == 0, np.nan, 1.0)
    adata.obs["bad_inf"] = np.where(np.arange(adata.n_obs) == 0, np.inf, 1.0)
    adata.obs["bad_cat"] = np.where(np.arange(adata.n_obs) == 0, None, "a")

    rs = pf.tl.rank_screen
    cases = [
        (ValueError, "method", lambda: rs(adata, ranks=[2], method="nope")),
        (ValueError, "contrast", lambda: rs(adata, ranks=[2], contrast="bad")),
        (ValueError, "ranks", lambda: rs(adata, ranks=[])),
        (ValueError, "ranks", lambda: rs(adata, ranks=[1])),
        (ValueError, "ranks", lambda: rs(adata, ranks=[2.9])),
        (ValueError, "ranks", lambda: rs(adata, ranks=[True])),
        (ValueError, "n_splits", lambda: rs(adata, ranks=[2], method="cross_split", n_splits=0)),
        (ValueError, "n_splits", lambda: rs(adata, ranks=[2], method="cross_split", n_splits=True)),
        (ValueError, "min_r", lambda: rs(adata, ranks=[2], method="cross_split", min_r=1.0)),
        (ValueError, "cross_split requires", lambda: rs(adata, ranks=[30], method="cross_split")),
        (ValueError, "fit_fraction", lambda: _screen.binomial_count_split(adata.X, True)),
        (ValueError, "fit_fraction", lambda: _screen.binomial_count_split(adata.X, 1.0)),
        (ValueError, "integer", lambda: _screen.binomial_count_split(np.array([[0.5]]))),
        (ValueError, "integer", lambda: _screen.binomial_count_split(sparse.csr_matrix([[0.5]]))),
        (
            ValueError,
            "previous rank",
            lambda: _screen.match_previous_rank(np.ones((5, 3)), np.ones((5, 2))),
        ),
        (
            ValueError,
            "row count",
            lambda: _screen._abs_corr_columns(np.ones((5, 2)), np.ones((4, 2))),
        ),
        (ValueError, "rows", lambda: _screen._null_design(5, np.ones((4, 1)))),
        (KeyError, "tl.rank_screen", lambda: pf.get.rank_screen_table(adata)),
        (KeyError, "tl.rank_screen", lambda: pf.get.screen_table(adata)),
        (ValueError, "scope", lambda: pf.get.rank_screen_table(adata, scope="bad")),
        (KeyError, "tl.rank_screen", lambda: pf.pl.rank_screen(adata)),
    ]
    if find_spec("cuglm") is not None:
        cases += [
            (
                KeyError, "missing_cov",
                lambda: rs(adata, ranks=[2], covariates_key="missing_cov", device="cpu"),
            ),
            (
                ValueError, "missing",
                lambda: rs(adata, ranks=[2], covariates_key="bad_num", device="cpu"),
            ),
            (
                ValueError, "non-finite",
                lambda: rs(adata, ranks=[2], covariates_key="bad_inf", device="cpu"),
            ),
            (
                ValueError, "missing",
                lambda: rs(adata, ranks=[2], covariates_key="bad_cat", device="cpu"),
            ),
            (
                ValueError, "count_split",
                lambda: rs(adata, ranks=[2], count_split=1.5, device="cpu"),
            ),
            (
                ValueError, "count families",
                lambda: rs(adata, ranks=[2], family="gaussian", count_split=0.5, device="cpu"),
            ),
            (
                ValueError, "centered rank bound",
                lambda: rs(adata, ranks=[40], count_split=0.5, device="cpu"),
            ),
            (
                ValueError, "n_vars - 1",
                lambda: rs(adata, ranks=[40], count_split=False, device="cpu"),
            ),
            (
                ValueError, "mode",
                lambda: _screen.glm_hits(adata.X, np.ones((60, 2)), mode="bad", device="cpu"),
            ),
            (
                ValueError, "test",
                lambda: _screen.glm_hits(adata.X, np.ones((60, 2)), test="bad", device="cpu"),
            ),
            (
                ValueError, "cells",
                lambda: _screen.glm_hits(adata.X, np.ones((10, 2)), device="cpu"),
            ),
            (
                ValueError, "rank-deficient",
                lambda: _screen.glm_hits(
                    adata.X, np.ones((60, 2)), covariates=np.ones((60, 1)),
                    dispersion=0.1, mode="marginal", test="wald", device="cpu",
                ),
            ),
        ]
    for exc, pattern, fn in cases:
        with pytest.raises(exc, match=pattern):
            fn()

    pf.tl.rank_screen(adata, ranks=[2], method="cross_split", n_splits=1, device="cpu")
    with pytest.raises(KeyError, match="available ranks"):
        pf.get.screen_table(adata, rank=99)
    with pytest.raises(ValueError, match="method must be"):
        pf.get.screen_table(adata, rank=2, method="bad")
    with pytest.raises(KeyError, match="no GLM"):
        pf.get.screen_table(adata, rank=2, method="glm")


@requires_gpu
@requires_cuglm
def test_rank_screen_cpu_gpu_parity():
    adata = _planted_count_adata(seed=21, n=300, N=120, r=3)
    pf.pp.residual_null(adata, model="nb", clip=30, device="cpu")
    pf.tl.pca(adata, n_comps=4, device="cpu")
    cpu = pf.tl.rank_screen(
        adata, ranks=[2, 4], method="both", n_splits=1, seed=0, device="cpu", copy=True
    )
    gpu = pf.tl.rank_screen(
        adata, ranks=[2, 4], method="both", n_splits=1, seed=0, device="gpu", copy=True
    )
    np.testing.assert_array_equal(
        pf.get.rank_screen_table(cpu)["n_glm_pass"],
        pf.get.rank_screen_table(gpu)["n_glm_pass"],
    )
    np.testing.assert_allclose(
        pf.get.rank_screen_table(cpu)["n_cross_split_pass"],
        pf.get.rank_screen_table(gpu)["n_cross_split_pass"],
        atol=0.5,
    )
