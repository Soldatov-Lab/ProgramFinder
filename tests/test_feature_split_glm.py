"""Tests for Feature-Split Joint GLM screening (unimodal and joint multi-modal)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import programfinder as pf
from programfinder import _feature_split, _joint, _pca
from programfinder._backend import gpu_available
from programfinder.tl import screen as tl_screen

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="CUDA / CuPy not available")


@pytest.fixture(scope="module")
def planted_nb():
    """Fitted NB AnnData with 3 within-sample programs + 1 pure sample-offset program."""
    rng = np.random.default_rng(9)
    n_cells, n_genes, n_samples = 450, 300, 3
    samp_ids = np.repeat(np.arange(n_samples), n_cells // n_samples)
    samples = np.array([f"S{i}" for i in samp_ids])

    depth = rng.lognormal(mean=np.log(600.0), sigma=0.3, size=n_cells)
    sf = depth / depth.mean()
    base = rng.lognormal(mean=0.3, sigma=0.35, size=n_genes)
    eta = np.log(sf)[:, None] + np.log(base)[None, :]

    for k in range(3):
        z = (rng.random(n_cells) < 0.28).astype(np.float64)[:, None]
        eta[:, k * 30 : (k + 1) * 30] += 1.6 * z
    eta[:, 90:120] += 2.0 * (samp_ids == 2).astype(np.float64)[:, None]

    mu = np.exp(eta)
    X = sparse.csr_matrix(rng.poisson(rng.gamma(15.0, mu / 15.0)).astype(np.float32))
    obs = pd.DataFrame(
        {"sample": samples, "true_depth": depth},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]))
    pf.pp.residual_null(
        adata, model="nb", depth_key="true_depth", clip="auto", depth_bins=6, device="cpu"
    )
    pf.tl.pca(adata, n_comps=4, oversample=16, n_power=10, seed=0, device="cpu", probe_blocks=0)
    pf.tl.gica(adata, n_comps=4, contrast="jade", device="cpu")
    return adata


@pytest.fixture(scope="module")
def planted_multiome():
    """Fitted paired RNA + ATAC multiome with 3 shared programs + genomic peak coords."""
    rng = np.random.default_rng(13)
    n_cells, n_genes, n_peaks = 400, 160, 200
    samples = np.array([f"S{i}" for i in np.repeat([0, 1], n_cells // 2)])
    Z = np.column_stack([(rng.random(n_cells) < 0.3).astype(np.float64) for _ in range(3)])

    depth_r = rng.lognormal(mean=np.log(500.0), sigma=0.3, size=n_cells)
    eta_r = np.log(depth_r / depth_r.mean())[:, None] + np.log(
        rng.lognormal(0.4, 0.3, n_genes)
    )[None, :]
    for k in range(3):
        eta_r[:, k * 30 : (k + 1) * 30] += 1.6 * Z[:, k : k + 1]
    X_r = sparse.csr_matrix(
        rng.poisson(rng.gamma(10.0, np.exp(eta_r) / 10.0)).astype(np.float32)
    )

    depth_a = rng.integers(1200, 4000, size=n_cells).astype(np.float64)
    eta_a = np.full((n_cells, n_peaks), -2.0) + np.log(depth_a / depth_a.mean())[:, None]
    for k in range(3):
        eta_a[:, k * 40 : (k + 1) * 40] += 1.8 * Z[:, k : k + 1]
    X_a = sparse.csr_matrix(
        (rng.random((n_cells, n_peaks)) < -np.expm1(-np.exp(eta_a))).astype(np.float32)
    )

    chroms = ["chr1", "chr2", "chr3", "chr4"]
    per_chr = n_peaks // len(chroms)
    peaks = [
        f"{chroms[min(j // per_chr, 3)]}:{((j % per_chr) + 1) * 500_000}-"
        f"{((j % per_chr) + 1) * 500_000 + 500}"
        for j in range(n_peaks)
    ]
    obs = pd.DataFrame(
        {"sample": samples, "atac_frags": depth_a},
        index=[f"c{i}" for i in range(n_cells)],
    )
    rna = ad.AnnData(
        X=X_r, obs=obs.copy(), var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)])
    )
    atac = ad.AnnData(X=X_a, obs=obs.copy(), var=pd.DataFrame(index=peaks))
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu")
    joint = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=3, w=0.5, sample_key="sample",
        n_noise=24, oversample=16, n_power=10, seed=0, device="cpu",
    )
    pf.tl.gica(
        joint, n_comps=3, use_key="pf_joint_pca", contrast="jade",
        modality_weights="balanced", device="cpu",
    )
    return rna, atac, joint


# --------------------------------------------------------------------------
# Deterministic unit tests (no cuglm / GPU required)
# --------------------------------------------------------------------------

def test_core_helpers_covariance_null_bh_and_meta_combine():
    rng = np.random.default_rng(1)
    samples = np.repeat(["S0", "S1", "S2"], 60)
    assert _feature_split.sample_dummies(samples).shape == (180, 2)

    # Between-sample share: col 0 pure sample offset, col 1/2 correlated within-sample
    c_sample = np.repeat([0.0, 2.0, -2.0], 60)
    c_w1 = np.concatenate([x - x.mean() for x in np.split(rng.standard_normal(180), 3)])
    c_w2 = 0.8 * c_w1 + 0.2 * rng.standard_normal(180)
    A = np.column_stack([c_sample, c_w1, c_w2])
    share = _feature_split.between_sample_share(A, samples)
    assert abs(share[0] - 1.0) < 1e-12 and share[1] < 1e-12

    # Row-wise shuffle_within preserves per-sample means AND inter-IC covariance
    A_shuf = _feature_split.shuffle_within(A, samples, seed=0)
    np.testing.assert_allclose(A_shuf[:, 0], A[:, 0])
    assert abs(np.corrcoef(A_shuf[:, 1], A[:, 1])[0, 1]) < 0.25
    np.testing.assert_allclose(
        np.corrcoef(A_shuf[:, 1], A_shuf[:, 2])[0, 1],
        np.corrcoef(A[:, 1], A[:, 2])[0, 1],
        atol=1e-12,
    )

    # conservative_genome_bh equals full-genome BH padded with p=1 & rejects m < n_finite
    p_sub = np.array([[1e-5, 0.2], [1e-3, 0.5], [0.02, np.nan]])
    q_cons = _feature_split.conservative_genome_bh(p_sub, 100)
    p_pad = np.vstack([p_sub, np.ones((97, 2))])
    np.testing.assert_allclose(q_cons[:, 0], _feature_split.bh_columns(p_pad)[:3, 0], rtol=1e-12)
    assert np.isnan(q_cons[2, 1])
    with pytest.raises(ValueError, match="BH hypothesis count"):
        _feature_split.conservative_genome_bh(p_sub, 2)

    # Meta-analysis: disjoint fold masks use union denominator (q >= p) & ignore failed status
    mask_a = np.array([True, False, True, False])
    fg0 = {
        "features": np.array([0, 2], dtype=np.int64),
        "coef": np.array([[2.0], [5.0]], dtype=np.float32),
        "se": np.array([[1.0], [0.1]], dtype=np.float32),
        "status": np.array([0, 1], dtype=np.int32),  # feature 2 hit MAX_ITER=1 -> ignored!
        "built_half": np.array(["B", "B"], dtype="U1"),
    }
    fg1 = {
        "features": np.array([1], dtype=np.int64),
        "coef": np.array([[2.0]], dtype=np.float32),
        "se": np.array([[1.0]], dtype=np.float32),
        "status": np.array([0], dtype=np.int32),
        "built_half": np.array(["A"], dtype="U1"),
    }
    meta = tl_screen._meta_combine_fold_glms(
        [fg0, fg1], K=1, scope="top_union", n_genome=2, mask_a=mask_a
    )
    assert meta["features"].tolist() == [0, 1, 2]
    assert np.isnan(meta["coef"][2, 0]) and np.isnan(meta["qvalue"][2, 0])
    assert meta["status"].tolist() == [0, 0, 1]
    assert np.all(meta["qvalue"][:2, 0] >= meta["pvalue"][:2, 0] - 1e-12)

    # Tail confirmation divides by full requested tail size m_take (not just fitted subset)
    L_tail = np.arange(10, 0, -1, dtype=np.float64)[:, None]
    glm_one = {
        "features": np.array([0], dtype=np.int64),
        "coef": np.array([[2.0]], dtype=np.float32),
        "qvalue": np.array([[1e-4]], dtype=np.float64),
    }
    tm = tl_screen._tail_glm_metrics(
        L_tail, np.ones(10, dtype=bool), glm_one, m_glm=10, alpha=0.05, min_abs_coef=0.4
    )
    assert tm["glm_frac_pos"][0] == pytest.approx(0.1)


def test_feature_split_activities_single_pass_unimodal_and_stacked(planted_multiome):
    rna, atac, _ = planted_multiome
    rna_u = rna.copy()
    pf.tl.pca(rna_u, n_comps=3, oversample=16, n_power=10, seed=0, device="cpu", probe_blocks=0)
    pf.tl.gica(rna_u, n_comps=3, contrast="jade", device="cpu")
    op_r = _pca.CentredOperator(
        pf.pp.residual_operator(rna_u, device="cpu"),
        mean=rna_u.var["pf_pca_mean"].to_numpy(np.float32),
    )
    W = rna_u.varm["pf_pca_components"][:, :3] @ rna_u.uns["pf_gica"]["score_to_activity"]
    half_a = (np.arange(rna_u.n_vars) % 2) == 0
    res = _feature_split.feature_split_activities(
        op_r, W, half_a, stored_activities=rna_u.obsm["X_pf_gica"]
    )
    assert res["rebuilt_r"].min() > 0.995
    assert res["r_ab"].min() > 0.7

    op_a = _pca.CentredOperator(pf.pp.residual_operator(atac, device="cpu"))
    stacked = _joint.StackedOperator([op_r, op_a], [1.0, 1.0], names=("rna", "atac"))
    rng = np.random.default_rng(0)
    W_joint = np.vstack([
        np.zeros((rna.n_vars, 2), dtype=np.float64),
        rng.standard_normal((atac.n_vars, 2)),
    ])
    res_j = _feature_split.feature_split_activities(
        stacked, W_joint, half_a, feature_slice=stacked.slices["rna"]
    )
    np.testing.assert_allclose(res_j["A"], res_j["B"], atol=1e-6)
    np.testing.assert_allclose(res_j["r_ab"], np.ones(2), atol=1e-6)


# --------------------------------------------------------------------------
# cuglm integration tests (CPU + GPU)
# --------------------------------------------------------------------------

def test_unimodal_same_cell_cv_scope_all_vector_disp_and_h5ad(planted_nb, tmp_path):
    pytest.importorskip("cuglm")
    adata = planted_nb.copy()

    # 1. Default cv_folds=2 + sample_key + row-wise shuffled null
    pf.tl.feature_split_glm(
        adata,
        sample_key="sample",
        scope="top_union",
        min_feature_nuclei=20,
        m_union=30,
        m_glm=20,
        chunk_features=60,
        null=True,
        device="cpu",
    )
    assert adata.uns["pf_gica"]["feature_split_glm"]["params"]["cv_folds"] == 2
    tbl_cv = pf.get.feature_split_glm_table(adata)
    assert "cv_train_r" in tbl_cv.columns
    assert tbl_cv["rebuilt_r"].min() > 0.995
    assert int(tbl_cv["sample_level"].sum()) == 1
    within_ics = tbl_cv[~tbl_cv["sample_level"]]
    assert len(within_ics) == 3
    assert within_ics["glm_frac"].min() >= 0.65
    assert int(tbl_cv["null_n_sig"].max()) <= 3

    # Exact consistency between summary table n_sig and feature accessor in CV mode
    for comp in tbl_cv.index:
        f_sig = pf.get.feature_split_glm_features(adata, comp, only_sig=True)
        assert len(f_sig) == int(tbl_cv.loc[comp, "n_sig"])

    # CV + null h5ad round-trip (both table and feature accessor)
    h5 = tmp_path / "fs_cv.h5ad"
    adata.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    np.testing.assert_allclose(
        pf.get.feature_split_glm_table(adata)["glm_frac"],
        pf.get.feature_split_glm_table(reloaded)["glm_frac"],
    )
    f0_orig = pf.get.feature_split_glm_features(adata, "c0")
    f0_rel = pf.get.feature_split_glm_features(reloaded, 0)
    assert f0_orig["feature"].tolist() == f0_rel["feature"].tolist()

    # 2. Same-cell (cv_folds=0) + scope="all" + vector dispersion sliced across chunks
    #    + capped null_max_features=1 (must fit <= 1 feature) + csr_array with duplicate coords
    coo = adata.X.tocoo()
    dup_X = sparse.csr_array(
        (
            np.concatenate([coo.data, np.zeros(5, dtype=np.float32)]),
            (
                np.concatenate([coo.row, np.arange(5)]),
                np.concatenate([coo.col, np.arange(5)]),
            ),
        ),
        shape=adata.shape,
    )
    ad_arr = adata.copy()
    ad_arr.X = dup_X
    vec_disp = np.full(ad_arr.n_vars, 0.08, dtype=np.float64)
    pf.tl.feature_split_glm(
        ad_arr,
        sample_key="sample",
        scope="all",
        cv_folds=0,
        dispersion=vec_disp,
        min_feature_nuclei=20,
        m_glm=20,
        chunk_features=50,
        null=True,
        null_max_features=1,
        key_added="fs_all",
        device="cpu",
    )
    res_all = ad_arr.uns["pf_gica"]["fs_all"]
    assert res_all["params"]["dispersion"] == "array"
    assert res_all["null"]["n_features_fitted"] <= 1
    tbl_all = pf.get.feature_split_glm_table(ad_arr, result_key="fs_all")
    assert int(tbl_all["n_features_fitted"].iloc[0]) == int(tbl_all["n_tested_genome"].iloc[0])
    assert tbl_all.loc[~tbl_all["sample_level"], "n_sig"].min() >= 15

    # Scalar float dispersion persisted accurately as float (not "array") + custom half_a
    # + caller CSC float32 layer with explicit zeros must NOT be mutated in-place
    ad_csc = adata.copy()
    csc_orig = ad_csc.X.tocsc().astype(np.float32)
    csc_orig.data[0] = 0.0
    ad_csc.layers["raw_csc"] = csc_orig
    nnz_before = ad_csc.layers["raw_csc"].nnz
    half_custom = (np.arange(adata.n_vars) % 2) == 0
    pf.tl.feature_split_glm(
        ad_csc, layer="raw_csc", cv_folds=0, dispersion=0.05, half_a=half_custom,
        min_feature_nuclei=20, m_union=20, m_glm=15, key_added="fs_scalar", device="cpu",
    )
    assert ad_csc.layers["raw_csc"].nnz == nnz_before
    sc_params = ad_csc.uns["pf_gica"]["fs_scalar"]["params"]
    assert sc_params["dispersion"] == pytest.approx(0.05)
    assert sc_params["link"] is None
    assert sc_params["split_mode"] == "custom"
    # Explicit link on NB fails fast before CV refits
    with pytest.raises(ValueError, match="link"):
        pf.tl.feature_split_glm(
            adata, cv_folds=2, link="log", min_feature_nuclei=20,
            m_union=20, m_glm=15, key_added="fs_badlink", device="cpu",
        )


def test_joint_multimodal_cv_dead_training_features_and_bernoulli_fallback(planted_multiome):
    pytest.importorskip("cuglm")
    rna, atac, joint = planted_multiome
    rna_m, atac_m = rna.copy(), atac.copy()

    # Inject a training-dead singleton gene (with clip=None) and singleton ATAC peak
    Xr = rna_m.X.tolil()
    Xr[:, 0] = 0.0
    Xr[0, 0] = 3.0
    rna_m.X = Xr.tocsr()
    pf.pp.residual_null(rna_m, model="nb", clip=None, depth_bins=6, device="cpu")

    Xa = atac_m.X.tolil()
    Xa[:, 0] = 0.0
    Xa[0, 0] = 1.0
    atac_m.X = Xa.tocsr()
    pf.pp.residual_null(
        atac_m, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu"
    )

    joint_m = pf.tl.joint_pca(
        {"rna": rna_m, "atac": atac_m}, n_comps=3, w=0.5, sample_key="sample",
        n_noise=24, oversample=16, n_power=10, seed=0, device="cpu",
    )
    pf.tl.gica(
        joint_m, n_comps=3, use_key="pf_joint_pca", contrast="jade",
        modality_weights="balanced", device="cpu",
    )

    # Joint CV on RNA (NB + dead gene, sample_key=None still replays joint_pca's sample_key,
    # and shared CV null_max_features=6 caps pooled null features to <= 6 across all folds)
    pf.tl.feature_split_glm(
        joint_m, adatas={"rna": rna_m, "atac": atac_m}, modality="rna",
        sample_key=None, scope="top_union", min_feature_nuclei=20,
        m_union=30, m_glm=20, cv_folds=2, null=True, null_max_features=6, device="cpu",
    )
    t_rna = pf.get.feature_split_glm_table(joint_m, modality="rna")
    assert t_rna["cv_train_r"].min() > 0.75
    assert t_rna["glm_frac"].min() >= 0.65
    assert t_rna["null_n_sig"].max() <= 3
    assert joint_m.uns["pf_gica"]["feature_split_glm_rna"]["null"]["n_features_fitted"] <= 6
    assert joint_m.uns["pf_gica"]["feature_split_glm_rna"]["params"]["null_max_features"] == 6

    pf.tl.feature_split_glm(
        joint_m, adatas={"rna": rna_m, "atac": atac_m}, modality="atac",
        sample_key="sample", scope="top_union", split_mode="alternating_blocks",
        peak_block_bp=1_000_000, min_feature_nuclei=10, m_union=40, m_glm=25,
        cv_folds=2, device="cpu",
    )
    t_atac = pf.get.feature_split_glm_table(joint_m, modality="atac")
    assert t_atac["r_ab_modality"].min() > 0.50
    assert t_atac["glm_frac"].min() >= 0.60
    f_atac_sig = pf.get.feature_split_glm_features(
        joint_m, "c0", modality="atac", only_sig=True
    )
    assert len(f_atac_sig) == int(t_atac.loc["c0", "n_sig"])

    # Unimodal Bernoulli without genomic coordinates emits UserWarning on random fallback
    atac_plain = atac.copy()
    atac_plain.var_names = [f"peak_{j}" for j in range(atac.n_vars)]
    pf.pp.residual_null(
        atac_plain, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu"
    )
    pf.tl.pca(atac_plain, n_comps=3, oversample=12, n_power=8, seed=0, device="cpu", probe_blocks=0)
    pf.tl.gica(atac_plain, n_comps=3, contrast="jade", device="cpu")
    with pytest.warns(UserWarning, match="random 50/50"):
        pf.tl.feature_split_glm(
            atac_plain, cv_folds=0, min_feature_nuclei=10, m_union=25, m_glm=15, device="cpu"
        )


def test_zero_program_null_cv_vs_same_cell_and_validation_errors(planted_nb, planted_multiome):
    pytest.importorskip("cuglm")
    rna, atac, joint = planted_multiome

    # 1. Pure Poisson noise: cv_folds=0 leaks via in-sample SVD; default cv_folds=2 is clean
    rng = np.random.default_rng(77)
    n_cells, n_genes = 360, 220
    depth = rng.lognormal(mean=np.log(600.0), sigma=0.35, size=n_cells)
    rates = rng.gamma(shape=1.5, scale=1.0, size=n_genes)
    rates /= rates.sum()
    ad_null = ad.AnnData(
        X=sparse.csr_matrix(rng.poisson(depth[:, None] * rates[None, :]).astype(np.float32))
    )
    pf.pp.residual_null(ad_null, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.tl.pca(ad_null, n_comps=4, oversample=12, n_power=8, seed=0, device="cpu", probe_blocks=0)
    pf.tl.gica(ad_null, n_comps=4, contrast="jade", device="cpu")

    pf.tl.feature_split_glm(
        ad_null, scope="top_union", min_feature_nuclei=20, m_union=30, m_glm=20,
        cv_folds=0, seed=0, device="cpu", key_added="fs_leaky",
    )
    pf.tl.feature_split_glm(
        ad_null, scope="top_union", min_feature_nuclei=20, m_union=30, m_glm=20,
        cv_folds=2, seed=0, device="cpu", key_added="fs_cv",
    )
    t_leaky = pf.get.feature_split_glm_table(ad_null, result_key="fs_leaky")
    t_cv = pf.get.feature_split_glm_table(ad_null, result_key="fs_cv")
    assert t_cv["n_sig"].max() <= 1
    assert t_cv["glm_frac"].max() < 0.25
    assert np.median(np.abs(t_cv["r_ab_modality"])) < 0.25
    assert t_leaky["r_ab"].mean() > t_cv["r_ab"].mean()

    # 2. Input validation & feature-order guards
    rna_rev_var = rna[:, ::-1].copy()
    rna_rev_obs = rna[::-1, :].copy()
    cases = [
        (ValueError, "scope", lambda: pf.tl.feature_split_glm(planted_nb, scope="bad")),
        (ValueError, "cv_folds", lambda: pf.tl.feature_split_glm(planted_nb, cv_folds=1)),
        (ValueError, "m_glm", lambda: pf.tl.feature_split_glm(planted_nb, m_union=10, m_glm=20)),
        (KeyError, "tl.gica", lambda: pf.tl.feature_split_glm(planted_nb, gica_key="missing")),
        (ValueError, "adatas", lambda: pf.tl.feature_split_glm(planted_nb, modality="rna")),
        (
            ValueError,
            "var_names",
            lambda: pf.tl.feature_split_glm(
                joint, adatas={"rna": rna_rev_var, "atac": atac}, modality="rna", device="cpu"
            ),
        ),
        (
            ValueError,
            "obs_names",
            lambda: pf.tl.feature_split_glm(
                joint, adatas={"rna": rna_rev_obs, "atac": atac}, modality="rna", device="cpu"
            ),
        ),
        (
            ValueError,
            "min_feature_nuclei",
            lambda: pf.tl.feature_split_glm(
                planted_nb, cv_folds=0, min_feature_nuclei=10_000, device="cpu"
            ),
        ),
        (
            IndexError,
            "out of range",
            lambda: pf.get.feature_split_glm_features(ad_null, 99, result_key="fs_cv"),
        ),
    ]
    for exc, match, fn in cases:
        with pytest.raises(exc, match=match):
            fn()


@requires_gpu
def test_feature_split_glm_gpu_matches_cpu(planted_nb):
    pytest.importorskip("cuglm")
    cpu = pf.tl.feature_split_glm(
        planted_nb, sample_key="sample", scope="top_union", min_feature_nuclei=20,
        m_union=25, m_glm=15, cv_folds=2, seed=0, device="cpu", copy=True,
    )
    gpu = pf.tl.feature_split_glm(
        planted_nb, sample_key="sample", scope="top_union", min_feature_nuclei=20,
        m_union=25, m_glm=15, cv_folds=2, seed=0, device="gpu", copy=True,
    )
    tc = pf.get.feature_split_glm_table(cpu)
    tg = pf.get.feature_split_glm_table(gpu)
    np.testing.assert_allclose(tc["r_ab"], tg["r_ab"], rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(tc["n_sig"], tg["n_sig"])
    np.testing.assert_allclose(tc["glm_frac"], tg["glm_frac"], atol=1e-5)


def test_sparse_prepare_and_binomial_sanitization():
    # Build genuinely un-coalesced CSC (has_canonical_format == False) with duplicates, zeros, negatives
    data = np.array([0.25, 0.25, 1.0, -1.0, 0.0, 2.5], dtype=np.float32)
    indices = np.array([0, 0, 1, 2, 3, 4], dtype=np.int32)
    indptr = np.array([0, 3, 4, 5, 6], dtype=np.int32)
    Y_csc_raw = sparse.csc_matrix((data, indices, indptr), shape=(6, 4))
    assert not Y_csc_raw.has_canonical_format
    raw_data_before = Y_csc_raw.data.copy()

    # sparray support & non-mutation of caller CSC
    Y_csr_arr = sparse.csr_array(Y_csc_raw)
    assert sparse.isspmatrix_csr(tl_screen._as_csr_f32(Y_csr_arr))
    Y_bin, det_bin = tl_screen._prepare_csc_counts(Y_csc_raw, is_binomial=True)
    np.testing.assert_array_equal(Y_csc_raw.data, raw_data_before)  # caller untouched
    assert Y_bin.has_canonical_format and np.all(Y_bin.data == 1.0)
    # col 0: rows 0 (0.5->1) & 1 (1->1) => 2; col 1: -1 dropped => 0; col 2: 0 dropped => 0; col 3 => 1
    np.testing.assert_array_equal(det_bin, np.array([2, 0, 0, 1]))

    # Isolated fractional (0, 1] matrix (min=0.25, max=1.0) must still be binarized to all 1.0
    Y_frac = sparse.csr_matrix(
        (np.array([0.25, 1.0], dtype=np.float32), ([0, 1], [0, 0])), shape=(4, 2)
    )
    Y_frac_bin, det_frac = tl_screen._prepare_csc_counts(Y_frac, is_binomial=True)
    assert np.all(Y_frac_bin.data == 1.0)
    np.testing.assert_array_equal(det_frac, np.array([2, 0]))

    Y_nb, det_nb = tl_screen._prepare_csc_counts(Y_csc_raw, is_binomial=False)
    np.testing.assert_array_equal(det_nb, np.array([2, 1, 0, 1]))
    np.testing.assert_allclose(Y_nb[0, 0], 0.5)


def test_feature_split_glm_depth_fallback_and_layer_reuse_parity(planted_nb, monkeypatch):
    pytest.importorskip("cuglm")
    # 1. Exercise the depth fallback branch (Y_csr.sum(axis=1)) when obs lacks recorded depth
    ad_fb = planted_nb.copy()
    ad_fb.obs = ad_fb.obs.drop(columns=["true_depth"])
    ad_fb.uns["pf_residual"] = dict(ad_fb.uns["pf_residual"], depth_key=None)
    orig_res_op = tl_screen.residual_operator

    def _res_op_then_drop(adata, *args, **kwargs):
        op = orig_res_op(adata, *args, **kwargs)
        adata.obs = adata.obs.drop(columns=["pf_residual_depth"], errors="ignore")
        return op

    monkeypatch.setattr(tl_screen, "residual_operator", _res_op_then_drop)
    pf.tl.feature_split_glm(
        ad_fb, sample_key="sample", scope="top_union", min_feature_nuclei=20,
        m_union=20, m_glm=10, cv_folds=2, seed=0, device="cpu", key_added="fs_nodepth",
    )
    tbl = pf.get.feature_split_glm_table(ad_fb, result_key="fs_nodepth")
    assert len(tbl) == 4 and np.isfinite(tbl["r_ab"]).all()

    # 2. Verify layer=None residual_operator reuse matches explicit layer refit in rank_screen
    monkeypatch.undo()
    ad_eq = planted_nb.copy()
    ad_eq.layers["counts_copy"] = ad_eq.X.copy()
    # Drop stored pf_pca so rank_screen exercises the op_full branch (residual_operator vs refit)
    ad_eq.uns.pop("pf_pca", None)
    pf.tl.rank_screen(
        ad_eq, ranks=[3], method="glm", sample_key="sample",
        scope="top_union", min_feature_nuclei=20, m_union=20,
        cv_folds=2, seed=0, device="cpu", key_added="rs_reuse",
    )
    pf.tl.rank_screen(
        ad_eq, ranks=[3], method="glm", sample_key="sample",
        scope="top_union", min_feature_nuclei=20, m_union=20,
        cv_folds=2, seed=0, layer="counts_copy", device="cpu", key_added="rs_layer",
    )
    np.testing.assert_allclose(
        ad_eq.uns["rs_reuse"]["summary"]["median_glm_r_ab"],
        ad_eq.uns["rs_layer"]["summary"]["median_glm_r_ab"],
        rtol=1e-3,
        atol=1e-3,
    )
    np.testing.assert_array_equal(
        ad_eq.uns["rs_reuse"]["summary"]["n_glm_pass"],
        ad_eq.uns["rs_layer"]["summary"]["n_glm_pass"],
    )
