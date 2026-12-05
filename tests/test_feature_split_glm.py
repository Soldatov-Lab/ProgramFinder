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

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="CUDA / CuPy not available")


def _planted_nb_with_samples(
    *, seed: int = 0, n_cells: int = 450, n_genes: int = 300, n_samples: int = 3
):
    """NB counts with 3 within-sample programs + 1 pure sample-offset program."""
    rng = np.random.default_rng(seed)
    samp_ids = np.repeat(np.arange(n_samples), n_cells // n_samples)
    samples = np.array([f"S{i}" for i in samp_ids])

    depth = rng.lognormal(mean=np.log(600.0), sigma=0.3, size=n_cells)
    sf = depth / depth.mean()
    base = rng.lognormal(mean=0.3, sigma=0.35, size=n_genes)
    eta = np.log(sf)[:, None] + np.log(base)[None, :]

    # 3 within-sample programs (30 genes each)
    Z = np.zeros((n_cells, 3), dtype=np.float64)
    for k in range(3):
        Z[:, k] = (rng.random(n_cells) < 0.28).astype(np.float64)
        eta[:, k * 30 : (k + 1) * 30] += 1.6 * Z[:, k : k + 1]

    # 1 pure sample-offset program on sample S2 (genes 90..119)
    s2 = (samp_ids == 2).astype(np.float64)[:, None]
    eta[:, 90:120] += 2.0 * s2

    mu = np.exp(eta)
    theta = 15.0
    rate = rng.gamma(shape=theta, scale=mu / theta)
    X = sparse.csr_matrix(rng.poisson(rate).astype(np.float32))
    obs = pd.DataFrame(
        {"sample": samples, "true_depth": depth},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=[f"G{j}" for j in range(n_genes)])
    return ad.AnnData(X=X, obs=obs, var=var), Z, samples


def _planted_multiome_fs(
    *, seed: int = 5, n_cells: int = 400, n_genes: int = 160, n_peaks: int = 200
):
    rng = np.random.default_rng(seed)
    samples = np.array([f"S{i}" for i in np.repeat([0, 1], n_cells // 2)])
    Z = np.column_stack([(rng.random(n_cells) < 0.3).astype(np.float64) for _ in range(3)])

    # RNA NB
    depth_r = rng.lognormal(mean=np.log(500.0), sigma=0.3, size=n_cells)
    sf_r = depth_r / depth_r.mean()
    eta_r = np.log(sf_r)[:, None] + np.log(rng.lognormal(0.4, 0.3, n_genes))[None, :]
    for k in range(3):
        eta_r[:, k * 30 : (k + 1) * 30] += 1.6 * Z[:, k : k + 1]
    mu_r = np.exp(eta_r)
    X_r = sparse.csr_matrix(rng.poisson(rng.gamma(10.0, mu_r / 10.0)).astype(np.float32))

    # ATAC Bernoulli with genomic coordinates
    depth_a = rng.integers(1200, 4000, size=n_cells).astype(np.float64)
    sf_a = depth_a / depth_a.mean()
    eta_a = np.full((n_cells, n_peaks), -2.0) + np.log(sf_a)[:, None]
    for k in range(3):
        eta_a[:, k * 40 : (k + 1) * 40] += 1.8 * Z[:, k : k + 1]
    p_a = -np.expm1(-np.exp(eta_a))
    X_a = sparse.csr_matrix((rng.random((n_cells, n_peaks)) < p_a).astype(np.float32))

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
    return rna, atac


# --------------------------------------------------------------------------
# Pure unit tests (no cuglm / GPU required)
# --------------------------------------------------------------------------

def test_between_share_dummies_shuffle_and_conservative_bh():
    rng = np.random.default_rng(1)
    samples = np.repeat(["S0", "S1", "S2"], 60)
    D = _feature_split.sample_dummies(samples)
    assert D.shape == (180, 2)

    # Column 0 = pure sample offset (share == 1.0); column 1 = zero-mean within samples (~0.0)
    c_sample = np.repeat([0.0, 2.0, -2.0], 60)
    c_within = np.concatenate([
        x - x.mean() for x in np.split(rng.standard_normal(180), 3)
    ])
    A = np.column_stack([c_sample, c_within])
    share = _feature_split.between_sample_share(A, samples)
    assert abs(share[0] - 1.0) < 1e-12
    assert share[1] < 1e-12

    # shuffle_within preserves per-sample means while breaking within-sample correlation
    A_shuf = _feature_split.shuffle_within(A, samples, seed=0)
    np.testing.assert_allclose(A_shuf[:, 0], A[:, 0])
    assert abs(np.corrcoef(A_shuf[:, 1], A[:, 1])[0, 1]) < 0.25

    # conservative_genome_bh must equal exact full-genome BH padded with p=1.0
    p_sub = np.array([[1e-5, 0.2], [1e-3, 0.5], [0.02, np.nan]])
    n_genome = 100
    q_cons = _feature_split.conservative_genome_bh(p_sub, n_genome)
    p_padded = np.vstack([p_sub, np.ones((n_genome - 3, 2))])
    q_full = _feature_split.bh_columns(p_padded)[:3]
    np.testing.assert_allclose(q_cons[:, 0], q_full[:, 0], rtol=1e-12)
    assert np.isnan(q_cons[2, 1])
    # Conservative q must dominate subset-only BH
    q_sub = _feature_split.bh_columns(p_sub)
    assert np.all(q_cons[:, 0] >= q_sub[:, 0] - 1e-12)


def test_feature_split_activities_unimodal_and_stacked_keeps_partner():
    rna, atac = _planted_multiome_fs(seed=3, n_cells=240, n_genes=120, n_peaks=160)
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu")

    # 1. Unimodal: rebuilt_r ~ 1.0 and r_ab high on multi-gene programs
    pf.tl.pca(rna, n_comps=3, oversample=16, n_power=10, seed=0, device="cpu", probe_blocks=0)
    pf.tl.gica(rna, n_comps=3, contrast="jade", device="cpu")
    op_r = _pca.CentredOperator(
        pf.pp.residual_operator(rna, device="cpu"),
        mean=rna.var["pf_pca_mean"].to_numpy(np.float32),
    )
    W = rna.varm["pf_pca_components"][:, :3] @ rna.uns["pf_gica"]["score_to_activity"]
    half_a = (np.arange(rna.n_vars) % 2) == 0
    res = _feature_split.feature_split_activities(
        op_r, W, half_a, stored_activities=rna.obsm["X_pf_gica"]
    )
    assert res["rebuilt_r"].min() > 0.995
    assert res["r_ab"].min() > 0.7

    # 2. Joint StackedOperator: partner modality (ATAC) stays intact when splitting RNA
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
    # With zero RNA weights and intact ATAC weights, A and B must be identical (r_ab == 1)
    np.testing.assert_allclose(res_j["A"], res_j["B"], atol=1e-6)
    np.testing.assert_allclose(res_j["r_ab"], np.ones(2), atol=1e-6)


# --------------------------------------------------------------------------
# cuglm integration tests (CPU + GPU)
# --------------------------------------------------------------------------

def test_feature_split_glm_unimodal_top_union_all_and_null(tmp_path):
    pytest.importorskip("cuglm")
    adata, _, _ = _planted_nb_with_samples(seed=9, n_cells=450, n_genes=300, n_samples=3)
    pf.pp.residual_null(
        adata, model="nb", depth_key="true_depth", clip="auto", depth_bins=6, device="cpu"
    )
    pf.tl.pca(adata, n_comps=4, oversample=16, n_power=10, seed=0, device="cpu", probe_blocks=0)
    pf.tl.gica(adata, n_comps=4, contrast="jade", device="cpu")

    # 1. scope="top_union" + sample_key + within-sample shuffled null
    pf.tl.feature_split_glm(
        adata,
        sample_key="sample",
        scope="top_union",
        min_feature_nuclei=20,
        m_union=30,
        m_glm=20,
        chunk_features=60,
        null=True,
        null_seed=0,
        device="cpu",
    )
    tbl = pf.get.feature_split_glm_table(adata)
    assert len(tbl) == 4
    assert tbl["rebuilt_r"].min() > 0.995
    assert tbl["r_ab"].min() > 0.6
    # Exactly 1 IC captures the pure sample offset -> flagged as sample_level
    assert int(tbl["sample_level"].sum()) == 1
    within_ics = tbl[~tbl["sample_level"]]
    assert len(within_ics) == 3
    assert within_ics["glm_frac"].min() >= 0.75
    assert within_ics["n_sig"].min() >= 15
    # Shuffled null must collapse near zero
    assert int(tbl["null_n_sig"].max()) <= 3

    # Per-feature lookup for a within-sample IC
    first_within = within_ics.index[0]
    f_sig = pf.get.feature_split_glm_features(adata, first_within, only_sig=True)
    assert len(f_sig) == int(tbl.loc[first_within, "n_sig"])
    assert (f_sig["qvalue"] < 0.05).all()

    # 2. scope="all" (full-genome chunked membership)
    pf.tl.feature_split_glm(
        adata,
        sample_key="sample",
        scope="all",
        min_feature_nuclei=20,
        m_glm=20,
        chunk_features=50,
        key_added="fs_all",
        device="cpu",
    )
    tbl_all = pf.get.feature_split_glm_table(adata, result_key="fs_all")
    assert int(tbl_all["n_features_fitted"].iloc[0]) == int(tbl_all["n_tested_genome"].iloc[0])
    assert tbl_all.loc[~tbl_all["sample_level"], "n_sig"].min() >= 15

    # .h5ad round-trip
    h5 = tmp_path / "fs_glm.h5ad"
    adata.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    np.testing.assert_allclose(
        pf.get.feature_split_glm_table(adata)["glm_frac"],
        pf.get.feature_split_glm_table(reloaded)["glm_frac"],
    )


def test_feature_split_glm_joint_multimodal_rna_and_atac():
    pytest.importorskip("cuglm")
    rna, atac = _planted_multiome_fs(seed=13, n_cells=400, n_genes=160, n_peaks=200)
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu")

    joint = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=3, w=0.5, sample_key="sample",
        n_noise=24, oversample=16, n_power=10, seed=0, device="cpu",
    )
    pf.tl.gica(joint, n_comps=3, use_key="pf_joint_pca", contrast="jade", device="cpu")

    # Test RNA (NB + glmgampoi) inside the joint fit
    pf.tl.feature_split_glm(
        joint,
        adatas={"rna": rna, "atac": atac},
        modality="rna",
        sample_key="sample",
        scope="top_union",
        min_feature_nuclei=20,
        m_union=30,
        m_glm=20,
        device="cpu",
    )
    t_rna = pf.get.feature_split_glm_table(joint, modality="rna")
    assert t_rna["rebuilt_r"].min() > 0.99
    assert t_rna["r_ab"].min() > 0.75
    assert t_rna["glm_frac"].min() >= 0.75

    # Test ATAC (binomial + cloglog + alternating genomic blocks) inside the joint fit
    pf.tl.feature_split_glm(
        joint,
        adatas={"rna": rna, "atac": atac},
        modality="atac",
        sample_key="sample",
        scope="top_union",
        split_mode="alternating_blocks",
        peak_block_bp=1_000_000,
        min_feature_nuclei=10,
        m_union=40,
        m_glm=25,
        device="cpu",
    )
    atac_params = joint.uns["pf_gica"]["feature_split_glm_atac"]["params"]
    assert atac_params["split_mode"] == "alternating_blocks"
    assert atac_params["family"] == "binomial"
    assert atac_params["link"] == "cloglog"
    t_atac = pf.get.feature_split_glm_table(joint, modality="atac")
    assert t_atac["rebuilt_r"].min() > 0.99
    assert t_atac["r_ab"].min() > 0.75
    assert "r_ab_modality" in t_atac.columns
    assert t_atac["r_ab_modality"].min() > 0.50
    assert t_atac["glm_frac"].min() >= 0.70

    # Held-out nuclei CV mode (cv_folds=2) on the same joint fit
    pf.tl.feature_split_glm(
        joint,
        adatas={"rna": rna, "atac": atac},
        modality="rna",
        sample_key="sample",
        scope="top_union",
        min_feature_nuclei=20,
        m_union=30,
        m_glm=20,
        cv_folds=2,
        null=True,
        seed=0,
        device="cpu",
        key_added="fsplit_rna_cv",
    )
    t_cv = pf.get.feature_split_glm_table(joint, result_key="fsplit_rna_cv")
    assert "cv_train_r" in t_cv.columns
    assert t_cv["cv_train_r"].min() > 0.75
    assert t_cv["r_ab_modality"].min() > 0.60
    assert t_cv["glm_frac"].min() >= 0.60
    assert t_cv["null_n_sig"].max() <= 3


def test_feature_split_glm_cv_folds_zero_program_null():
    """Verify cv_folds=2 eliminates same-cell SVD post-selection leakage on 0-program noise."""
    pytest.importorskip("cuglm")
    rng = np.random.default_rng(77)
    n_cells, n_genes = 360, 220
    depth = rng.lognormal(mean=np.log(600.0), sigma=0.35, size=n_cells)
    rates = rng.gamma(shape=1.5, scale=1.0, size=n_genes)
    rates /= rates.sum()
    X = sparse.csr_matrix(rng.poisson(depth[:, None] * rates[None, :]).astype(np.float32))
    adata = ad.AnnData(X=X)
    pf.pp.residual_null(adata, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.tl.pca(adata, n_comps=4, oversample=12, n_power=8, seed=0, device="cpu", probe_blocks=0)
    pf.tl.gica(adata, n_comps=4, contrast="jade", device="cpu")

    with pytest.raises(ValueError, match="cv_folds"):
        pf.tl.feature_split_glm(adata, cv_folds=1, device="cpu")

    pf.tl.feature_split_glm(
        adata,
        scope="top_union",
        min_feature_nuclei=20,
        m_union=30,
        m_glm=20,
        cv_folds=2,
        seed=0,
        device="cpu",
    )
    t_null = pf.get.feature_split_glm_table(adata)
    assert t_null["n_sig"].max() <= 1
    assert t_null["glm_frac"].max() < 0.25
    assert np.median(np.abs(t_null["r_ab_modality"])) < 0.25


@requires_gpu
def test_feature_split_glm_gpu_matches_cpu():
    pytest.importorskip("cuglm")
    adata, _, _ = _planted_nb_with_samples(seed=19, n_cells=360, n_genes=240, n_samples=3)
    pf.pp.residual_null(
        adata, model="nb", depth_key="true_depth", clip="auto", depth_bins=6, device="cpu"
    )
    pf.tl.pca(adata, n_comps=4, oversample=12, n_power=8, seed=0, device="cpu", probe_blocks=0)
    pf.tl.gica(adata, n_comps=4, contrast="jade", device="cpu")

    cpu = pf.tl.feature_split_glm(
        adata, sample_key="sample", scope="top_union", min_feature_nuclei=20,
        m_union=25, m_glm=15, seed=0, device="cpu", copy=True,
    )
    gpu = pf.tl.feature_split_glm(
        adata, sample_key="sample", scope="top_union", min_feature_nuclei=20,
        m_union=25, m_glm=15, seed=0, device="gpu", copy=True,
    )
    tc = pf.get.feature_split_glm_table(cpu)
    tg = pf.get.feature_split_glm_table(gpu)
    np.testing.assert_allclose(tc["r_ab"], tg["r_ab"], rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(tc["n_sig"], tg["n_sig"])
    np.testing.assert_allclose(tc["glm_frac"], tg["glm_frac"], atol=1e-6)
