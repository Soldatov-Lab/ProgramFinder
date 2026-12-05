"""Tests for weighted joint multi-modal PCA, MCV weight sweep, and joint PCA rank scan."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import programfinder as pf
from programfinder import _joint, _pca
from programfinder._backend import gpu_available

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="CUDA / CuPy not available")


def _planted_multiome(
    *,
    seed: int = 0,
    n_cells: int = 600,
    n_genes: int = 300,
    n_peaks: int = 400,
    n_shared: int = 3,
    n_rna_only: int = 1,
    n_atac_only: int = 1,
    n_libraries: int = 3,
    with_coords: bool = True,
):
    """Paired NB RNA + Bernoulli ATAC with shared, modality-specific, and library effects."""
    rng = np.random.default_rng(seed)
    lib_ids = np.repeat(np.arange(n_libraries), n_cells // n_libraries)
    if lib_ids.size < n_cells:
        lib_ids = np.concatenate([lib_ids, np.zeros(n_cells - lib_ids.size, dtype=int)])
    rng.shuffle(lib_ids)
    libraries = np.array([f"lib{i}" for i in lib_ids])

    # Latent binary/continuous cell programs (shared + modality-specific)
    n_total = n_shared + n_rna_only + n_atac_only
    Z = np.zeros((n_cells, n_total), dtype=np.float64)
    for k in range(n_total):
        active = rng.random(n_cells) < 0.25
        Z[active, k] = 1.0

    # Mild library batch offset + continuous QC covariate
    qc_cov = rng.normal(loc=0.0, scale=1.0, size=n_cells) + 0.4 * lib_ids

    # RNA: Negative Binomial UMI counts
    depth_rna = rng.lognormal(mean=np.log(600.0), sigma=0.35, size=n_cells)
    sf_rna = depth_rna / depth_rna.mean()
    base_rna = rng.lognormal(mean=0.2, sigma=0.4, size=n_genes)
    eta_rna = np.log(sf_rna)[:, None] + np.log(base_rna)[None, :]
    g_block = max(12, n_genes // (n_total + 4))
    for k in range(n_shared + n_rna_only):
        lo = k * g_block
        hi = min(lo + g_block, n_genes)
        eta_rna[:, lo:hi] += 1.6 * Z[:, k : k + 1]
    mu_rna = np.exp(eta_rna)
    theta = 8.0
    rate = rng.gamma(shape=theta, scale=mu_rna / theta)
    X_rna = sparse.csr_matrix(rng.poisson(rate).astype(np.float32))

    # ATAC: depth-adjusted Bernoulli detections (cloglog link)
    depth_atac = rng.integers(1000, 4000, size=n_cells).astype(np.float64)
    sf_atac = depth_atac / depth_atac.mean()
    eta_atac = np.full((n_cells, n_peaks), -2.2) + np.log(sf_atac)[:, None]
    p_block = max(16, n_peaks // (n_total + 4))
    atac_factors = list(range(n_shared)) + list(range(n_shared + n_rna_only, n_total))
    for idx_f, k in enumerate(atac_factors):
        lo = idx_f * p_block
        hi = min(lo + p_block, n_peaks)
        eta_atac[:, lo:hi] += 1.8 * Z[:, k : k + 1]
    p_atac = -np.expm1(-np.exp(eta_atac))
    X_atac = sparse.csr_matrix((rng.random((n_cells, n_peaks)) < p_atac).astype(np.float32))

    obs_names = [f"cell_{i}" for i in range(n_cells)]
    gene_names = [f"G{j}" for j in range(n_genes)]
    if with_coords:
        chroms = ["chr1", "chr2", "chr3", "chr4"]
        per_chr = n_peaks // len(chroms)
        peak_names = []
        for j in range(n_peaks):
            ch = chroms[min(j // per_chr, len(chroms) - 1)]
            pos = ((j % per_chr) + 1) * 500_000
            peak_names.append(f"{ch}:{pos}-{pos + 500}")
    else:
        peak_names = [f"P{j}" for j in range(n_peaks)]

    obs = pd.DataFrame(
        {
            "library": libraries,
            "qc_score": qc_cov,
            "atac_frags": depth_atac,
            "rna_umi": np.asarray(X_rna.sum(axis=1)).ravel().astype(np.float64),
        },
        index=obs_names,
    )
    rna = ad.AnnData(X=X_rna, obs=obs.copy(), var=pd.DataFrame(index=gene_names))
    atac = ad.AnnData(X=X_atac, obs=obs.copy(), var=pd.DataFrame(index=peak_names))
    return rna, atac, Z


# --------------------------------------------------------------------------
# Unit tests: _joint primitives
# --------------------------------------------------------------------------

def test_stacked_operator_exact_matmat_rmatmat_and_validation():
    rna, atac, _ = _planted_multiome(seed=1, n_cells=120, n_genes=60, n_peaks=80)
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu")
    b1 = _pca.CentredOperator(pf.pp.residual_operator(rna, device="cpu"))
    b2 = _pca.CentredOperator(pf.pp.residual_operator(atac, device="cpu"))

    w1, w2 = 0.7, 1.3
    stacked = pf.StackedOperator([b1, b2], [w1, w2], names=("rna", "atac"))
    assert stacked.shape == (120, 140)
    assert stacked.slices == {"rna": slice(0, 60), "atac": slice(60, 140)}

    z1, _ = b1._operator.dense_binned()
    z1 = z1 - z1.mean(axis=0, keepdims=True)
    z2, _ = b2._operator.dense_binned()
    z2 = z2 - z2.mean(axis=0, keepdims=True)
    dense = np.hstack([w1 * z1, w2 * z2])

    rng = np.random.default_rng(0)
    R = rng.standard_normal((140, 5)).astype(np.float32)
    L = rng.standard_normal((120, 4)).astype(np.float32)
    np.testing.assert_allclose(stacked.matmat(R), dense @ R, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(stacked.rmatmat(L), dense.T @ L, rtol=1e-4, atol=1e-4)

    # Zero-weight block reduces exactly to the other block
    s_only_rna = pf.StackedOperator([b1, b2], [1.0, 0.0], names=("rna", "atac"))
    np.testing.assert_allclose(s_only_rna.matmat(R), z1 @ R[:60], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(s_only_rna.rmatmat(L)[60:], 0.0, atol=1e-6)

    with pytest.raises(ValueError, match="at least one"):
        pf.StackedOperator([])
    with pytest.raises(ValueError, match="weights"):
        pf.StackedOperator([b1, b2], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        pf.StackedOperator([b1, b2], [1.0, -0.5])


def test_weight_alpha_parameterization_round_trip():
    n_rna, n_atac = 28011.3005, 234773.8849
    # Reference cohort calibration: alpha = 0.42 <-> w = 0.7744
    w = _joint.alpha_to_weight(0.42, n_rna, n_atac)
    assert abs(w - 0.7744) < 0.002
    assert abs(_joint.weight_to_alpha(w, n_rna, n_atac) - 0.42) < 1e-10
    assert _joint.weight_to_alpha(0.0, n_rna, n_atac) is None
    assert _joint.weight_to_alpha(1.0, n_rna, n_atac) is None
    assert abs(_joint.alpha_to_weight(1.0, n_rna, n_atac) - 0.5) < 1e-12

    # Block weight ratios from w and from equivalent alpha must match exactly
    rw = _joint.resolve_joint_weights({"rna": n_rna, "atac": n_atac}, w=w)
    ra = _joint.resolve_joint_weights({"rna": n_rna, "atac": n_atac}, alpha=0.42)
    ratio_w = rw["block_weights"]["atac"] / rw["block_weights"]["rna"]
    ratio_a = ra["block_weights"]["atac"] / ra["block_weights"]["rna"]
    assert abs(ratio_w - ratio_a) < 1e-12

    with pytest.raises(ValueError, match="at most one"):
        _joint.resolve_joint_weights({"rna": n_rna, "atac": n_atac}, w=0.5, alpha=1.0)


def test_noise_energy_frobenius_and_pareto_knee():
    rna, _, _ = _planted_multiome(seed=2, n_cells=200, n_genes=100, n_peaks=100)
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=6, device="cpu")
    op = _pca.CentredOperator(pf.pp.residual_operator(rna, device="cpu"))

    z_dense, _ = op._operator.dense_binned()
    z_dense = z_dense - z_dense.mean(axis=0, keepdims=True)
    exact_frob = float((z_dense.astype(np.float64) ** 2).sum())
    assert abs(_joint.estimate_frobenius_sq(op, exact=True) - exact_frob) / exact_frob < 1e-4
    hutch = _joint.estimate_frobenius_sq(op, n_probes=128, seed=0, exact=False)
    assert abs(hutch - exact_frob) / exact_frob < 0.05

    # Bulk noise energy orthogonal to top PCs should be strictly below total per-direction energy
    p = _pca.randomized_pca(op, 10, oversample=10, n_power=5, seed=0, xp=np)
    U = p["scores"] / p["singular_values"]
    e_noise, e_sd = _joint.estimate_noise_energy(op, U, n_noise=48, seed=0)
    assert e_noise > 0 and e_sd >= 0
    assert e_noise < float(p["singular_values"][0] ** 2)

    # Pareto knee on concave frontier
    w = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    v_rna = np.array([1.00, 0.96, 0.90, 0.70, 0.30])
    v_atac = np.array([0.25, 0.65, 0.92, 0.97, 1.00])
    knee = _joint.find_pareto_knee(w, v_rna, v_atac)
    assert knee["w_utopia"] == 0.5
    assert knee["w_geom"] == 0.5
    assert knee["w_min_retention"] == 0.5


def test_rank_scan_core_qr_cca_and_plateau():
    rng = np.random.default_rng(7)
    n, k_true, k_max = 300, 4, 10
    lib = np.repeat(["L0", "L1", "L2"], n // 3)
    qc = rng.standard_normal((n, 2))
    qc_sp = _joint.spline_expand(qc, n_knots=4)
    assert qc_sp.shape == (n, 10)  # 2 columns x (4 + 3 - 2) = 10 basis columns

    # Shared signal in first 4 cols + independent noise + QC contamination in col 4
    latent = rng.standard_normal((n, k_true))
    za = np.column_stack([
        latent + 0.15 * rng.standard_normal((n, k_true)),
        2.0 * qc[:, 0:1] + 0.2 * rng.standard_normal((n, 1)),
        rng.standard_normal((n, k_max - k_true - 1)),
    ])
    zb = np.column_stack([
        latent + 0.15 * rng.standard_normal((n, k_true)),
        2.0 * qc[:, 0:1] + 0.2 * rng.standard_normal((n, 1)),
        rng.standard_normal((n, k_max - k_true - 1)),
    ])
    qa, qb, grp = _joint.prepare_feature_half_qr(za, zb, qc=qc_sp, library=lib, scope="pooled")
    spec = _joint.prefix_cca_spectra(qa, qb, grp, [4, 6, 8, 10], n_permutations=20, seed=0)
    # All 4 true directions exceed null; QC-only direction was projected out!
    assert [s["reproducible"] for s in spec] == [4, 4, 4, 4]

    sel = _joint.select_rank_plateau([4, 6, 8, 10], [4.0, 4.0, 4.0, 4.0], plateau_gain=1.0)
    assert sel["plateau_found"] is True
    assert sel["scan_pca_rank"] == 4
    assert sel["inferred_rank"] == 4

    # Pure noise: 0 reproducible directions
    za_n = rng.standard_normal((n, 8))
    zb_n = rng.standard_normal((n, 8))
    qa_n, qb_n, grp_n = _joint.prepare_feature_half_qr(
        za_n, zb_n, library=lib, scope="within_library"
    )
    spec_n = _joint.prefix_cca_spectra(qa_n, qb_n, grp_n, [4, 8], n_permutations=20, seed=1)
    assert all(s["reproducible"] == 0 for s in spec_n)


# --------------------------------------------------------------------------
# End-to-end AnnData API tests: joint_pca, mcv_weight_sweep, joint_rank_scan
# --------------------------------------------------------------------------

def test_joint_pca_end_to_end_w_alpha_gica_and_h5ad(tmp_path):
    rna, atac, _ = _planted_multiome(seed=11, n_cells=300, n_genes=160, n_peaks=200)
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu")

    joint_w = pf.tl.joint_pca(
        {"rna": rna, "atac": atac},
        n_comps=8,
        w=0.65,
        sample_key="library",
        n_noise=32,
        check_seed=1,
        device="cpu",
    )
    assert joint_w.shape == (300, 360)
    assert "X_pf_joint_pca" in joint_w.obsm
    assert "pf_joint_pca_components" in joint_w.varm
    spec = joint_w.uns["pf_joint_pca"]
    assert spec["modalities"] == ["rna", "atac"]
    assert spec["feature_offsets"] == {"rna": [0, 160], "atac": [160, 360]}
    assert abs(spec["w"] - 0.65) < 1e-12
    assert spec["alpha"] is not None
    assert "independent_sketch_agreement" in spec["provenance"]
    assert spec["provenance"]["independent_sketch_agreement"]["mean_squared_cosine"] > 0.9

    # Equivalent alpha must span the exact same PCA subspace
    joint_a = pf.tl.joint_pca(
        {"rna": rna, "atac": atac},
        n_comps=8,
        alpha=spec["alpha"],
        noise_energy=spec["noise_energy"],
        device="cpu",
    )
    agree = _pca.subspace_agreement(
        joint_w.obsm["X_pf_joint_pca"][:, :5],
        joint_a.obsm["X_pf_joint_pca"][:, :5],
    )
    assert agree["min_canonical_correlation"] > 0.999

    # Plugs directly into tl.gica + get.pcs
    pcs_df = pf.get.pcs(joint_w, key="pf_joint_pca")
    assert pcs_df.shape == (300, 8)
    pf.tl.gica(joint_w, n_comps=5, use_key="pf_joint_pca", contrast="jade", device="cpu")
    assert joint_w.obsm["X_pf_gica"].shape == (300, 5)

    # .h5ad round-trip
    h5 = tmp_path / "joint_pca.h5ad"
    joint_w.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    np.testing.assert_allclose(
        reloaded.obsm["X_pf_joint_pca"], joint_w.obsm["X_pf_joint_pca"]
    )
    assert reloaded.uns["pf_joint_pca"]["feature_offsets"]["rna"].tolist() == [0, 160]


def test_mcv_weight_sweep_hybrid_feature_split_and_plot(tmp_path):
    rna, atac, _ = _planted_multiome(
        seed=17, n_cells=500, n_genes=240, n_peaks=300,
        n_shared=2, n_rna_only=2, n_atac_only=2,
    )
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=8, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=8, device="cpu")

    mcv = pf.tl.mcv_weight_sweep(
        rna,
        atac,
        weights=[0.0, 0.2, 0.5, 0.8, 1.0],
        eval_ks=[4, 8],
        primary_k=8,
        mode="hybrid",
        sample_key="library",
        n_noise=32,
        noise_n_comps=8,
        oversample=10,
        n_power=5,
        seed=0,
        device="cpu",
        target=rna,
    )
    assert "pf_mcv_weight_sweep" in rna.uns
    assert 0.0 < mcv["recommended_w"] < 1.0
    assert mcv["primary_scope"] == "within_sample"

    tbl = pf.get.mcv_weight_table(mcv, k=8)
    assert set(tbl["key"]) == {"w_0.0000", "w_0.2000", "w_0.5000", "w_0.8000", "w_1.0000", "rand"}
    # Zero-leakage check: random orthonormal basis must have ~0 held-out excess R^2
    rand_row = tbl[tbl["key"] == "rand"].iloc[0]
    assert abs(rand_row["rna_pool_excess_r2"]) < 0.01
    assert abs(rand_row["atac_pool_excess_r2"]) < 0.01
    # Unimodal endpoints must retain strong held-out excess signal
    w0 = tbl[tbl["key"] == "w_0.0000"].iloc[0]
    w1 = tbl[tbl["key"] == "w_1.0000"].iloc[0]
    assert w0["rna_within_excess_r2"] > 0.05
    assert w1["atac_within_excess_r2"] > 0.02

    # feature_split fallback mode works identically
    mcv_fs = pf.tl.mcv_weight_sweep(
        rna, atac, weights=[0.0, 0.5, 1.0], eval_ks=[6], mode="feature_split",
        n_noise=24, noise_n_comps=6, oversample=8, n_power=4, seed=1, device="cpu",
    )
    assert mcv_fs["mode"] == "feature_split"
    assert mcv_fs["primary_scope"] == "pooled"

    # .h5ad round-trip on target AnnData
    h5 = tmp_path / "mcv.h5ad"
    rna.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    t_orig = pf.get.mcv_weight_table(rna, k=8, include_random=False)
    t_rel = pf.get.mcv_weight_table(reloaded, k=8, include_random=False)
    np.testing.assert_allclose(
        t_orig["rna_within_excess_r2"], t_rel["rna_within_excess_r2"], rtol=1e-6
    )

    # Plotting smoke test (accepts both dict and AnnData)
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    png = tmp_path / "mcv.png"
    fig = pf.pl.mcv_weight_sweep(mcv, save=png)
    assert len(fig.axes) == 2 and png.stat().st_size > 0
    plt.close(fig)


def test_joint_rank_scan_recovers_planted_rank_and_plots(tmp_path):
    rna, atac, _ = _planted_multiome(
        seed=23, n_cells=600, n_genes=240, n_peaks=320,
        n_shared=3, n_rna_only=1, n_atac_only=1,
        with_coords=True,
    )
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=8, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=8, device="cpu")

    scan = pf.tl.joint_rank_scan(
        rna,
        atac,
        candidates=[3, 6, 10, 14],
        w=0.5,
        n_folds=2,
        library_key="library",
        qc_keys=["qc_score"],
        spline_knots=4,
        peak_block_bp=1_000_000,
        n_permutations=15,
        plateau_gain=1.0,
        n_noise=32,
        noise_n_comps=10,
        oversample=10,
        n_power=5,
        seed=0,
        device="cpu",
        target=rna,
    )
    assert "pf_joint_rank_scan" in rna.uns
    assert scan["params"]["atac_split_mode"] == "alternating_blocks"
    assert set(scan["scopes"]) == {"pooled", "within_library"}
    # 5 planted programs (3 shared + 1 RNA + 1 ATAC); plateau must land around 5
    assert 4 <= scan["selected_rank"] <= 6
    assert 4 <= scan["scopes"]["within_library"]["inferred_rank"] <= 6

    tbl = pf.get.joint_rank_scan_table(scan, scope="pooled")
    assert list(tbl.index) == [3, 6, 10, 14]
    assert {
        "mean_reproducible", "std_reproducible", "mean_null_max_r", "gain_to_next",
    } <= set(tbl.columns)
    spec_tbl = pf.get.joint_rank_spectra_table(scan, scope="pooled", pca_rank=6)
    assert len(spec_tbl) == 2 * 6  # 2 folds x 6 directions

    # Random peak split fallback when peaks have no genomic coordinates
    rna_nc, atac_nc, _ = _planted_multiome(
        seed=29, n_cells=300, n_genes=120, n_peaks=160, with_coords=False
    )
    pf.pp.residual_null(rna_nc, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.pp.residual_null(
        atac_nc, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu"
    )
    scan_nc = pf.tl.joint_rank_scan(
        rna_nc, atac_nc, candidates=[4, 8], w=0.5, n_folds=2, n_permutations=10,
        n_noise=24, noise_n_comps=8, oversample=8, n_power=4, seed=0, device="cpu",
    )
    assert scan_nc["params"]["atac_split_mode"] == "random"
    assert scan_nc["selected_rank"] >= 3

    # .h5ad round-trip on target AnnData
    h5 = tmp_path / "rank_scan.h5ad"
    rna.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    np.testing.assert_allclose(
        pf.get.joint_rank_scan_table(rna, scope="pooled")["mean_reproducible"],
        pf.get.joint_rank_scan_table(reloaded, scope="pooled")["mean_reproducible"],
    )

    # Plotting smoke test
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    png = tmp_path / "rank_scan.png"
    fig = pf.pl.joint_rank_scan(scan, save=png)
    assert len(fig.axes) == 2 and png.stat().st_size > 0
    plt.close(fig)


def test_unimodal_rank_scan_rna_and_atac(tmp_path):
    rna, atac, _ = _planted_multiome(
        seed=31, n_cells=500, n_genes=240, n_peaks=300,
        n_shared=3, n_rna_only=1, n_atac_only=1, with_coords=True,
    )
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=8, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=8, device="cpu")

    # Unimodal NB RNA (4 planted RNA factors: 3 shared + 1 RNA-only)
    s_rna = pf.tl.rank_scan(
        rna, candidates=[3, 6, 10], n_folds=2, library_key="library",
        n_permutations=12, oversample=10, n_power=5, seed=0, device="cpu",
    )
    assert "pf_rank_scan" in rna.uns
    assert s_rna["params"]["split_mode"] == "random"
    assert 3 <= s_rna["selected_rank"] <= 5
    tbl = pf.get.rank_scan_table(rna, scope="pooled")
    assert list(tbl.index) == [3, 6, 10]

    # Unimodal Bernoulli ATAC (4 planted ATAC factors, 1 Mb alternating blocks)
    s_atac = pf.tl.rank_scan(
        atac, candidates=[3, 6, 10], n_folds=2,
        n_permutations=12, oversample=10, n_power=5, seed=0, device="cpu",
    )
    assert s_atac["params"]["split_mode"] == "alternating_blocks"
    assert 3 <= s_atac["selected_rank"] <= 5

    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    png = tmp_path / "unimodal_rank_scan.png"
    fig = pf.pl.rank_scan(rna, save=png)
    assert len(fig.axes) == 2 and png.stat().st_size > 0
    plt.close(fig)


@requires_gpu
def test_joint_gpu_matches_cpu():
    rna, atac, _ = _planted_multiome(seed=37, n_cells=400, n_genes=180, n_peaks=220)
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu")

    # 1. joint_pca GPU vs CPU
    jc = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=6, w=0.6, n_noise=32, seed=0, device="cpu"
    )
    jg = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=6, w=0.6, n_noise=32, seed=0, device="gpu"
    )
    agree = _pca.subspace_agreement(jc.obsm["X_pf_joint_pca"], jg.obsm["X_pf_joint_pca"])
    assert agree["min_canonical_correlation"] > 0.999
    np.testing.assert_allclose(
        jc.uns["pf_joint_pca"]["singular_values"],
        jg.uns["pf_joint_pca"]["singular_values"],
        rtol=1e-3,
    )

    # 2. mcv_weight_sweep GPU vs CPU
    mc = pf.tl.mcv_weight_sweep(
        rna, atac, weights=[0.0, 0.5, 1.0], eval_ks=[6], n_noise=24, noise_n_comps=6,
        oversample=10, n_power=5, seed=0, device="cpu",
    )
    mg = pf.tl.mcv_weight_sweep(
        rna, atac, weights=[0.0, 0.5, 1.0], eval_ks=[6], n_noise=24, noise_n_comps=6,
        oversample=10, n_power=5, seed=0, device="gpu",
    )
    assert mc["recommended_w"] == mg["recommended_w"]
    tc = pf.get.mcv_weight_table(mc, k=6, include_random=False)
    tg = pf.get.mcv_weight_table(mg, k=6, include_random=False)
    np.testing.assert_allclose(
        tc["rna_pool_excess_r2"], tg["rna_pool_excess_r2"], rtol=1e-3, atol=1e-4
    )
    np.testing.assert_allclose(
        tc["atac_pool_excess_r2"], tg["atac_pool_excess_r2"], rtol=1e-3, atol=1e-4
    )

    # 3. joint_rank_scan GPU vs CPU
    sc = pf.tl.joint_rank_scan(
        rna, atac, candidates=[4, 8], w=0.5, n_folds=2, library_key="library",
        n_permutations=10, n_noise=24, noise_n_comps=8, oversample=10, n_power=5,
        seed=0, device="cpu",
    )
    sg = pf.tl.joint_rank_scan(
        rna, atac, candidates=[4, 8], w=0.5, n_folds=2, library_key="library",
        n_permutations=10, n_noise=24, noise_n_comps=8, oversample=10, n_power=5,
        seed=0, device="gpu",
    )
    assert sc["selected_rank"] == sg["selected_rank"]
    np.testing.assert_allclose(
        pf.get.joint_rank_scan_table(sc, scope="pooled")["mean_reproducible"],
        pf.get.joint_rank_scan_table(sg, scope="pooled")["mean_reproducible"],
    )


def test_modality_balanced_jade_on_joint_pca(tmp_path):
    rna, atac, _ = _planted_multiome(seed=41, n_cells=360, n_genes=160, n_peaks=220)
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu")
    joint = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=5, w=0.6, n_noise=24, seed=0, device="cpu"
    )

    pf.tl.gica(
        joint, n_comps=5, use_key="pf_joint_pca", key_added="gica_pooled", device="cpu"
    )
    pf.tl.gica(
        joint,
        n_comps=5,
        use_key="pf_joint_pca",
        key_added="gica_balanced",
        modality_weights="balanced",
        device="cpu",
    )
    spec_p = joint.uns["gica_pooled"]
    spec_b = joint.uns["gica_balanced"]

    # Shared whitening K means W_balanced @ W_pooled.T is orthogonal, and reconstruction holds
    np.testing.assert_allclose(spec_p["K"], spec_b["K"], atol=1e-12)
    rel = spec_b["W"] @ spec_p["W"].T
    np.testing.assert_allclose(rel @ rel.T, np.eye(5), atol=1e-8)
    assert spec_b["reconstruction_relative_error"] < 1e-8
    diag = spec_b["diagnostics"]
    assert diag["objective_weights"] == {"rna": 0.5, "atac": 0.5}
    assert set(diag["assay_diagonal_fraction"]) == {"rna", "atac"}
    assert set(diag["raw_assay_cumulant_norm"]) == {"rna", "atac"}
    assert 0.0 < diag["assay_weighted_diagonal_fraction"] <= 1.0 + 1e-6

    # Custom weights + validation errors
    pf.tl.gica(
        joint,
        n_comps=5,
        use_key="pf_joint_pca",
        key_added="gica_custom",
        modality_weights={"rna": 0.7, "atac": 0.3},
        device="cpu",
    )
    assert joint.uns["gica_custom"]["diagnostics"]["objective_weights"] == {
        "rna": 0.7, "atac": 0.3
    }
    with pytest.raises(ValueError, match="sum to 1"):
        pf.tl.gica(
            joint, n_comps=5, use_key="pf_joint_pca",
            modality_weights={"rna": 0.5, "atac": 0.2}, device="cpu",
        )
    with pytest.raises(ValueError, match="contrast='jade'"):
        pf.tl.gica(
            joint, n_comps=5, use_key="pf_joint_pca", contrast="picard",
            modality_weights="balanced", device="cpu",
        )

    # .h5ad round-trip
    h5 = tmp_path / "balanced_gica.h5ad"
    joint.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    np.testing.assert_allclose(
        reloaded.obsm["X_gica_balanced"], joint.obsm["X_gica_balanced"]
    )


@requires_gpu
def test_modality_balanced_jade_gpu_matches_cpu():
    rna, atac, _ = _planted_multiome(seed=43, n_cells=320, n_genes=140, n_peaks=180)
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=6, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=6, device="cpu")
    joint = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=5, w=0.5, n_noise=24, seed=0, device="cpu"
    )
    pf.tl.gica(
        joint, n_comps=5, use_key="pf_joint_pca", key_added="bal_cpu",
        modality_weights="balanced", device="cpu",
    )
    pf.tl.gica(
        joint, n_comps=5, use_key="pf_joint_pca", key_added="bal_gpu",
        modality_weights="balanced", device="gpu",
    )
    i, j, corr = pf._stability.matched_columns(
        joint.obsm["X_bal_cpu"], joint.obsm["X_bal_gpu"]
    )
    assert corr.min() > 0.9999
    assert (
        abs(
            joint.uns["bal_cpu"]["diagnostics"]["assay_weighted_diagonal_fraction"]
            - joint.uns["bal_gpu"]["diagnostics"]["assay_weighted_diagonal_fraction"]
        )
        < 1e-6
    )
