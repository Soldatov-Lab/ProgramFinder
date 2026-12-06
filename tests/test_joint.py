"""Tests for weighted joint PCA, MCV weight sweep, prefix-CCA rank scans, and balanced JADE."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

import programfinder as pf
from programfinder import _joint
from programfinder._backend import gpu_available
from programfinder._pca import CentredOperator
from programfinder._residual import BernoulliResidualOperator, NBResidualOperator

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="no CUDA device")


# --------------------------------------------------------------------------
# Synthetic multiome generator & shared fixture
# --------------------------------------------------------------------------

def _planted_multiome(
    seed: int = 0,
    n_cells: int = 400,
    n_genes: int = 200,
    n_peaks: int = 260,
    n_shared: int = 2,
    n_rna_only: int = 2,
    n_atac_only: int = 2,
):
    """Planted paired RNA (NB/Poisson) + ATAC (Bernoulli) AnnData pair."""
    rng = np.random.default_rng(seed)
    n_prog = n_shared + n_rna_only + n_atac_only
    Z = np.zeros((n_cells, n_prog), dtype=np.float64)
    block = n_cells // (n_prog + 1)
    for k in range(n_prog):
        Z[k * block : (k + 1) * block, k] = 1.0
    Z -= Z.mean(axis=0, keepdims=True)

    rna_idx = list(range(n_shared)) + list(range(n_shared, n_shared + n_rna_only))
    F_rna = np.zeros((n_genes, n_prog), dtype=np.float64)
    g_blk = min(24, n_genes // max(len(rna_idx), 1))
    for i, k in enumerate(rna_idx):
        F_rna[i * g_blk : (i + 1) * g_blk, k] = rng.uniform(1.1, 1.6, g_blk)
    rna_depth = rng.lognormal(2.2, 0.25, n_cells)
    mu = np.exp(np.clip(-2.6 + 1.15 * (Z @ F_rna.T), -10.0, 4.0)) * rna_depth[:, None]
    X_rna = sparse.csr_matrix(rng.poisson(mu).astype(np.float32))

    atac_idx = list(range(n_shared)) + list(range(n_shared + n_rna_only, n_prog))
    F_atac = np.zeros((n_peaks, n_prog), dtype=np.float64)
    p_blk = min(30, n_peaks // max(len(atac_idx), 1))
    for i, k in enumerate(atac_idx):
        F_atac[i * p_blk : (i + 1) * p_blk, k] = rng.uniform(1.3, 1.9, p_blk)
    atac_frags = rng.integers(800, 3200, n_cells).astype(np.float64)
    sf_a = atac_frags / atac_frags.mean()
    eta = -2.4 + np.log(sf_a)[:, None] + 1.05 * (Z @ F_atac.T)
    atac_prob = -np.expm1(-np.exp(eta))
    X_atac = sparse.csr_matrix(
        (rng.random((n_cells, n_peaks)) < atac_prob).astype(np.float32)
    )

    obs_names = [f"cell_{i}" for i in range(n_cells)]
    libs = np.array([f"lib_{i % 3}" for i in range(n_cells)])
    qc_rna = np.log1p(np.asarray(X_rna.sum(axis=1)).ravel())
    qc_atac = np.log1p(atac_frags)

    rna = ad.AnnData(X=X_rna)
    rna.obs_names = obs_names
    rna.var_names = [f"gene_{j}" for j in range(n_genes)]
    rna.obs["library"] = libs
    rna.obs["qc_rna"] = qc_rna

    # Assign peaks across chr1, chr2, and a tiny single-block chrM to cover contig edge case
    chroms, starts, ends = [], [], []
    for j in range(n_peaks):
        if j >= n_peaks - 4:
            ch = "chrM"
            st = 1_000 + (j - (n_peaks - 4)) * 2_000
        else:
            ch = f"chr{(j % 2) + 1}"
            st = (j // 2) * 200_000 + 1_000
        chroms.append(ch)
        starts.append(st)
        ends.append(st + 500)
    atac = ad.AnnData(X=X_atac)
    atac.obs_names = obs_names
    atac.var_names = [f"{c}:{s}-{e}" for c, s, e in zip(chroms, starts, ends, strict=True)]
    atac.obs["library"] = libs
    atac.obs["atac_frags"] = atac_frags
    atac.obs["qc_atac"] = qc_atac
    return rna, atac


@pytest.fixture(scope="module")
def paired_multiome():
    rna, atac = _planted_multiome(seed=17, n_cells=480, n_genes=220, n_peaks=280)
    pf.pp.residual_null(rna, model="nb", clip="auto", depth_bins=8, device="cpu")
    pf.pp.residual_null(atac, model="bernoulli", depth_key="atac_frags", depth_bins=8, device="cpu")
    return rna, atac


# --------------------------------------------------------------------------
# Unit tests: StackedOperator, weights, Frobenius, nested QR, Pareto knee, CCA
# --------------------------------------------------------------------------

def test_stacked_operator_adjoint_blockwise_and_frobenius():
    rng = np.random.default_rng(1)
    n, n0, n1 = 80, 40, 50
    X0 = sparse.csr_matrix(rng.poisson(2.0, size=(n, n0)).astype(np.float32))
    X1 = sparse.csr_matrix((rng.random((n, n1)) < 0.15).astype(np.float32))
    depths = rng.uniform(500, 1500, n)

    for db in (8, None):
        b0 = CentredOperator(NBResidualOperator(X0, depth_bins=db, device="cpu"))
        b1 = CentredOperator(
            BernoulliResidualOperator(X1, depths=depths, depth_bins=db, device="cpu")
        )
        stack = pf.StackedOperator([b0, b1], weights=[0.7, 1.3], names=["rna", "atac"])
        assert stack.shape == (n, n0 + n1)

        V = rng.standard_normal((n0 + n1, 5)).astype(np.float32)
        U = rng.standard_normal((n, 5)).astype(np.float32)
        # Adjoint identity: <S V, U> == <V, S^T U>
        lhs = float(np.sum(stack.matmat(V).astype(np.float64) * U.astype(np.float64)))
        rhs = float(np.sum(V.astype(np.float64) * stack.rmatmat(U).astype(np.float64)))
        np.testing.assert_allclose(lhs, rhs, rtol=1e-4, atol=1e-4)

        # Exact column_sumsq works for both binned and depth_bins=None
        f_exact = _joint.estimate_frobenius_sq(b0, exact=True)
        f_hutch = _joint.estimate_frobenius_sq(b0, exact=False, n_probes=128, seed=0)
        assert f_exact > 0.0 and abs(f_hutch - f_exact) / f_exact < 0.25


def test_weight_parameterization_pareto_knee_and_nested_qr():
    n0, n1 = 30.0, 210.0
    for alpha in (-0.5, 0.0, 0.5, 1.0, 1.5):
        w = _joint.alpha_to_weight(alpha, n0, n1)
        assert 0.0 < w < 1.0
        np.testing.assert_allclose(_joint.weight_to_alpha(w, n0, n1), alpha, atol=1e-12)
    assert _joint.weight_to_alpha(0.0, n0, n1) is None
    assert _joint.weight_to_alpha(1.0, n0, n1) is None
    assert _joint.weight_to_alpha(0.5, 10.0, 10.0) == 1.0

    # Equal-weight default & explicit 3-modality weights
    res3 = _joint.resolve_joint_weights({"a": 10.0, "b": 40.0, "c": 90.0}, weights=[1.0, 2.0, 3.0])
    assert res3["w"] is None and res3["block_weights"] == {"a": 1.0, "b": 2.0, "c": 3.0}
    res2 = _joint.resolve_joint_weights({"rna": n0, "atac": n1}, weights={"rna": 1.0, "atac": 0.5})
    assert 0.0 < res2["w"] < 1.0

    # Pareto knee minimizes Euclidean distance to (100%, 100%) in endpoint-retention plane
    w_arr = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    v0 = np.array([1.0, 0.96, 0.90, 0.70, 0.40])
    v1 = np.array([0.40, 0.75, 0.92, 0.97, 1.0])
    knee = _joint.find_pareto_knee(w_arr, v0, v1)
    assert knee["w_utopia"] == pytest.approx(0.5)
    assert knee["rna_pct_at_utopia"] == pytest.approx(90.0)
    assert knee["atac_pct_at_utopia"] == pytest.approx(92.0)

    # Non-positive endpoint falls back cleanly without flipping retention signs
    knee_neg = _joint.find_pareto_knee(w_arr, np.array([-0.1, 0.0, 0.1, 0.2, 0.3]), v1)
    assert knee_neg["used_minmax_fallback"] is True
    assert np.isnan(knee_neg["rna_pct_at_utopia"]) and 0.0 <= knee_neg["w_utopia"] <= 1.0
    assert np.isnan(knee_neg["w_geom"]) and np.isnan(knee_neg["w_min_retention"])

    # Nested incremental QR matches project_out_and_orth energy across prefixes
    rng = np.random.default_rng(5)
    Z = _joint.sample_indicator_basis(np.repeat(["s0", "s1", "s2"], 30))
    Q = _joint.orthonormal_basis(rng.standard_normal((90, 8)))
    Q[:, 2] = Z[:, 0]  # deliberately collinear with Z
    Q_orth, dims = _joint.nested_project_out_qr(Q, Z)
    assert dims[2] == dims[1]  # collinear column adds 0 dim
    for k in (2, 4, 8):
        ref = _joint.project_out_and_orth(Q[:, :k], Z)
        assert dims[k - 1] == ref.shape[1]
        np.testing.assert_allclose(
            Q_orth[:, : dims[k - 1]] @ Q_orth[:, : dims[k - 1]].T, ref @ ref.T, atol=1e-10
        )


def test_rank_scan_core_qr_cca_nuisance_and_plateau():
    rng = np.random.default_rng(7)
    n, k_true, k_max = 300, 4, 10
    lib = np.repeat(["L0", "L1", "L2"], n // 3)
    qc = rng.standard_normal((n, 2))
    qc_sp = _joint.spline_expand(qc, n_knots=4)
    assert qc_sp.shape == (n, 10)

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
    qa, qb, grp, nuis = _joint.prepare_feature_half_qr(
        za, zb, qc=qc_sp, library=lib, scope="pooled"
    )
    assert nuis is not None and nuis.shape[1] == 10
    spec = _joint.prefix_cca_spectra(
        qa, qb, grp, [4, 6, 8, 10], n_permutations=20, seed=0, nuisance_basis=nuis
    )
    counts = [s["reproducible"] for s in spec]
    assert counts[0] == k_true and counts[-1] == k_true
    sel = _joint.select_rank_plateau([4, 6, 8, 10], counts, plateau_gain=1.0)
    assert sel["plateau_found"] and sel["inferred_rank"] == k_true

    # Zero-rank all-zero matrix must raise (not slip past tol == 0)
    with pytest.raises(ValueError, match="full column rank"):
        _joint.prepare_feature_half_qr(np.zeros((60, 4)), np.zeros((60, 4)))

    # Effective dimension 2 * max_k > d_eff must raise
    with pytest.raises(ValueError, match="effective held-out dimension"):
        _joint.prepare_feature_half_qr(
            rng.standard_normal((16, 9)), rng.standard_normal((16, 9))
        )

    # Disjointness of stratified folds
    folds = _joint.stratified_kfold_splits(lib, 3, seed=0)
    seen = np.concatenate([te for _, te in folds])
    np.testing.assert_array_equal(np.sort(seen), np.arange(n))


# --------------------------------------------------------------------------
# Integration tests: joint_pca, MCV, rank scans, balanced JADE & stability
# --------------------------------------------------------------------------

def test_joint_pca_3mod_provenance_and_h5ad_roundtrip(paired_multiome, tmp_path):
    rna, atac = paired_multiome
    joint = pf.tl.joint_pca(
        {"rna": rna, "atac": atac},
        n_comps=4,
        w=0.5,
        sample_key="library",
        n_noise=24,
        noise_n_comps=4,
        oversample=8,
        n_power=4,
        seed=0,
        check_seed=1,
        device="cpu",
    )
    spec = joint.uns["pf_joint_pca"]
    assert joint.obsm["X_pf_joint_pca"].shape == (rna.n_obs, 4)
    assert joint.varm["pf_joint_pca_components"].shape == (rna.n_vars + atac.n_vars, 4)
    assert spec["provenance"]["independent_sketch_agreement"]["min_canonical_correlation"] > 0.98
    assert max(spec["provenance"]["centring_residual"].values()) < 1e-4
    assert spec["params"]["residual_key"] == {"rna": "pf_residual", "atac": "pf_residual"}

    # Passthrough noise_energy + 3-modality stack
    rna2 = rna.copy()
    j3 = pf.tl.joint_pca(
        {"rna": rna, "atac": atac, "rna2": rna2},
        n_comps=4,
        noise_energy={"rna": 10.0, "atac": 20.0, "rna2": 10.0},
        oversample=6,
        n_power=3,
        device="cpu",
    )
    assert j3.uns["pf_joint_pca"]["modalities"] == ["rna", "atac", "rna2"]

    h5 = tmp_path / "joint.h5ad"
    joint.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    np.testing.assert_allclose(
        reloaded.obsm["X_pf_joint_pca"], joint.obsm["X_pf_joint_pca"], rtol=1e-6
    )


def test_mcv_weight_sweep_hybrid_feature_split_and_close_weights(paired_multiome, tmp_path):
    rna, atac = paired_multiome
    # Close weights (0.50001 vs 0.50002) must NOT overwrite each other
    mcv = pf.tl.mcv_weight_sweep(
        rna,
        atac,
        weights=[0.0, 0.25, 0.50001, 0.50002, 0.75, 1.0],
        eval_ks=[4, 6],
        primary_k=6,
        mode="hybrid",
        sample_key="library",
        n_noise=24,
        noise_n_comps=6,
        oversample=8,
        n_power=4,
        seed=0,
        device="cpu",
        target=rna,
    )
    assert "pf_mcv_weight_sweep" in rna.uns
    assert mcv["primary_scope"] == "within_sample"
    assert mcv["params"]["atac_split_mode"] == "alternating_blocks"
    tbl = pf.get.mcv_weight_table(mcv, k=6, include_random=False)
    assert len(tbl) == 6  # all 6 distinct weights preserved

    tbl_rand = pf.get.mcv_weight_table(mcv, k=6)
    rand_row = tbl_rand[tbl_rand["key"] == "rand"].iloc[0]
    assert abs(rand_row["atac_pool_excess_r2"]) < 0.05

    mcv_fs = pf.tl.mcv_weight_sweep(
        rna, atac, weights=[0.0, 0.5, 1.0], eval_ks=[4], mode="feature_split",
        n_noise=16, noise_n_comps=4, oversample=6, n_power=3, seed=1, device="cpu",
    )
    assert mcv_fs["primary_scope"] == "pooled"

    # SciPy csr_array inputs must work cleanly in MCV (no matrix-only getnnz crash)
    atac_arr = atac.copy()
    atac_arr.X = sparse.csr_array(atac_arr.X)
    mcv_arr = pf.tl.mcv_weight_sweep(
        rna, atac_arr, weights=[0.0, 1.0], eval_ks=[4], mode="hybrid",
        n_noise=16, noise_n_comps=4, oversample=6, n_power=3, seed=2, device="cpu",
    )
    assert np.isfinite(mcv_arr["recommended_w"])

    h5 = tmp_path / "mcv.h5ad"
    rna.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    assert len(pf.get.mcv_weight_table(reloaded, k=6, include_random=False)) == 6


def test_joint_and_unimodal_rank_scans_including_rare_heldout_peak(paired_multiome, tmp_path):
    rna, atac = paired_multiome
    # Inject a singleton ATAC peak active in only 1 cell so one CV fold sees 0 train detections
    atac_rare = atac.copy()
    X_mod = atac_rare.X.tolil()
    X_mod[:, 0] = 0.0
    X_mod[0, 0] = 1.0
    atac_rare.X = X_mod.tocsr()
    pf.pp.residual_null(
        atac_rare, model="bernoulli", depth_key="atac_frags", depth_bins=8, device="cpu"
    )

    scan = pf.tl.joint_rank_scan(
        rna,
        atac_rare,
        candidates=np.array([4, 6, 8, 10]),
        w=0.5,
        n_folds=2,
        library_key="library",
        qc_keys=["qc_rna", "qc_atac"],
        spline_knots=4,
        n_permutations=20,
        n_noise=20,
        noise_n_comps=6,
        oversample=8,
        n_power=4,
        seed=0,
        device="cpu",
        target=rna,
    )
    assert scan["params"]["atac_split_mode"] == "alternating_blocks"
    assert 4 <= scan["selected_rank"] <= 8

    # Generator candidates must not be exhausted before _run_rank_scan
    scan_gen = pf.tl.joint_rank_scan(
        rna, atac, candidates=(k for k in (4, 6)), w=0.5,
        noise_energy={"rna": 10.0, "atac": 10.0}, n_folds=2, n_permutations=10,
        oversample=6, n_power=3, seed=0, device="cpu",
    )
    assert scan_gen["candidates"].tolist() == [4, 6]
    agg_multi = pf.get.joint_rank_scan_table(scan)
    assert agg_multi.index.names == ["scope", "pca_rank"]
    raw_df = pf.get.joint_rank_scan_table(scan, scope="pooled", aggregate=False)
    assert len(raw_df) == 2 * 4
    sp = pf.get.joint_rank_spectra_table(scan, scope="pooled", pca_rank=6)
    assert len(sp) == 2 * 6

    # Unimodal RNA: fixed dispersion=0.0, pre-normalized mean-1 size factors, and
    # held-out zero-train-count gene with clip=None (must not spike to ~1e5)
    rna_p = rna.copy()
    sf_norm = np.asarray(rna_p.X.sum(axis=1)).ravel().astype(np.float64)
    rna_p.obs["norm_sf"] = sf_norm / sf_norm.mean()
    X_rna_mod = rna_p.X.tolil()
    X_rna_mod[:, 0] = 0.0
    X_rna_mod[0, 0] = 3.0
    rna_p.X = X_rna_mod.tocsr()
    pf.pp.residual_null(
        rna_p, model="nb", residual="pearson", dispersion=0.0,
        depth_key="norm_sf", clip=None, depth_bins=8, device="cpu",
    )
    spec_p = pf.tl.joint._resolve_modality_spec(rna_p, residual_key="pf_residual")
    assert spec_p["dispersion"] == pytest.approx(0.0)
    assert spec_p["depth"].min() < 1.0  # mean-1 size factors preserved (not clamped to 1.0)
    np.testing.assert_allclose(spec_p["depth"], rna_p.obs["norm_sf"].to_numpy())

    rscan = pf.tl.rank_scan(
        rna_p, candidates=[2, 4, 6, 8], n_folds=2, library_key="library",
        qc_keys=["qc_rna"], spline_knots=4, n_permutations=20,
        oversample=8, n_power=4, seed=0, device="cpu",
    )
    assert 2 <= rscan["selected_rank"] <= 6
    assert len(pf.get.rank_scan_table(rna_p, scope="pooled")) == 4

    # Same-parity occupied bins (bins 0 and 2 on one chrom) keep whole bins intact
    ad_bins = ad.AnnData(X=sparse.csr_matrix(np.ones((4, 6), dtype=np.float32)))
    ad_bins.var_names = [
        "chr1:100-200", "chr1:300-400", "chr1:500-600",
        "chr1:2000100-2000200", "chr1:2000300-2000400", "chr1:2000500-2000600",
    ]
    bmask = pf.tl.joint._resolve_feature_mask(
        ad_bins, peak_block_bp=1_000_000, chrom_key="pf_chrom", pos_key="pf_mid"
    )
    assert bmask is not None
    assert bmask[:3].all() and (~bmask[3:]).all()

    # Pure-noise warning when selected_rank == 0
    rng = np.random.default_rng(77)
    ad_null = ad.AnnData(X=sparse.csr_matrix(rng.poisson(1.5, size=(240, 120)).astype(np.float32)))
    pf.pp.residual_null(ad_null, model="nb", depth_bins=8, device="cpu")
    with pytest.warns(UserWarning, match="selected_rank is 0"):
        null_scan = pf.tl.rank_scan(
            ad_null, candidates=[4, 8], n_folds=2, n_permutations=20,
            oversample=6, n_power=3, seed=0, device="cpu",
        )
    assert null_scan["selected_rank"] == 0


def test_balanced_jade_reordering_h5ad_and_stability_propagation(paired_multiome, tmp_path):
    rna, atac = paired_multiome
    joint = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=6, w=0.5,
        n_noise=20, noise_n_comps=6, oversample=8, n_power=4, seed=0, device="cpu",
    )
    pf.tl.gica(joint, n_comps=6, use_key="pf_joint_pca", key_added="pooled", device="cpu")
    pf.tl.gica(
        joint, n_comps=6, use_key="pf_joint_pca", key_added="bal",
        modality_weights="balanced", device="cpu",
    )
    diag = joint.uns["bal"]["diagnostics"]
    assert diag["objective_weights"] == {"rna": 0.5, "atac": 0.5}
    assert diag["criterion"] == pytest.approx(diag["assay_weighted_diagonal_fraction"])

    # Feature reordering must preserve the exact balanced-JADE solution via var["modality"]
    perm = np.random.default_rng(3).permutation(joint.n_vars)
    joint_perm = joint[:, perm].copy()
    pf.tl.gica(
        joint_perm, n_comps=6, use_key="pf_joint_pca", key_added="bal_perm",
        modality_weights="balanced", device="cpu",
    )
    assert joint_perm.uns["bal_perm"]["diagnostics"]["criterion"] == pytest.approx(
        diag["criterion"], rel=1e-4
    )

    # Stability propagation (schedules + bootstraps + split-half) uses balanced objective
    # and anchors split-half to the stored fit (even with non-default schedule_seed + reordering)
    pf.tl.gica(
        joint_perm, n_comps=6, use_key="pf_joint_pca", key_added="bal_sched",
        modality_weights="balanced", schedule_seed=7, device="cpu",
    )
    split_mask = (np.arange(joint_perm.n_vars) % 2) == 0
    pf.tl.gica_stability(
        joint_perm, key="bal_sched", schedules=(1, 2), bootstraps=3,
        split_mask=split_mask, split_schedules=(None, 1), device="cpu",
    )
    stab = joint_perm.uns["bal_sched"]["stability"]
    assert stab["schedule"]["base_criterion"] == pytest.approx(diag["criterion"], rel=1e-4)
    assert stab["schedule"]["worst_abs_r"].min() > 0.95
    assert stab["feature_bootstrap"]["worst_abs_r"].shape == (6,)
    assert stab["split_half"]["abs_cos_min"].shape == (6,)
    # Permute stored W rows on a copy to verify split_half follows stored component order
    joint_rot = joint_perm.copy()
    row_perm = np.array([5, 4, 3, 2, 1, 0])
    joint_rot.uns["bal_sched"]["W"] = joint_rot.uns["bal_sched"]["W"][row_perm]
    pf.tl.gica_stability(
        joint_rot, key="bal_sched", schedules=(), bootstraps=0,
        split_mask=split_mask, split_schedules=(None, 1), device="cpu",
    )
    np.testing.assert_allclose(
        joint_rot.uns["bal_sched"]["stability"]["split_half"]["abs_cos_min"],
        stab["split_half"]["abs_cos_min"][row_perm],
        atol=1e-12,
    )

    # Reload balanced fit from h5ad and re-run gica cleanly
    h5 = tmp_path / "bal.h5ad"
    joint.write_h5ad(h5)
    reloaded = ad.read_h5ad(h5)
    pf.tl.gica(
        reloaded, n_comps=6, use_key="pf_joint_pca", key_added="bal2",
        modality_weights={"rna": 0.4, "atac": 0.6}, device="cpu",
    )
    assert reloaded.uns["bal2"]["reconstruction_relative_error"] < 1e-6


def test_joint_plots_smoke(paired_multiome, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rna, atac = paired_multiome
    mcv = pf.tl.mcv_weight_sweep(
        rna, atac, weights=[0.0, 0.5, 1.0], eval_ks=[4], mode="feature_split",
        sample_key="library", n_noise=16, noise_n_comps=4, oversample=6, n_power=3, device="cpu",
    )
    scan = pf.tl.joint_rank_scan(
        rna, atac, candidates=[4, 6], w=0.5, n_folds=2, library_key="library",
        n_permutations=10, n_noise=16, noise_n_comps=4, oversample=6, n_power=3, device="cpu",
    )
    rscan = pf.tl.rank_scan(
        rna, candidates=[4, 6], n_folds=2, n_permutations=10, oversample=6, n_power=3, device="cpu"
    )
    for fn, obj, fname in (
        (pf.pl.mcv_weight_sweep, mcv, "mcv.png"),
        (pf.pl.joint_rank_scan, scan, "jscan.png"),
        (pf.pl.rank_scan, rscan, "rscan.png"),
    ):
        p = tmp_path / fname
        fig = fn(obj, save=p)
        assert len(fig.axes) == 2 and p.exists() and p.stat().st_size > 0
        plt.close(fig)


def test_joint_validation_errors(paired_multiome):
    rna, atac = paired_multiome
    rna_dup = rna.copy()
    rna_dup.obs_names = ["dup"] * rna.n_obs
    rna_rev = rna[::-1].copy()
    rna_no_null = ad.AnnData(X=rna.X.copy())
    rna_no_null.obs_names = rna.obs_names.copy()

    rna_op = CentredOperator(NBResidualOperator(rna.X, device="cpu"))
    cases = [
        (
            ValueError,
            "duplicate obs_names",
            lambda: pf.tl.joint_pca({"rna": rna_dup, "atac": atac}),
        ),
        (ValueError, "do not match", lambda: pf.tl.joint_pca({"rna": rna_rev, "atac": atac})),
        (
            KeyError,
            "pp.residual_null",
            lambda: pf.tl.joint_pca({"rna": rna_no_null, "atac": atac}),
        ),
        (KeyError, "pp.residual_null", lambda: pf.tl.rank_scan(rna_no_null, candidates=[4])),
        (
            ValueError,
            "peak_block_bp",
            lambda: pf.tl.rank_scan(atac, candidates=[4], peak_block_bp=0),
        ),
        (
            KeyError,
            "genomic coordinate",
            lambda: pf.tl.rank_scan(atac, candidates=[4], chrom_key="nope"),
        ),
        (ValueError, "split_mode", lambda: pf.tl.rank_scan(rna, candidates=[4], split_mode="bad")),
        (
            ValueError,
            "within_library",
            lambda: pf.tl.rank_scan(rna, candidates=[4], scopes=["within_library"]),
        ),
        (ValueError, "mode", lambda: pf.tl.mcv_weight_sweep(rna, atac, mode="bad")),
        (ValueError, "endpoints", lambda: pf.tl.mcv_weight_sweep(rna, atac, weights=[0.2, 0.8])),
        (ValueError, "n_obs", lambda: pf.tl.mcv_weight_sweep(rna, atac, eval_ks=[rna.n_obs])),
        (
            ValueError,
            "strictly positive",
            lambda: _joint.resolve_joint_weights({"a": 1.0, "b": 1.0}, weights=[0.0, 0.0]),
        ),
        (ValueError, "at least one", lambda: pf.StackedOperator([rna_op], weights=[0.0])),
    ]
    for exc, pat, fn in cases:
        with pytest.raises(exc, match=pat):
            fn()


@requires_gpu
def test_joint_gpu_matches_cpu(paired_multiome):
    rna, atac = paired_multiome
    jc = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=6, w=0.5,
        n_noise=20, noise_n_comps=6, oversample=8, n_power=4, seed=0, device="cpu",
    )
    jg = pf.tl.joint_pca(
        {"rna": rna, "atac": atac}, n_comps=6, w=0.5,
        n_noise=20, noise_n_comps=6, oversample=8, n_power=4, seed=0, device="gpu",
    )
    agree = pf._pca.subspace_agreement(jc.obsm["X_pf_joint_pca"], jg.obsm["X_pf_joint_pca"])
    assert agree["min_canonical_correlation"] > 0.99

    pf.tl.gica(jc, n_comps=6, use_key="pf_joint_pca", modality_weights="balanced", device="cpu")
    pf.tl.gica(jg, n_comps=6, use_key="pf_joint_pca", modality_weights="balanced", device="gpu")
    assert jc.uns["pf_gica"]["diagnostics"]["criterion"] == pytest.approx(
        jg.uns["pf_gica"]["diagnostics"]["criterion"], rel=1e-3
    )
