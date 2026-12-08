"""Unit and integration tests for tail geometry, orientation, pole classification, and plots."""

from __future__ import annotations

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import programfinder as pf
from programfinder import _feature_split, _poles


def _make_synthetic_adata(
    *,
    with_glm: bool = True,
    with_samples: bool = True,
    multimodal: bool = False,
    seed: int = 0,
):
    """Build a lightweight AnnData with planted two-tail, one-tail-repressed, one-tail (+/-),
    sample-confounded, and noise ICs (no GPU or cuglm required)."""
    rng = np.random.default_rng(seed)
    n_obs = 600
    n_rna = 120
    n_atac = 100 if multimodal else 0
    n_vars = n_rna + n_atac
    K = 6

    samples = np.repeat(["S0", "S1", "S2", "S3"], n_obs // 4)
    A = rng.standard_normal((n_obs, K))

    # c0: symmetric two-tail axis
    A[:60, 0] += 4.5
    A[60:120, 0] -= 4.5
    # c1: one-tail repressed (heavy + cell tail)
    A[:60, 1] += 5.5
    # c2: pure one-tail (+ heavy tail)
    A[:55, 2] += 6.0
    # c3: pure one-tail (- heavy tail -> orientation == -1)
    A[:55, 3] -= 6.0
    # c4: donor-confounded shift (single donor S3 shifted strongly -> bshare ~ 0.88)
    A[samples == "S3", 4] += 5.5
    # c5: noise / unconfirmed (Gaussian)

    L = rng.standard_normal((n_vars, K)) * 0.4
    for k in range(K):
        L[0:20, k] = 4.0 + rng.random(20)
        L[20:40, k] = -(4.0 + rng.random(20))
        if multimodal:
            L[n_rna : n_rna + 20, k] = 4.0 + rng.random(20)
            L[n_rna + 20 : n_rna + 40, k] = -(4.0 + rng.random(20))

    obs = pd.DataFrame(
        {"sample": samples if with_samples else np.repeat("S0", n_obs)},
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    var_names = [f"G{j}" for j in range(n_rna)] + [f"P{j}" for j in range(n_atac)]
    adata = ad.AnnData(
        X=np.zeros((n_obs, n_vars), dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=var_names),
    )
    adata.obsm["X_pf_gica"] = A.astype(np.float32)
    adata.varm["pf_gica_loadings"] = L.astype(np.float32)

    pca_key = "pf_joint_pca" if multimodal else "pf_pca"
    adata.uns[pca_key] = (
        {"modalities": ["rna", "atac"], "feature_offsets": {"rna": [0, n_rna], "atac": [n_rna, n_vars]}}
        if multimodal
        else {}
    )
    adata.uns["pf_gica"] = {"params": {"use_key": pca_key}}

    if not with_glm:
        return adata

    bshare = (
        _feature_split.between_sample_share(A, samples)
        if with_samples
        else np.full(K, np.nan, dtype=np.float64)
    )

    def _mock_glm(n_f: int, f_names: list[str], mod_name: str | None, atac_only_c3: bool = False):
        coef = rng.normal(0.0, 0.01, size=(n_f, K)).astype(np.float32)
        se = np.full((n_f, K), 0.02, dtype=np.float32)
        pval = np.full((n_f, K), 0.7, dtype=np.float64)
        qval = np.full((n_f, K), 0.8, dtype=np.float64)

        # c0 (two-tail) & c1 (one-tail repressed): both poles strongly supported
        for k in (0, 1):
            coef[0:20, k] = 0.22
            coef[20:40, k] = -0.20
            pval[0:40, k] = 1e-8
            qval[0:40, k] = 1e-6

        # c2 (one-tail +): only + pole supported; inject 3 non-sig large-coef outliers on -
        coef[0:20, 2] = 0.28
        pval[0:20, 2] = 1e-9
        qval[0:20, 2] = 1e-7
        coef[20:23, 2] = -0.45  # non-significant outliers (median must ignore!)
        coef[23:40, 2] = -0.02

        # c3 (one-tail -): only - pole supported (optionally ATAC-only in multimodal test)
        if not atac_only_c3:
            coef[20:40, 3] = -0.25
            pval[20:40, 3] = 1e-9
            qval[20:40, 3] = 1e-7

        # c4 (sample-confounded): raw coef ~ 0.14 looks significant before FWL rescaling,
        # but sqrt(1 - bshare) ~ 0.34 shrinks beta_within to ~0.048 < 0.06
        coef[0:20, 4] = 0.14
        pval[0:20, 4] = 1e-5
        qval[0:20, 4] = 1e-3

        return {
            "feature_names": np.asarray(f_names, dtype=str),
            "features": np.arange(n_f, dtype=np.int64),
            "coef": coef,
            "se": se,
            "pvalue": pval,
            "qvalue": qval,
            "status": np.zeros(n_f, dtype=np.int32),
            "built_half": np.where(np.arange(n_f) % 2 == 0, "B", "A").astype("U1"),
            "r_ab": np.full(K, 0.9, dtype=np.float64),
            "r_ab_within": np.array([0.85, 0.88, 0.90, 0.89, 0.08, 0.02], dtype=np.float64),
            "between_sample_share": bshare,
            "params": {
                "modality": mod_name,
                "sample_key": "sample" if with_samples else None,
                "alpha": 0.05,
            },
        }

    if multimodal:
        adata.uns["pf_gica"]["feature_split_glm_rna"] = _mock_glm(
            n_rna, [f"G{j}" for j in range(n_rna)], "rna", atac_only_c3=True
        )
        adata.uns["pf_gica"]["feature_split_glm_atac"] = _mock_glm(
            n_atac, [f"P{j}" for j in range(n_atac)], "atac", atac_only_c3=False
        )
    else:
        adata.uns["pf_gica"]["feature_split_glm"] = _mock_glm(
            n_rna, [f"G{j}" for j in range(n_rna)], None
        )
    return adata


def test_mad_tail_reach_and_orientation_invariance():
    rng = np.random.default_rng(42)
    n = 1000
    c_pos = rng.standard_normal(n)
    c_pos[:80] += 5.5
    c_neg = -c_pos
    c_two = rng.standard_normal(n)
    c_two[:70] += 4.5
    c_two[70:140] -= 4.5
    c_sparse = np.zeros(n)
    c_sparse[:30] = 4.0  # MAD == 0 -> SD fallback

    A = np.column_stack([c_pos, c_neg, c_two, c_sparse])
    tp, tn, tsym, z = _poles.mad_tail_reach(A)
    assert np.all(np.isfinite(tp)) and np.all(np.isfinite(tn)) and np.all(np.isfinite(z))
    assert tp[0] > 4.5 and tn[0] < 2.7 and tsym[0] < 0.5
    assert np.isclose(tp[0], tn[1]) and np.isclose(tn[0], tp[1])
    assert tsym[2] > 0.75 and min(tp[2], tn[2]) > 3.5
    assert tp[3] > 3.0  # sparse zero-MAD fallback works cleanly

    boot = _poles.bootstrap_activity_tails(A, n_boot=120, seed=0)
    assert boot["orientation"].tolist()[:3] == [1, -1, 0]

    det = _poles.bootstrap_activity_tails(A, n_boot=0)
    assert det["orientation"].tolist()[:3] == [1, -1, 0]

    with pytest.raises(ValueError, match="ci"):
        _poles.bootstrap_activity_tails(A, n_boot=10, ci=1.0)
    with pytest.raises(ValueError, match="tail_q"):
        _poles.mad_tail_reach(A, tail_q=0.5)


def test_sample_dominance_and_within_sample_corr():
    rng = np.random.default_rng(7)
    n = 400
    one_samp = np.repeat("S0", n)
    multi_samp = np.repeat(["S0", "S1", "S2", "S3"], n // 4)

    A = rng.standard_normal((n, 2))
    A[multi_samp == "S2", 0] += 6.0  # pure donor shift
    B = A.copy()
    B[:, 0] = rng.standard_normal(n)
    B[multi_samp == "S2", 0] += 6.0  # correlated only across donors, noise within donor
    B[:, 1] = 0.85 * A[:, 1] + 0.15 * rng.standard_normal(n)

    # Single sample -> NaN between_sample_share
    assert np.all(np.isnan(_feature_split.between_sample_share(A, one_samp)))
    bsh = _feature_split.between_sample_share(A, multi_samp)
    assert bsh[0] > 0.85 and bsh[1] < 0.05

    # Within-sample correlation collapses donor-only correlation while keeping within-donor
    r_glob = _feature_split.col_corr(A, B)
    r_within = _feature_split.within_sample_col_corr(A, B, multi_samp)
    assert r_glob[0] > 0.85 and abs(r_within[0]) < 0.2
    assert r_within[1] > 0.90

    _, _, _, z_mad = _poles.mad_tail_reach(A)
    dom_one = _poles.sample_tail_dominance(A, z_mad, one_samp, np.array([1, 0]))
    assert np.all(np.isnan(dom_one["between_sample_share"]))
    assert dom_one["top_sample"].tolist() == ["", ""]

    dom_multi = _poles.sample_tail_dominance(A, z_mad, multi_samp, np.array([1, 0]))
    assert dom_multi["top_sample"][0] == "S2"
    assert dom_multi["top_sample_tail_share"][0] > 0.95


def test_classify_poles_unimodal_and_program_features():
    adata = _make_synthetic_adata(with_glm=True, with_samples=True, multimodal=False)
    A_before = adata.obsm["X_pf_gica"].copy()

    pf.tl.classify_poles(adata, n_boot=100, seed=0)
    # Strictly non-destructive
    np.testing.assert_array_equal(adata.obsm["X_pf_gica"], A_before)

    tbl = pf.get.pole_table(adata)
    assert tbl["architecture"].tolist() == [
        "two_tail_axis",
        "one_tail_repressed",
        "one_tail",
        "one_tail",
        "unassessable_sample",
        "unconfirmed",
    ]
    assert tbl["primary_pole"].tolist()[:4] == ["+/-", "+", "+", "-"]
    assert tbl["orientation"].tolist()[2:4] == [1, -1]
    assert tbl.loc["c4", "top_sample"] == "S3"
    assert tbl.loc["c4", "between_sample_share"] > 0.80
    # Outlier-robust median beta_within keeps c2- flat despite 3 non-sig -0.45 outliers
    assert tbl.loc["c2", "beta_within_neg"] < 0.05
    # FWL rescaling collapsed c4+ below 0.055
    assert tbl.loc["c4", "beta_within_pos"] < 0.055

    # View-time threshold override without re-running tl.classify_poles
    strict = pf.get.pole_table(adata, min_tail_symmetry=0.999)
    assert strict.loc["c0", "architecture"] == "one_tail_repressed"

    # Oriented program_features: c3 is negatively oriented so pole="primary" returns "-" genes
    f_c3_prim = pf.get.program_features(adata, "c3", pole="primary")
    assert len(f_c3_prim) == 20
    assert (f_c3_prim["pole"] == "-").all()
    assert (f_c3_prim["signed_beta_within"] > 0.2).all()
    assert pf.get.program_features(adata, "c3", pole="opposite").empty

    # c1 is one_tail_repressed -> both primary and repressed have 20 genes
    assert len(pf.get.program_features(adata, "c1", pole="primary")) == 20
    assert len(pf.get.program_features(adata, "c1", pole="repressed")) == 20
    assert len(pf.get.program_features(adata, "c1", pole="both")) == 40

    # Copy-number flag joins orthogonally when present
    adata.uns["pf_gica"]["copy_number"] = {"copy_number": np.array([False, True, False, False, False, False])}
    tbl_cn = pf.get.pole_table(adata)
    assert tbl_cn["copy_number"].tolist() == [False, True, False, False, False, False]


def test_classify_poles_cell_only_and_copy():
    adata = _make_synthetic_adata(with_glm=False, with_samples=False)
    out = pf.tl.classify_poles(adata, n_boot=80, seed=0, copy=True)
    assert "poles" not in adata.uns["pf_gica"]
    tbl = pf.get.pole_table(out)
    assert tbl.loc["c0", "architecture"] == "two_tail_axis"
    assert tbl.loc["c2", "architecture"] == "one_tail"
    assert tbl.loc["c3", "primary_pole"] == "-"
    assert "between_sample_share" not in tbl.columns


def test_classify_poles_multimodal_and_h5ad_roundtrip(tmp_path):
    adata = _make_synthetic_adata(with_glm=True, with_samples=True, multimodal=True)
    pf.tl.classify_poles(adata, n_boot=80, seed=0)
    tbl = pf.get.pole_table(adata)

    # c3 is ATAC-only -> still detected as one_tail (-) via pooled multimodal support!
    assert tbl.loc["c3", "architecture"] == "one_tail"
    assert tbl.loc["c3", "primary_pole"] == "-"
    assert tbl.loc["c3", "n_sig_neg_rna"] == 0
    assert tbl.loc["c3", "n_sig_neg_atac"] == 20
    assert "beta_within_pos_rna" in tbl.columns and "beta_within_pos_atac" in tbl.columns

    f_atac = pf.get.program_features(adata, "c3", pole="primary", modality="atac")
    assert len(f_atac) == 20 and (f_atac["pole"] == "-").all()

    h5_path = tmp_path / "poles_roundtrip.h5ad"
    adata.write_h5ad(h5_path)
    reloaded = ad.read_h5ad(h5_path)
    pd.testing.assert_frame_equal(tbl, pf.get.pole_table(reloaded))


def test_pole_plots_smoke(tmp_path):
    adata = _make_synthetic_adata(with_glm=True, with_samples=True, multimodal=False)
    pf.tl.classify_poles(adata, n_boot=60, seed=0)

    p_sum = tmp_path / "summary.png"
    p_diag = tmp_path / "diag.png"
    fig1 = pf.pl.pole_summary(adata, labels={"c0": "Axis", "c2": "Burst"}, save=p_sum)
    fig2 = pf.pl.pole_diagnostics(adata, labels={"c0": "Axis", "c4": "Donor"}, save=p_diag)
    fig3 = pf.pl.pole_diagnostics(adata, components=["c1", 3])
    assert p_sum.exists() and p_sum.stat().st_size > 1000
    assert p_diag.exists() and p_diag.stat().st_size > 1000
    assert fig1 is not None and fig2 is not None and fig3 is not None

    # Cell-only plotting mode
    ad_cell = _make_synthetic_adata(with_glm=False, with_samples=False)
    pf.tl.classify_poles(ad_cell, n_boot=40, seed=0)
    fig4 = pf.pl.pole_summary(ad_cell)
    fig5 = pf.pl.pole_diagnostics(ad_cell, components=[0, 2])
    assert fig4 is not None and fig5 is not None
    plt.close("all")
