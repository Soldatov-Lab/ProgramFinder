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


def _make_synthetic_adata(*, with_glm=True, with_samples=True, multimodal=False, seed=0):
    """Lightweight AnnData with planted two-tail, one-tail-repressed, one-tail (+/-),
    donor-confounded, and noise ICs (CPU-only; multimodal mirrors ``tl.joint_pca``)."""
    rng = np.random.default_rng(seed)
    n_obs, n_rna, n_atac, K = 600, 120, (100 if multimodal else 0), 6
    n_vars = n_rna + n_atac
    samples = np.repeat(["S0", "S1", "S2", "S3"], n_obs // 4)
    A = rng.standard_normal((n_obs, K))
    A[:60, 0] += 4.5
    A[60:120, 0] -= 4.5  # c0: two-tail axis
    A[:60, 1] += 5.5  # c1: one-tail repressed
    A[:55, 2] += 6.0  # c2: pure one-tail (+)
    A[:55, 3] -= 6.0  # c3: pure one-tail (-)
    A[samples == "S3", 4] += 5.5  # c4: donor-confounded (bshare ~ 0.88)

    L = rng.standard_normal((n_vars, K)) * 0.4
    for k in range(K):
        L[0:20, k], L[20:40, k] = 4.0 + rng.random(20), -(4.0 + rng.random(20))
        if multimodal:
            L[n_rna : n_rna + 20, k] = 4.0 + rng.random(20)
            L[n_rna + 20 : n_rna + 40, k] = -(4.0 + rng.random(20))

    rna_names = [f"G{j}" for j in range(n_rna)]
    atac_names = [f"P{j}" for j in range(n_atac)]
    if multimodal:
        # Match tl.joint_pca's exact var layout: prefixed index + bare var["feature_name"]
        var_df = pd.DataFrame(
            {
                "modality": ["rna"] * n_rna + ["atac"] * n_atac,
                "feature_name": rna_names + atac_names,
            },
            index=pd.Index([f"rna:{g}" for g in rna_names] + [f"atac:{p}" for p in atac_names]),
        )
    else:
        var_df = pd.DataFrame(index=pd.Index(rna_names))

    obs = pd.DataFrame(
        {"sample": samples if with_samples else np.repeat("S0", n_obs)},
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    adata = ad.AnnData(X=np.zeros((n_obs, n_vars), dtype=np.float32), obs=obs, var=var_df)
    adata.obsm["X_pf_gica"] = A.astype(np.float32)
    adata.varm["pf_gica_loadings"] = L.astype(np.float32)
    pca_key = "pf_joint_pca" if multimodal else "pf_pca"
    adata.uns[pca_key] = (
        {
            "modalities": ["rna", "atac"],
            "feature_offsets": {"rna": [0, n_rna], "atac": [n_rna, n_vars]},
        }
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

    def _mock_glm(n_f, f_names, mod_name, atac_only_c3=False):
        coef = rng.normal(0.0, 0.01, size=(n_f, K)).astype(np.float32)
        se = np.full((n_f, K), 0.02, dtype=np.float32)
        pval, qval = np.full((n_f, K), 0.7), np.full((n_f, K), 0.8)
        for k in (0, 1):
            coef[0:20, k], coef[20:40, k] = 0.22, -0.20
            pval[0:40, k], qval[0:40, k] = 1e-8, 1e-6
        coef[0:20, 2], pval[0:20, 2], qval[0:20, 2] = 0.28, 1e-9, 1e-7
        coef[20:23, 2], coef[23:40, 2] = -0.45, -0.02  # non-sig outliers on c2-
        if not atac_only_c3:
            coef[20:40, 3], pval[20:40, 3], qval[20:40, 3] = -0.25, 1e-9, 1e-7
        coef[0:20, 4], pval[0:20, 4], qval[0:20, 4] = 0.12, 1e-5, 1e-3  # FWL shrinks < 0.055
        return {
            "feature_names": np.asarray(f_names, dtype=str),
            "features": np.arange(n_f, dtype=np.int64),
            "coef": coef,
            "se": se,
            "pvalue": pval,
            "qvalue": qval,
            "status": np.zeros(n_f, dtype=np.int32),
            "built_half": np.where(np.arange(n_f) % 2 == 0, "B", "A").astype("U1"),
            "r_ab": np.full(K, 0.9),
            "between_sample_share": bshare,
            "params": {
                "modality": mod_name,
                "sample_key": "sample" if with_samples else None,
                "alpha": 0.05,
            },
        }

    if multimodal:
        adata.uns["pf_gica"]["feature_split_glm_rna"] = _mock_glm(
            n_rna, rna_names, "rna", atac_only_c3=True
        )
        adata.uns["pf_gica"]["feature_split_glm_atac"] = _mock_glm(n_atac, atac_names, "atac")
    else:
        adata.uns["pf_gica"]["feature_split_glm"] = _mock_glm(n_rna, rna_names, None)
    return adata


def test_mad_tail_reach_orientation_and_exact_support_math():
    rng = np.random.default_rng(42)
    n = 1000
    c_pos = rng.standard_normal(n)
    c_pos[:80] += 5.5
    c_two = rng.standard_normal(n)
    c_two[:70] += 4.5
    c_two[70:140] -= 4.5
    c_sparse = np.zeros(n)
    c_sparse[:30] = 4.0  # MAD == 0 -> SD fallback

    A = np.column_stack([c_pos, -c_pos, c_two, c_sparse])
    tp, tn, tsym, z = _poles.mad_tail_reach(A)
    assert np.all(np.isfinite(tp)) and np.all(np.isfinite(z))
    assert tp[0] > 4.5 and tn[0] < 2.7 and tsym[0] < 0.5
    assert np.isclose(tp[0], tn[1]) and np.isclose(tn[0], tp[1])
    assert tsym[2] > 0.75 and min(tp[2], tn[2]) > 3.5 and tp[3] > 3.0 and tn[3] == 0.0

    boot1 = _poles.bootstrap_activity_tails(A, n_boot=120, seed=0)
    boot2 = _poles.bootstrap_activity_tails(A, n_boot=120, seed=0)
    assert boot1["orientation"].tolist()[:3] == [1, -1, 0]
    np.testing.assert_array_equal(boot1["orientation"], boot2["orientation"])

    det = _poles.bootstrap_activity_tails(A, n_boot=0)
    assert det["orientation"].tolist()[:2] == [1, -1] and det["orientation"][3] == 1

    # Exact weighted median, conf_top, FWL scaling, and SINGULAR (NaN qvalue) exclusion
    L_ex = np.array([[3.0], [1.0], [1.0], [4.0]], dtype=np.float64)  # w=[9, 1, 1]; f3 SINGULAR
    bsh = np.array([0.75], dtype=np.float64)  # sqrt(1 - 0.75) == 0.5 exactly
    glm_ex = {
        "features": np.arange(4, dtype=np.int64),
        "coef": np.array([[0.40], [0.10], [0.10], [9.99]], dtype=np.float64),
        "qvalue": np.array([[0.01], [0.50], [0.50], [np.nan]], dtype=np.float64),
        "between_sample_share": bsh,
        "params": {"sample_key": "s"},
    }
    sup = _poles.pole_feature_support(L_ex, glm_ex, m_top=10, alpha=0.05)
    assert np.isclose(sup["beta_within_pos"][0], 0.20)  # weighted median picks 0.40 * 0.5
    assert np.isclose(sup["conf_top_pos"][0], 9.0 / 11.0)
    assert sup["n_sig_pos"][0] == 1

    # Sign-equivariance on unconfirmed with orientation == 0
    cls_pos = _poles.classify_architecture(
        np.array([2.1]), np.array([2.8]), np.array([0.75]), np.array([0]),
        np.array([np.nan]), {"f": sup}, min_n_sig=10,
    )
    assert cls_pos["architecture"][0] == "unconfirmed" and cls_pos["primary_pole"][0] == "-"

    for fn, kwargs, msg in [
        (_poles.mad_tail_reach, {"activities": np.zeros((0, 2))}, "2-D"),
        (_poles.mad_tail_reach, {"activities": A, "tail_q": 0.5}, "tail_q"),
        (_poles.bootstrap_activity_tails, {"activities": A, "n_boot": -1}, "n_boot"),
        (_poles.bootstrap_activity_tails, {"activities": A, "n_boot": 10, "ci": 1.0}, "ci"),
        (
            _poles.sample_tail_dominance,
            {
                "activities": A,
                "z_mad": z,
                "samples": None,
                "orientation": boot1["orientation"],
                "z_thresh": 0.0,
            },
            "z_thresh",
        ),
    ]:
        with pytest.raises(ValueError, match=msg):
            fn(**kwargs)


def test_sample_tail_dominance_unbalanced_and_two_sided():
    rng = np.random.default_rng(7)
    n_big, n_small = 1000, 30
    samples = np.concatenate([np.repeat("S_big", n_big), np.repeat("S_small", n_small)])
    c0 = np.concatenate([rng.normal(0.0, 0.8, n_big), np.full(n_small, 5.5)])  # S_small owns z > 3
    c1 = np.concatenate([rng.normal(0.0, 0.8, n_big), np.full(n_small, -6.0)])  # orient=0 -> |z|>3
    c2 = rng.uniform(-1.0, 1.0, n_big + n_small)  # zero tail cells
    A = np.column_stack([c0, c1, c2])
    _, _, _, z_mad = _poles.mad_tail_reach(A)

    one_samp = np.repeat("S0", A.shape[0])
    assert np.all(np.isnan(_feature_split.between_sample_share(A, one_samp)))
    dom_one = _poles.sample_tail_dominance(A, z_mad, one_samp, np.array([1, 0, 1]))
    assert np.all(np.isnan(dom_one["between_sample_share"]))
    assert dom_one["top_sample"].tolist() == ["", "", ""]

    dom = _poles.sample_tail_dominance(A, z_mad, samples, np.array([1, 0, 1]))
    assert dom["top_sample"][0] == "S_small" and dom["top_sample_tail_share"][0] > 0.9
    assert dom["top_sample"][1] == "S_small" and dom["top_sample_tail_share"][1] > 0.9
    assert dom["top_sample"][2] == "" and np.isnan(dom["top_sample_tail_share"][2])

    with pytest.raises(ValueError, match="samples length"):
        _poles.sample_tail_dominance(A, z_mad, samples[:-5], np.array([1, 0, 1]))


def test_classify_poles_unimodal_program_features_and_guards():
    adata = _make_synthetic_adata()
    A_before = adata.obsm["X_pf_gica"].copy()

    # program_features(pole="primary") must raise before classify_poles runs
    with pytest.raises(KeyError, match="classify_poles"):
        pf.get.program_features(adata, "c3", pole="primary")

    pf.tl.classify_poles(adata, n_boot=100, seed=0)
    np.testing.assert_array_equal(adata.obsm["X_pf_gica"], A_before)

    tbl = pf.get.pole_table(adata)
    assert tbl["architecture"].tolist() == [
        "two_tail_axis", "one_tail_repressed", "one_tail",
        "one_tail", "unassessable_sample", "unconfirmed",
    ]
    assert tbl["primary_pole"].tolist()[:4] == ["+/-", "+", "+", "-"]
    assert tbl["orientation"].tolist()[2:4] == [1, -1]
    assert tbl.loc["c4", "top_sample"] == "S3" and tbl.loc["c4", "between_sample_share"] > 0.80
    assert tbl.loc["c2", "beta_within_neg"] < 0.05 and tbl.loc["c4", "beta_within_pos"] < 0.055

    # View-time threshold overrides & reordered precomputed table alignment
    strict_sym = pf.get.pole_table(adata, min_tail_symmetry=0.999)
    assert strict_sym.loc["c0", "architecture"] == "one_tail_repressed"
    strict_reach = pf.get.pole_table(adata, min_tail_reach=10.0)
    assert strict_reach.loc["c0", "architecture"] == "one_tail_repressed"
    f_c3 = pf.get.program_features(adata, "c3", pole="primary")
    f_c3_rev = pf.get.program_features(adata, "c3", pole="primary", table=tbl.iloc[::-1])
    pd.testing.assert_frame_equal(f_c3, f_c3_rev)
    assert len(f_c3) == 20 and (f_c3["pole"] == "-").all()
    assert (f_c3["signed_beta_within"] > 0.2).all()
    assert pf.get.program_features(adata, "c3", pole="opposite").empty

    for pole_arg, n_exp in [("primary", 20), ("repressed", 20), ("+", 20), ("-", 20), ("both", 40)]:
        assert len(pf.get.program_features(adata, "c1", pole=pole_arg)) == n_exp
    assert len(pf.get.program_features(adata, "c1", pole="+", only_sig=False)) > 20
    assert pf.get.program_features(adata, "c1", pole="+", min_beta_within=0.5).empty
    assert pf.get.program_features(adata, "c1", pole="+", alpha=1e-9).empty

    with pytest.raises(ValueError, match="pole must be"):
        pf.get.program_features(adata, "c0", pole="invalid")
    with pytest.raises(IndexError, match="out of range"):
        pf.get.program_features(adata, 99)

    # bshare == 1.0 (scale_w == 0) + NaN coef -> pole "" and NaN signed_loading_sd
    ad_edge = adata.copy()
    glm = ad_edge.uns["pf_gica"]["feature_split_glm"]
    glm["between_sample_share"] = np.ones(6)
    glm["coef"][0, 2] = np.nan
    assert len(pf.get.program_features(ad_edge, "c2", pole="+", only_sig=False)) >= 19
    df_both = pf.get.program_features(ad_edge, "c2", pole="both", only_sig=False)
    row0 = df_both.loc[df_both["feature_index"] == 0].iloc[0]
    assert row0["pole"] == "" and np.isnan(row0["signed_loading_sd"])

    # Unadjusted GLM + explicit sample_key emits UserWarning
    ad_unadj = _make_synthetic_adata(with_samples=False)
    ad_unadj.obs["donor"] = np.repeat(["D0", "D1"], ad_unadj.n_obs // 2)
    with pytest.warns(UserWarning, match="without sample_key"):
        pf.tl.classify_poles(ad_unadj, sample_key="donor", n_boot=0)

    # Copy-number join, empty GLM features, parameter validation & feature-reordering guard
    adata.uns["pf_gica"]["copy_number"] = {
        "copy_number": np.array([False, True, False, False, False, False])
    }
    assert pf.get.pole_table(adata)["copy_number"].tolist() == [
        False, True, False, False, False, False
    ]

    empty_glm = {
        **adata.uns["pf_gica"]["feature_split_glm"],
        "features": np.zeros(0, np.int64),
        "feature_names": np.zeros(0, str),
    }
    sup_empty = _poles.pole_feature_support(adata.varm["pf_gica_loadings"], empty_glm)
    assert np.all(np.isnan(sup_empty["beta_within_pos"])) and np.all(sup_empty["n_sig_pos"] == 0)
    with pytest.raises(ValueError, match="m_top"):
        _poles.pole_feature_support(adata.varm["pf_gica_loadings"], empty_glm, m_top=0)
    with pytest.raises(ValueError, match="alpha"):
        _poles.pole_feature_support(adata.varm["pf_gica_loadings"], empty_glm, alpha=1.5)

    ad_reord = adata[:, ::-1].copy()
    with pytest.raises(ValueError, match="feature_names"):
        pf.tl.classify_poles(ad_reord, n_boot=0)
    with pytest.raises(ValueError, match="feature_names"):
        pf.get.program_features(ad_reord, "c0")


def test_classify_poles_cell_only_gaussian_noise_and_symmetric():
    A_noise = np.random.default_rng(123).standard_normal((2000, 100))
    boot = _poles.bootstrap_activity_tails(A_noise, n_boot=60, seed=0)
    cls = _poles.classify_architecture(
        boot["tail_pos"], boot["tail_neg"], boot["tail_symmetry"],
        boot["orientation"], np.full(100, np.nan), {},
    )
    assert (cls["architecture"] == "symmetric").mean() >= 0.95

    adata = _make_synthetic_adata(with_glm=False, with_samples=False)
    out = pf.tl.classify_poles(adata, n_boot=80, seed=0, copy=True)
    assert "poles" not in adata.uns["pf_gica"]
    tbl = pf.get.pole_table(out)
    assert tbl.loc["c0", "architecture"] == "two_tail_axis"
    assert tbl.loc["c2", "architecture"] == "one_tail" and tbl.loc["c3", "primary_pole"] == "-"
    assert tbl.loc["c5", "architecture"] == "symmetric"
    assert "between_sample_share" not in tbl.columns


def test_classify_poles_multimodal_joint_layout_errors_and_roundtrip(tmp_path):
    adata = _make_synthetic_adata(multimodal=True)
    for gkeys, exp_lbl, k_add in [
        ("feature_split_glm_rna", ["rna"], "p_str"),
        (["feature_split_glm_rna"], ["rna"], "p_list"),
        ({"RNA_custom": "feature_split_glm_rna"}, ["RNA_custom"], "p_dict"),
    ]:
        pf.tl.classify_poles(adata, glm_keys=gkeys, n_boot=0, key_added=k_add)
        assert list(adata.uns["pf_gica"][k_add]["glm_keys"]) == exp_lbl
    # Custom glm_keys label works across program_features, pole_summary, and pole_diagnostics
    f_custom = pf.get.program_features(
        adata, "c0", poles_key="p_dict", modality="RNA_custom", pole="+"
    )
    assert len(f_custom) == 20
    pf.pl.pole_summary(adata, poles_key="p_dict", modality="RNA_custom")
    pf.pl.pole_diagnostics(adata, components=[0], poles_key="p_dict", modality="RNA_custom")

    with pytest.raises(KeyError, match="no feature_split_glm"):
        pf.tl.classify_poles(adata, glm_keys="missing_key", n_boot=0)
    with pytest.raises(ValueError, match="duplicate GLM modality label"):
        pf.tl.classify_poles(
            adata, glm_keys=["feature_split_glm_rna", "feature_split_glm_rna"], n_boot=0
        )
    with pytest.raises(KeyError, match="not found"):
        pf.tl.classify_poles(adata, gica_key="missing_gica", n_boot=0)
    with pytest.raises(KeyError, match="sample_key"):
        pf.tl.classify_poles(adata, sample_key="nonexistent_col", n_boot=0)
    with pytest.raises(KeyError, match="no pole classification"):
        pf.get.pole_table(adata, poles_key="missing_poles")

    # Preserve stored between_sample_share when sample_key lived only on target_adata.obs
    ad_no_obs_sample = adata.copy()
    del ad_no_obs_sample.obs["sample"]
    pf.tl.classify_poles(ad_no_obs_sample, n_boot=0)
    tbl_stored = pf.get.pole_table(ad_no_obs_sample)
    assert tbl_stored.loc["c4", "architecture"] == "unassessable_sample"

    # Full multimodal auto-discovery (with real tl.joint_pca var layout) + h5ad roundtrip
    for k_del in ("p_str", "p_list", "p_dict"):
        del adata.uns["pf_gica"][k_del]
    pf.tl.classify_poles(adata, n_boot=80, seed=0)
    tbl = pf.get.pole_table(adata)
    assert tbl.loc["c3", "architecture"] == "one_tail" and tbl.loc["c3", "primary_pole"] == "-"
    assert tbl.loc["c3", "n_sig_neg_rna"] == 0 and tbl.loc["c3", "n_sig_neg_atac"] == 20
    assert "beta_within_pos_rna" in tbl.columns and "beta_within_pos_atac" in tbl.columns
    with pytest.raises(ValueError, match="multiple GLM modalities"):
        pf.get.program_features(adata, "c3", pole="primary")
    f_atac = pf.get.program_features(adata, "c3", pole="primary", modality="atac")
    assert len(f_atac) == 20 and (f_atac["pole"] == "-").all()

    h5_path = tmp_path / "poles_roundtrip.h5ad"
    adata.write_h5ad(h5_path)
    pd.testing.assert_frame_equal(tbl, pf.get.pole_table(ad.read_h5ad(h5_path)))
    plt.close("all")


def test_pole_plots_unimodal_multimodal_and_edge_cases(tmp_path):
    adata = _make_synthetic_adata()
    A = adata.obsm["X_pf_gica"].copy()
    A[:, 2] = 0.0
    A[:40, 2] = 5.0  # sparse zero-tail (tail_neg == 0.0) must not be clipped on Panel 1
    adata.obsm["X_pf_gica"] = A
    pf.tl.classify_poles(adata, n_boot=60, seed=0)
    # Also test negative beta_within not clipped on Panel 2
    adata.uns["pf_gica"]["poles"]["modality_support"]["features"]["beta_within_neg"][5] = -0.08

    p_sum, p_diag = tmp_path / "summary.png", tmp_path / "diag.png"
    tbl = pf.get.pole_table(adata)
    fig1 = pf.pl.pole_summary(
        adata, table=tbl.iloc[::-1], labels={0: "Axis", "c2": "Sparse"}, annotate_top=1, save=p_sum
    )
    assert len(fig1.axes[1].texts) == 1
    assert fig1.axes[0].get_ylim()[0] <= 0.0
    assert fig1.axes[1].get_ylim()[0] <= -0.08 and p_sum.exists()

    pf.pl.pole_diagnostics(
        adata, table=tbl.iloc[::-1], labels={"c0": "Axis", "c4": "Donor"}, save=p_diag
    )
    assert p_diag.exists()
    pf.pl.pole_diagnostics(adata, components=["c1", 3], n_top_features=80)
    with pytest.raises(ValueError, match="at least one component"):
        pf.pl.pole_diagnostics(adata, components=[])

    # Multimodal plotting with all-NaN IC (zero RuntimeWarnings under -W error) & alt result_key
    ad_mm = _make_synthetic_adata(multimodal=True)
    pf.tl.classify_poles(ad_mm, n_boot=40, seed=0)
    for mod in ("rna", "atac"):
        ad_mm.uns["pf_gica"]["poles"]["modality_support"][mod]["beta_within_pos"][5] = np.nan
        ad_mm.uns["pf_gica"]["poles"]["modality_support"][mod]["beta_within_neg"][5] = np.nan
    pf.pl.pole_summary(ad_mm)
    pf.pl.pole_summary(ad_mm, modality="atac")
    with pytest.raises(KeyError, match="not in pole support"):
        pf.pl.pole_summary(ad_mm, modality="protein")
    pf.pl.pole_diagnostics(ad_mm, components=[0, 3, 5], modality="atac")

    # Alternate result_key with same modality="atac" & zeroed coefs must NOT reuse cached stats
    alt_glm = {
        **ad_mm.uns["pf_gica"]["feature_split_glm_atac"],
        "coef": np.zeros_like(ad_mm.uns["pf_gica"]["feature_split_glm_atac"]["coef"]),
        "qvalue": np.ones_like(ad_mm.uns["pf_gica"]["feature_split_glm_atac"]["qvalue"]),
    }
    ad_mm.uns["pf_gica"]["alt_atac_glm"] = alt_glm
    fig_alt = pf.pl.pole_diagnostics(ad_mm, components=[3], result_key="alt_atac_glm")
    ann_texts = [t.get_text() for t in fig_alt.axes[1].texts]
    assert any("(0 sig)" in t for t in ann_texts)

    ad_cell = _make_synthetic_adata(with_glm=False, with_samples=False)
    pf.tl.classify_poles(ad_cell, n_boot=40, seed=0)
    pf.pl.pole_summary(ad_cell)
    pf.pl.pole_diagnostics(ad_cell, components=[0, 2])
    plt.close("all")
