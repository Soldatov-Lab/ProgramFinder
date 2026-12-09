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
from programfinder import _feature_split, _poles, _stability


def _make_synthetic_adata(*, with_glm=True, with_samples=True, multimodal=False):
    """Lightweight AnnData with planted architectures (multimodal mirrors ``tl.joint_pca``)."""
    rng = np.random.default_rng(0)
    n_obs, n_rna, n_atac, K = 600, 120, (100 if multimodal else 0), 7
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
    for offset in ([0, n_rna] if multimodal else [0]):
        L[offset : offset + 20] = 4.0 + rng.random((20, K))
        L[offset + 20 : offset + 40] = -(4.0 + rng.random((20, K)))

    rna_names = [f"G{j}" for j in range(n_rna)]
    atac_names = [f"P{j}" for j in range(n_atac)]
    if multimodal:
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

    bshare = _feature_split.between_sample_share(A, samples) if with_samples else np.full(K, np.nan)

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
        # c5: 0 sig features -> no_glm_support; c6: 15 sig features but weak beta -> unconfirmed
        coef[0:15, 6], pval[0:15, 6], qval[0:15, 6] = 0.03, 1e-5, 1e-3
        return {
            "feature_names": np.asarray(f_names, dtype=str),
            "features": np.arange(n_f, dtype=np.int64),
            "coef": coef, "se": se, "pvalue": pval, "qvalue": qval,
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


def test_tail_reach_bootstrap_and_exact_support_math():
    rng = np.random.default_rng(42)
    n = 1000
    c_pos = rng.standard_normal(n)
    c_pos[:80] += 5.5
    c_two = rng.standard_normal(n)
    c_two[:70] += 4.5
    c_two[70:140] -= 4.5
    c_sparse = np.zeros(n)
    c_sparse[:30] = 4.0  # MAD == 0 -> SD fallback

    A = np.column_stack([c_pos, -c_pos, c_two, c_sparse, np.zeros(n)])
    tp, tn, tsym, z = _poles.mad_tail_reach(A)
    assert np.all(np.isfinite(tp)) and np.all(np.isfinite(z))
    assert tp[0] > 4.5 and tn[0] < 2.7 and tsym[0] < 0.5
    assert np.isclose(tp[0], tn[1]) and np.isclose(tn[0], tp[1])
    assert tsym[2] > 0.75 and min(tp[2], tn[2]) > 3.5 and tp[3] > 3.0 and tn[3] == 0.0
    eff = _stability.effective_support(np.column_stack([A, np.full(n, np.nan)]))
    assert eff[4] == 0.0 and np.isnan(eff[5])  # zero column -> 0, NaN column -> NaN

    boot1 = _poles.bootstrap_activity_tails(A[:, :4], n_boot=120, seed=0)
    boot2 = _poles.bootstrap_activity_tails(A[:, :4], n_boot=120, seed=0)
    assert boot1["orientation"].tolist()[:3] == [1, -1, 0]
    np.testing.assert_array_equal(boot1["orientation"], boot2["orientation"])
    det = _poles.bootstrap_activity_tails(A[:, :4], n_boot=0)
    assert det["orientation"].tolist()[:2] == [1, -1] and det["orientation"][3] == 1

    # Exact weighted median, conf_top, FWL scaling, and SINGULAR (NaN qvalue) exclusion
    L_ex = np.array([[3.0], [1.0], [1.0], [4.0]], dtype=np.float64)
    glm_ex = {
        "features": np.arange(4, dtype=np.int64),
        "coef": np.array([[0.40], [0.10], [0.10], [9.99]], dtype=np.float64),
        "qvalue": np.array([[0.01], [0.50], [0.50], [np.nan]], dtype=np.float64),
        "between_sample_share": np.array([0.75], dtype=np.float64),
        "params": {"sample_key": "s"},
    }
    sup = _poles.pole_feature_support(L_ex, glm_ex, m_top=10, alpha=0.05)
    assert np.isclose(sup["beta_within_pos"][0], 0.20)
    assert np.isclose(sup["conf_top_pos"][0], 9.0 / 11.0) and sup["n_sig_pos"][0] == 1

    # Sign-equivariance on no_glm_support with orientation == 0, and sample priority over no_glm
    spec_eq = {
        "tail_pos": np.array([2.1]), "tail_neg": np.array([2.8]), "tail_symmetry": np.array([0.75]),
        "orientation": np.array([0]), "between_sample_share": np.array([np.nan]),
        "modality_support": {"features": sup}, "params": {"tail_q": 0.01},
    }
    cls_eq = _poles.classify_architecture(spec_eq, min_n_sig=10)
    assert cls_eq["architecture"][0] == "no_glm_support" and cls_eq["primary_pole"][0] == "-"
    cls_s = _poles.classify_architecture({**spec_eq, "between_sample_share": np.array([0.90])}, min_n_sig=10)
    assert cls_s["architecture"][0] == "unassessable_sample"


def test_sample_tail_dominance_unbalanced_and_two_sided():
    rng = np.random.default_rng(7)
    n_big, n_small = 1000, 30
    samples = np.concatenate([np.repeat("S_big", n_big), np.repeat("S_small", n_small)])
    c0 = np.concatenate([rng.normal(0.0, 0.8, n_big), np.full(n_small, 5.5)])
    c1 = np.concatenate([rng.normal(0.0, 0.8, n_big), np.full(n_small, -6.0)])
    c2 = rng.uniform(-1.0, 1.0, n_big + n_small)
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


def test_classify_poles_unimodal_program_features_and_view_safety():
    adata = _make_synthetic_adata()
    A_before = adata.obsm["X_pf_gica"].copy()
    with pytest.raises(KeyError, match="classify_poles"):
        pf.get.program_features(adata, "c3", pole="primary")
    with pytest.raises(KeyError, match="classify_poles"):
        pf.pl.pole_summary(adata)

    # Classifying an AnnData view must NOT overwrite its parent
    view = adata[:120]
    with pytest.warns(ad.ImplicitModificationWarning):
        pf.tl.classify_poles(view, n_boot=0)
    assert "poles" not in adata.uns["pf_gica"]

    pf.tl.classify_poles(adata, n_boot=100, seed=0)
    np.testing.assert_array_equal(adata.obsm["X_pf_gica"], A_before)
    tbl = pf.get.pole_table(adata)
    assert tbl["architecture"].tolist() == [
        "two_tail_axis", "one_tail_repressed", "one_tail",
        "one_tail", "unassessable_sample", "no_glm_support", "unconfirmed",
    ]
    assert tbl["primary_pole"].tolist()[:4] == ["+/-", "+", "+", "-"]
    assert tbl.loc["c4", "top_sample"] == "S3" and tbl.loc["c4", "between_sample_share"] > 0.80
    assert tbl.loc["c2", "beta_within_neg"] < 0.05 and tbl.loc["c4", "beta_within_pos"] < 0.055

    strict_s = pf.get.pole_table(adata, min_tail_symmetry=0.999)
    assert strict_s.loc["c0", "architecture"] == "one_tail_repressed"
    strict_r = pf.get.pole_table(adata, min_tail_reach=10.0)
    assert strict_r.loc["c0", "architecture"] == "one_tail_repressed"

    f_c3 = pf.get.program_features(adata, "c3", pole="primary")
    assert len(f_c3) == 20 and (f_c3["pole"] == "-").all()
    assert (f_c3["signed_beta_within"] > 0.2).all()
    assert pf.get.program_features(adata, "c3", pole="opposite").empty
    for pole_arg, n_exp in [("primary", 20), ("repressed", 20), ("+", 20), ("-", 20), ("both", 40)]:
        assert len(pf.get.program_features(adata, "c1", pole=pole_arg)) == n_exp
    assert len(pf.get.program_features(adata, "c1", pole="+", only_sig=False)) > 20
    assert pf.get.program_features(adata, "c1", pole="+", min_feature_beta=0.5).empty
    assert pf.get.program_features(adata, "c1", pole="+", alpha=1e-9).empty
    # min_beta_within forwards to pole_table; stray pole_kwargs rejected for explicit poles
    assert pf.get.pole_table(adata, min_beta_within=0.21).loc["c1", "primary_pole"] == "+"
    assert len(pf.get.program_features(adata, "c1", pole="primary", min_beta_within=0.21)) == 20
    with pytest.raises(TypeError, match="pole_table threshold kwargs"):
        pf.get.program_features(adata, "c1", pole="+", min_beta_within=0.1)

    # bshare == 1.0 + NaN coef -> positive coefs kept; NaN coef has pole "" & NaN signed_loading_sd
    ad_edge = adata.copy()
    glm = ad_edge.uns["pf_gica"]["feature_split_glm"]
    glm["between_sample_share"] = np.ones(7)
    glm["coef"][0, 2] = np.nan
    assert len(pf.get.program_features(ad_edge, "c2", pole="+", only_sig=False)) >= 19
    df_b = pf.get.program_features(ad_edge, "c2", pole="both", only_sig=False)
    row0 = df_b.loc[df_b["feature_index"] == 0].iloc[0]
    assert row0["pole"] == "" and np.isnan(row0["signed_loading_sd"])

    # Single-sample sample_key omits empty sample columns; unadjusted GLM + sample_key warns
    ad_single = _make_synthetic_adata(with_samples=False)
    pf.tl.classify_poles(ad_single, sample_key="sample", n_boot=0)
    assert "between_sample_share" not in pf.get.pole_table(ad_single).columns
    ad_single.obs["donor"] = np.repeat(["D0", "D1"], ad_single.n_obs // 2)
    with pytest.warns(UserWarning, match="without sample_key"):
        pf.tl.classify_poles(ad_single, sample_key="donor", n_boot=0)
    ad_na = _make_synthetic_adata()
    ad_na.obs.loc[ad_na.obs_names[0], "sample"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        pf.tl.classify_poles(ad_na, sample_key="sample", n_boot=0)

    # Copy-number join & feature-reordering guard
    cn_flags = [False, True, False, False, False, False, False]
    adata.uns["pf_gica"]["copy_number"] = {"copy_number": np.array(cn_flags)}
    assert pf.get.pole_table(adata)["copy_number"].tolist() == cn_flags
    with pytest.raises(ValueError, match="feature_names"):
        pf.tl.classify_poles(adata[:, ::-1].copy(), n_boot=0)


def test_cell_only_gaussian_noise_and_multimodal_joint_roundtrip(tmp_path):
    A_noise = np.random.default_rng(123).standard_normal((2000, 100))
    boot = _poles.bootstrap_activity_tails(A_noise, n_boot=60, seed=0)
    cls = _poles.classify_architecture({**boot, "between_sample_share": np.full(100, np.nan)})
    assert (cls["architecture"] == "symmetric").mean() >= 0.95

    ad_cell = _make_synthetic_adata(with_glm=False, with_samples=False)
    out = pf.tl.classify_poles(ad_cell, n_boot=80, seed=0, copy=True)
    assert "poles" not in ad_cell.uns["pf_gica"]
    t_cell = pf.get.pole_table(out)
    assert t_cell.loc["c0", "architecture"] == "two_tail_axis"
    assert t_cell.loc["c5", "architecture"] == "symmetric"

    # Multimodal joint_pca layout, stored-bshare fallback, conflicting sample_key, modality guard
    ad_mm = _make_synthetic_adata(multimodal=True)
    ad_no_obs = ad_mm.copy()
    del ad_no_obs.obs["sample"]
    pf.tl.classify_poles(ad_no_obs, n_boot=0)
    assert pf.get.pole_table(ad_no_obs).loc["c4", "architecture"] == "unassessable_sample"
    fig_bsh = pf.pl.pole_diagnostics(ad_no_obs, components=[4])
    assert any("bshare" in t.get_text() for t in fig_bsh.axes[0].texts)

    ad_conf = ad_mm.copy()
    ad_conf.uns["pf_gica"]["feature_split_glm_atac"]["params"]["sample_key"] = "batch"
    with pytest.raises(ValueError, match="conflicting sample_key"):
        pf.tl.classify_poles(ad_conf, n_boot=0)

    ad_swap = ad_mm.copy()
    ad_swap.var.loc[ad_swap.var_names[0], "modality"] = "atac"
    with pytest.raises(ValueError, match="modality"):
        pf.tl.classify_poles(ad_swap, n_boot=0)

    pf.tl.classify_poles(ad_mm, glm_keys="feature_split_glm_rna", n_boot=0, key_added="p_str")
    assert list(ad_mm.uns["pf_gica"]["p_str"]["glm_keys"]) == ["rna"]
    with pytest.raises(KeyError, match="not in pole support"):
        pf.pl.pole_diagnostics(ad_mm, components=[0], poles_key="p_str", modality="atac")
    del ad_mm.uns["pf_gica"]["p_str"]

    pf.tl.classify_poles(ad_mm, n_boot=60, seed=0)
    tbl = pf.get.pole_table(ad_mm)
    assert tbl.loc["c3", "architecture"] == "one_tail" and tbl.loc["c3", "primary_pole"] == "-"
    assert tbl.loc["c3", "n_sig_neg_rna"] == 0 and tbl.loc["c3", "n_sig_neg_atac"] == 20
    with pytest.raises(ValueError, match="multiple GLM modalities"):
        pf.get.program_features(ad_mm, "c3", pole="primary")
    assert len(pf.get.program_features(ad_mm, "c3", pole="primary", modality="atac")) == 20

    h5_path = tmp_path / "poles_roundtrip.h5ad"
    ad_mm.write_h5ad(h5_path)
    pd.testing.assert_frame_equal(tbl, pf.get.pole_table(ad.read_h5ad(h5_path)))
    plt.close("all")


@pytest.mark.parametrize(
    ("kwargs", "exc", "match"),
    [
        ({"tail_q": 0.5}, ValueError, "tail_q"),
        ({"n_boot": -1}, ValueError, "n_boot"),
        ({"z_thresh": 0.0}, ValueError, "z_thresh"),
        ({"m_top": 0}, ValueError, "m_top"),
        ({"alpha": 1.5}, ValueError, "alpha"),
        ({"glm_keys": "missing_key"}, KeyError, "no feature_split_glm"),
        ({"glm_keys": ["feature_split_glm", "feature_split_glm"]}, ValueError, "duplicate"),
        ({"gica_key": "missing_gica"}, KeyError, "not found"),
        ({"sample_key": "missing_col"}, KeyError, "sample_key"),
    ],
)
def test_classify_poles_validation_errors(kwargs, exc, match):
    adata = _make_synthetic_adata()
    with pytest.raises(exc, match=match):
        pf.tl.classify_poles(adata, n_boot=kwargs.pop("n_boot", 0), **kwargs)


@pytest.mark.parametrize("mode", ["unimodal", "multimodal", "cell_only"])
def test_pole_plots_across_modes_and_edge_cases(tmp_path, mode):
    adata = _make_synthetic_adata(
        with_glm=(mode != "cell_only"),
        with_samples=(mode != "cell_only"),
        multimodal=(mode == "multimodal"),
    )
    if mode == "unimodal":
        A = adata.obsm["X_pf_gica"].copy()
        A[:, 2] = 0.0
        A[:40, 2] = 5.0  # sparse zero-tail (tail_neg == 0.0)
        adata.obsm["X_pf_gica"] = A
    pf.tl.classify_poles(adata, n_boot=0)

    if mode == "unimodal":
        adata.uns["pf_gica"]["poles"]["modality_support"]["features"]["beta_within_neg"][5] = -0.08
        p_sum, p_diag = tmp_path / "sum.png", tmp_path / "diag.png"
        fig1 = pf.pl.pole_summary(
            adata, labels={0: "Axis", "c2": "Sparse"}, annotate_top=1, save=p_sum
        )
        assert len(fig1.axes[1].texts) == 1 and fig1.axes[0].get_ylim()[0] <= 0.0
        assert fig1.axes[1].get_ylim()[0] <= -0.08 and p_sum.exists()
        pf.pl.pole_summary(adata, min_tail_reach=10.0)  # high reach_cut must not invert cone
        fig_d = pf.pl.pole_diagnostics(adata, components=[2], labels={"c2": "Sparse"}, save=p_diag)
        # Boundary bin is rendered (sparse tail at max edge stays above density floor)
        assert float(fig_d.axes[0].lines[1].get_ydata().max()) > -3.5 and p_diag.exists()
        with pytest.raises(ValueError, match="at least one component"):
            pf.pl.pole_diagnostics(adata, components=[])
        with pytest.raises(ValueError, match="n_top_features"):
            pf.pl.pole_diagnostics(adata, components=[0], n_top_features=0)
    elif mode == "multimodal":
        for m in ("rna", "atac"):
            adata.uns["pf_gica"]["poles"]["modality_support"][m]["beta_within_pos"][5] = np.nan
            adata.uns["pf_gica"]["poles"]["modality_support"][m]["beta_within_neg"][5] = np.nan
        pf.pl.pole_summary(adata)
        pf.pl.pole_summary(adata, modality="atac")
        pf.pl.pole_diagnostics(adata, components=[0, 3, 5], modality="atac")
        with pytest.raises(KeyError, match="not in pole support"):
            pf.pl.pole_summary(adata, modality="protein")
    else:
        pf.pl.pole_summary(adata)
        pf.pl.pole_diagnostics(adata, components=[0, 2])
    plt.close("all")
