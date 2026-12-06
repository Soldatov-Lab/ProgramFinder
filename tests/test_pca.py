"""Explicit centring and the randomized PCA."""

import types
import warnings

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

import programfinder as pf
from programfinder import NBResidualOperator
from programfinder import _pca
from programfinder._backend import gpu_available

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="CUDA / CuPy not available")


class _DenseOperator:
    """The minimum surface ``CentredOperator`` and the range finder touch."""

    def __init__(self, matrix):
        self.Z = np.asarray(matrix, np.float32)
        self.shape = self.Z.shape
        self.device = "cpu"

    def matmat(self, right):
        return self.Z @ np.asarray(right, np.float32)

    def rmatmat(self, left):
        return self.Z.T @ np.asarray(left, np.float32)


def _random_operator(seed=0, n=200, p=60):
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal((n, 4)) @ rng.standard_normal((4, p))
    offset = rng.standard_normal(p) * 3.0
    return _DenseOperator(signal + 0.3 * rng.standard_normal((n, p)) + offset)


def test_column_means_matches_the_dense_mean():
    operator = _random_operator()
    assert np.allclose(_pca.column_means(operator, np), operator.Z.mean(axis=0), atol=1e-4)


def test_centred_operator_reproduces_explicit_dense_centring():
    operator = _random_operator()
    centred = _pca.CentredOperator(operator)
    Zc = operator.Z - operator.Z.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(1)
    right = rng.standard_normal((operator.shape[1], 5)).astype(np.float32)
    left = rng.standard_normal((operator.shape[0], 3)).astype(np.float32)
    assert np.allclose(centred.matmat(right), Zc @ right, atol=1e-3)
    assert np.allclose(centred.rmatmat(left), Zc.T @ left, atol=1e-3)


def test_centring_residual_reads_zero_one_and_two():
    operator = _random_operator()
    assert _pca.centring_residual(_pca.CentredOperator(operator), np) < 1e-4

    class _Uncentred(_pca.CentredOperator):
        def rmatmat(self, left):
            return self._operator.rmatmat(left)

    class _WrongSide(_pca.CentredOperator):
        def rmatmat(self, left):
            out = self._operator.rmatmat(left)
            return out + self.mean[:, None] * left.sum(axis=0)[None, :]

    assert _pca.centring_residual(_Uncentred(operator), np) == pytest.approx(1.0, rel=1e-3)
    assert _pca.centring_residual(_WrongSide(operator), np) == pytest.approx(2.0, rel=1e-3)


def test_centring_residual_does_not_scale_with_cohort_size():
    small = _pca.centring_residual(_pca.CentredOperator(_random_operator(n=200)), np)
    large = _pca.centring_residual(_pca.CentredOperator(_random_operator(n=4000)), np)
    assert small < 1e-4 and large < 1e-4


def test_blocked_column_means_partition_is_exact():
    rng = np.random.default_rng(21)
    Z = (rng.standard_normal((997, 40)) * 1e3 + 1.0).astype(np.float32)
    operator = _DenseOperator(Z)
    exact = Z.astype(np.float64).mean(axis=0)
    for n_blocks in (1, 7, 64, 997):
        got = np.asarray(_pca.column_means(operator, np, n_blocks=n_blocks), np.float64)
        assert np.abs(got - exact).max() < 1e-2, n_blocks


def _exact_pca(matrix, rank):
    centred = matrix - matrix.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(centred, full_matrices=False)
    return u[:, :rank] * s[:rank], vt[:rank], s[:rank] ** 2 / (matrix.shape[0] - 1)


def test_randomized_pca_recovers_the_exact_subspace_and_spectrum():
    operator = _random_operator(seed=3, n=300, p=80)
    result = _pca.randomized_pca(_pca.CentredOperator(operator), 6, oversample=20, n_power=7,
                                 seed=0, xp=np)
    scores, _, variance = _exact_pca(operator.Z.astype(np.float64), 6)
    agreement = _pca.subspace_agreement(scores, result["scores"])
    assert agreement["mean_squared_cosine"] > 0.999
    assert agreement["min_canonical_correlation"] > 0.99
    assert np.allclose(result["explained_variance"], variance, rtol=1e-3)


def test_randomized_pca_without_centring_would_spend_a_direction_on_the_mean():
    operator = _random_operator(seed=4, n=300, p=80)
    uncentred = _pca.randomized_pca(operator, 6, oversample=20, n_power=7, seed=0, xp=np)
    centred = _pca.randomized_pca(_pca.CentredOperator(operator), 6, oversample=20, n_power=7,
                                  seed=0, xp=np)
    exact, _, _ = _exact_pca(operator.Z.astype(np.float64), 6)
    assert _pca.subspace_agreement(exact, centred["scores"])["mean_squared_cosine"] > \
        _pca.subspace_agreement(exact, uncentred["scores"])["mean_squared_cosine"]


def test_subspace_agreement_endpoints():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((120, 4))
    assert _pca.subspace_agreement(a, a)["mean_squared_cosine"] == pytest.approx(1.0)
    q = np.linalg.qr(rng.standard_normal((120, 8)))[0]
    assert _pca.subspace_agreement(q[:, :4], q[:, 4:])["mean_squared_cosine"] < 0.2


def _small_nb_operator():
    rng = np.random.default_rng(7)
    counts = sparse.csr_matrix(rng.poisson(0.6, size=(120, 40)).astype(np.float32))
    depth = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    return NBResidualOperator(counts, size_factors=depth / depth.mean(), depth_bins=8,
                              block_size=7, device="cpu")


def test_materialized_feature_block_is_the_matrix_matmat_applies():
    operator = _small_nb_operator()
    block = _pca.materialize_feature_block(operator, 5, 20, np)
    rng = np.random.default_rng(0)
    probe = rng.standard_normal((15, 3)).astype(np.float32)
    padded = np.zeros((40, 3), np.float32)
    padded[5:20] = probe
    assert np.allclose(block @ probe, operator.matmat(padded), atol=1e-4)
    errors = _pca.block_probe_error(operator, np, n_blocks=2, width=8)
    assert max(e["relative_error"] for e in errors) < 1e-4


def test_score_invariant_is_small_for_an_exact_projection():
    operator = _small_nb_operator()
    Z = operator.dense_binned()[0].astype(np.float64)
    mean = Z.mean(0)
    scores, components, _ = _exact_pca(Z, 5)
    err = _pca.score_invariant_metrics(
        operator, components.astype(np.float32), scores, np, mean=mean
    )["score_invariant_frobenius_relative_error"]
    assert err < 1e-4


def test_block_krylov_beats_power_on_flat_bulk_spectrum():
    rng = np.random.default_rng(42)
    n, p, k_true = 450, 600, 20
    # Spiked Marchenko-Pastur flat bulk where power iteration converges slowly
    bulk = rng.standard_normal((n, p)) / np.sqrt(p)
    u = np.linalg.qr(rng.standard_normal((n, k_true)))[0]
    v = np.linalg.qr(rng.standard_normal((p, k_true)))[0]
    # Spikes decaying gently down near the MP bulk edge (~1 + sqrt(n/p) ~ 1.87)
    s_spikes = np.linspace(3.5, 2.05, k_true)
    Z = bulk + (u * s_spikes) @ v.T
    op = _DenseOperator(Z)
    centred = _pca.CentredOperator(op)
    exact_scores, _, _ = _exact_pca(Z, k_true)

    res_k = _pca.randomized_pca(
        centred, k_true, oversample=10, n_power=5, seed=0, xp=np, method="krylov"
    )
    res_p = _pca.randomized_pca(
        centred, k_true, oversample=10, n_power=5, seed=0, xp=np, method="power"
    )
    assert res_k["method"] == "krylov" and res_p["method"] == "power"

    m_k = _pca.score_invariant_metrics(centred, res_k["components"], res_k["scores"], np)
    m_p = _pca.score_invariant_metrics(centred, res_p["components"], res_p["scores"], np)
    ag_k = _pca.subspace_agreement(exact_scores, res_k["scores"])
    ag_p = _pca.subspace_agreement(exact_scores, res_p["scores"])

    assert m_k["ritz_residual_max"] < 0.01
    assert m_k["ritz_residual_max"] < 0.25 * m_p["ritz_residual_max"]
    assert ag_k["min_canonical_correlation"] > 0.99
    assert ag_k["min_canonical_correlation"] > ag_p["min_canonical_correlation"]


def test_orth_filter_dependent_columns_and_nonfinite():
    # Unpivoted QR on [e1, e1, e2] has diag(R) = [1, 0, 0]; SVD of R must keep e2
    e1, e2 = np.eye(6, dtype=np.float32)[:, 0], np.eye(6, dtype=np.float32)[:, 1]
    mat = np.column_stack([e1, e1, e2])
    q, _ = _pca._orth_filter(mat, np)
    assert q is not None and q.shape == (6, 2)
    assert np.linalg.norm(q @ (q.T @ e2) - e2) < 1e-5

    q2, _ = _pca._orth_filter(np.column_stack([np.zeros(6, np.float32), e2]), np)
    assert q2 is not None and q2.shape == (6, 1)
    assert abs(float(q2[:, 0] @ e2)) > 0.9999

    bad = np.ones((20, 10), dtype=np.float32)
    bad[3, 4] = np.nan
    for method in _pca.PCA_METHODS:
        with pytest.raises(ValueError, match="non-finite"):
            _pca.randomized_pca(_DenseOperator(bad), 2, oversample=2, n_power=1, method=method)

    # Finite matmat but non-finite rmatmat rejected at n_power=0 (projection) and n_power=1 (loop)
    class _BadTransposeOp(_DenseOperator):
        def rmatmat(self, left):
            out = super().rmatmat(left).copy()
            out[0, 0] = np.inf
            return out

    bad_t = _BadTransposeOp(np.ones((20, 10), dtype=np.float32))
    for method in _pca.PCA_METHODS:
        for n_pow in (0, 1):
            with pytest.raises(ValueError, match="non-finite"):
                _pca.randomized_pca(bad_t, 2, oversample=2, n_power=n_pow, method=method)


def test_block_krylov_orthogonality_low_rank_and_zero():
    rng = np.random.default_rng(11)
    # 1. Float32 orthogonality and F-contiguity of accumulated Krylov basis
    op = _random_operator(seed=8, n=250, p=120)
    centred = _pca.CentredOperator(op)
    omega = rng.standard_normal((120, 12)).astype(np.float32)
    Q = _pca._block_krylov_basis(centred, centred.matmat(omega), total_cols=72, n_power=5, xp=np)
    assert Q.flags["F_CONTIGUOUS"]
    gram_err = np.linalg.norm((Q.T @ Q).astype(np.float64) - np.eye(Q.shape[1]))
    assert gram_err < 1e-4

    # 2. Exact low-rank matrix (rank 3, noise=0) stops early cleanly without NaNs
    Z_low = rng.standard_normal((160, 3)) @ rng.standard_normal((3, 60))
    res_low = _pca.randomized_pca(
        _pca.CentredOperator(_DenseOperator(Z_low)),
        n_components=6, oversample=10, n_power=6, seed=0, xp=np, method="krylov",
    )
    assert res_low["scores"].shape == (160, 3) and res_low["components"].shape == (3, 60)
    assert np.isfinite(res_low["scores"]).all()
    _, _, exact_var = _exact_pca(Z_low, 3)
    np.testing.assert_allclose(res_low["explained_variance"], exact_var, rtol=1e-4)

    # 3. Identically zero operator returns empty basis; metrics/agreement/warn stay safe
    zero_op = _pca.CentredOperator(_DenseOperator(np.zeros((40, 20), np.float32)))
    res_zero = _pca.randomized_pca(
        zero_op, n_components=4, oversample=4, n_power=3, seed=0, xp=np, method="krylov",
    )
    assert res_zero["scores"].shape == (40, 0) and res_zero["sketch_rank"] == 0
    m_zero = _pca.score_invariant_metrics(
        zero_op, res_zero["components"], res_zero["scores"], np
    )
    assert m_zero["ritz_residual_max"] == 0.0 and m_zero["ritz_residual_per_pc"].size == 0
    agree_zero = _pca.subspace_agreement(res_zero["scores"], res_zero["scores"])
    assert agree_zero["n"] == 0 and np.isnan(agree_zero["min_canonical_correlation"])
    _pca.warn_ritz_residuals(m_zero, 0.0, method="krylov", n_power=3, oversample=4)


@pytest.mark.parametrize(
    ("shape", "n_comps", "oversample", "n_power"),
    [
        pytest.param((14, 10), 4, 20, 10, id="tall-tiny"),
        pytest.param((40, 80), 6, 4, 2, id="wide-unsaturated"),
        pytest.param((60, 50), 5, 0, 0, id="zero-power-zero-oversample"),
    ],
)
def test_block_krylov_shapes(shape, n_comps, oversample, n_power):
    rng = np.random.default_rng(13)
    n, p = shape
    Z = rng.standard_normal((n, n_comps)) @ rng.standard_normal((n_comps, p)) + (
        (1e-3 if n_power == 0 else 0.1) * rng.standard_normal((n, p))
    )
    res = _pca.randomized_pca(
        _pca.CentredOperator(_DenseOperator(Z)),
        n_components=n_comps, oversample=oversample, n_power=n_power,
        seed=0, xp=np, method="krylov",
    )
    assert res["scores"].shape == (n, n_comps)
    exact, _, _ = _exact_pca(Z, n_comps)
    min_cc = _pca.subspace_agreement(exact, res["scores"])["min_canonical_correlation"]
    assert min_cc > 0.99


def test_krylov_memory_limit_and_fallback(monkeypatch):
    assert _pca._krylov_memory_limit(np) is None
    fake_xp = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            runtime=types.SimpleNamespace(memGetInfo=lambda: (1000, 2000))
        ),
        get_default_memory_pool=lambda: types.SimpleNamespace(
            free_bytes=lambda: 500, get_limit=lambda: 0, used_bytes=lambda: 0
        ),
    )
    assert _pca._krylov_memory_limit(fake_xp) == 900
    capped_xp = types.SimpleNamespace(
        cuda=fake_xp.cuda,
        get_default_memory_pool=lambda: types.SimpleNamespace(
            free_bytes=lambda: 500, get_limit=lambda: 1200, used_bytes=lambda: 200
        ),
    )
    assert _pca._krylov_memory_limit(capped_xp) == 600

    centred = _pca.CentredOperator(_random_operator(seed=8, n=120, p=80))
    monkeypatch.setattr(_pca, "_krylov_memory_limit", lambda _xp: 1024)
    with pytest.warns(UserWarning, match="falling back to method='power'"):
        res_fb = _pca.randomized_pca(
            centred, n_components=6, oversample=10, n_power=4, seed=0, xp=np, method="krylov",
        )
    assert res_fb["method"] == "power" and res_fb["scores"].shape == (120, 6)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "unknown"}, "method"),
        ({"n_components": 0}, "n_components"),
        ({"oversample": -1}, "oversample"),
        ({"n_power": -1}, "n_power"),
    ],
)
def test_randomized_pca_validation(kwargs, match):
    centred = _pca.CentredOperator(_random_operator(seed=1, n=40, p=30))
    params = {"n_components": 4, **kwargs}
    with pytest.raises(ValueError, match=match):
        _pca.randomized_pca(centred, **params)


@pytest.mark.parametrize("bad_tol", [-0.1, float("nan"), float("inf"), False, True])
def test_ritz_warn_tol_validation(bad_tol):
    with pytest.raises(ValueError, match="ritz_warn_tol"):
        _pca.validate_ritz_warn_tol(bad_tol)


def test_ritz_residuals_single_matmat_exact_and_warnings():
    rng = np.random.default_rng(19)
    n, p = 320, 380
    X = sparse.csr_matrix(rng.poisson(1.2, size=(n, p)).astype(np.float32))
    adata = ad.AnnData(X=X)
    pf.pp.residual_null(adata, model="nb", depth_bins=6, device="cpu")

    # Under-converged power run triggers UserWarning and matches exact dense Ritz residuals
    with pytest.warns(UserWarning, match=r"under-converged.*method='power'") as rec_bad:
        pf.tl.pca(
            adata, n_comps=12, oversample=2, n_power=1, method="power",
            ritz_warn_tol=0.05, probe_blocks=0, seed=0, device="cpu", key_added="p_bad",
        )
    assert "using method='krylov'" in str(rec_bad[0].message)
    prov_bad = adata.uns["p_bad"]["provenance"]
    assert adata.uns["p_bad"]["params"]["pca_method"] == "power"
    assert prov_bad["ritz_residual_max"] > 0.05
    assert prov_bad["ritz_residual_per_pc"].shape == (12,)

    # Verify per-PC Ritz residual matches exact ||Z_c v_j - s_j u_j|| / ||Z_c v_j|| in one matmat
    op = pf.pp.residual_operator(adata, device="cpu")
    Zc = op.dense_binned()[0].astype(np.float64)
    Zc -= Zc.mean(axis=0, keepdims=True)
    V = adata.varm["p_bad_components"].astype(np.float64)
    S = adata.obsm["X_p_bad"].astype(np.float64)
    exp_proj = Zc @ V
    exact_ritz = np.linalg.norm(S - exp_proj, axis=0) / np.linalg.norm(exp_proj, axis=0)
    np.testing.assert_allclose(prov_bad["ritz_residual_per_pc"], exact_ritz, atol=1e-4)

    calls = {"n": 0}

    class _CountingOp(_DenseOperator):
        def matmat(self, right):
            calls["n"] += 1
            return super().matmat(right)

    m_cnt = _pca.score_invariant_metrics(_CountingOp(Zc), V.T, S, np)
    assert calls["n"] == 1
    np.testing.assert_allclose(m_cnt["ritz_residual_per_pc"], exact_ritz, atol=1e-4)
    assert m_cnt["ritz_residual_tail_median"] == pytest.approx(np.median(exact_ritz[-3:]), rel=1e-4)

    # Krylov warning hint omits "method='krylov'" and uses 1-based PC index
    with pytest.warns(UserWarning, match=r"at PC 2 ") as rec:
        _pca.warn_ritz_residuals(
            {
                "ritz_residual_per_pc": np.array([0.01, 0.20, 0.05]),
                "ritz_residual_max": 0.20,
                "ritz_residual_tail_median": 0.05,
            },
            0.05, method="krylov", n_power=5, oversample=10,
        )
    assert "using method='krylov'" not in str(rec[0].message)

    # ritz_warn_tol=None silences the warning on the exact same under-converged call
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pf.tl.pca(
            adata, n_comps=12, oversample=2, n_power=1, method="power",
            ritz_warn_tol=None, probe_blocks=0, seed=0, device="cpu", key_added="p_quiet",
        )

    # Unsaturated Block Krylov ((8+1)*20 = 180 < 320) converges cleanly with no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pf.tl.pca(
            adata, n_comps=12, oversample=8, n_power=8, probe_blocks=0,
            seed=0, check_seed=1, device="cpu", key_added="p_krylov",
        )
    prov_k = adata.uns["p_krylov"]["provenance"]
    assert adata.uns["p_krylov"]["params"]["pca_method"] == "krylov"
    assert prov_k["independent_sketch_agreement"]["method"] == "krylov"
    assert prov_k["ritz_residual_max"] < 0.05

    # Joint PCA also records Ritz provenance and warns when under-converged
    adata2 = adata.copy()
    with pytest.warns(UserWarning, match="under-converged"):
        j_bad = pf.tl.joint_pca(
            {"m0": adata, "m1": adata2}, n_comps=12, w=0.5,
            noise_energy={"m0": 10.0, "m1": 10.0}, oversample=2, n_power=0,
            method="power", ritz_warn_tol=0.05, device="cpu",
        )
    assert j_bad.uns["pf_joint_pca"]["provenance"]["ritz_residual_max"] > 0.05
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        j_ok = pf.tl.joint_pca(
            {"m0": adata, "m1": adata2}, n_comps=12, w=0.5,
            noise_energy={"m0": 10.0, "m1": 10.0}, oversample=8, n_power=8, device="cpu",
        )
    assert j_ok.uns["pf_joint_pca"]["params"]["pca_method"] == "krylov"
    assert j_ok.uns["pf_joint_pca"]["provenance"]["ritz_residual_max"] < 0.05


def test_pca_method_propagation_legacy_replay_and_rank_guard(monkeypatch):
    from programfinder.tl import screen as tl_screen

    # Fresh vs legacy (params without pca_method) vs explicit stored method
    fresh = ad.AnnData(X=np.zeros((5, 5), np.float32))
    assert tl_screen._pca_sketch_params(fresh, "pf_pca") == (20, 10, "krylov")
    fresh.uns["pf_pca"] = {"params": {"oversample": 15, "n_power": 7}}
    assert tl_screen._pca_sketch_params(fresh, "pf_pca") == (15, 7, "power")
    fresh.uns["pf_pca"] = {"params": {"oversample": 12, "n_power": 8, "pca_method": "power"}}
    assert tl_screen._pca_sketch_params(fresh, "pf_pca") == (12, 8, "power")

    # rank_scan propagates pca_method, validates it, and guards rank-deficient folds
    rng = np.random.default_rng(29)
    X = sparse.csr_matrix(rng.poisson(1.0, size=(80, 40)).astype(np.float32))
    adata = ad.AnnData(X=X)
    pf.pp.residual_null(adata, model="nb", depth_bins=4, device="cpu")
    with pytest.raises(ValueError, match="pca_method"):
        pf.tl.rank_scan(adata, [4], n_folds=2, pca_method="bogus", device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = pf.tl.rank_scan(
            adata, [4], n_folds=2, n_permutations=2, oversample=4, n_power=2,
            pca_method="power", device="cpu",
        )
    assert res["params"]["pca_method"] == "power"
    assert res["params"]["pca_methods_by_fold"] == ["power", "power"]

    # Rank-deficient operator (rank 1) raises in rank_scan under both krylov and power fallback
    col = (rng.poisson(2.0, size=(80, 1)) + 1).astype(np.float32)
    adata_low = ad.AnnData(X=sparse.csr_matrix(np.repeat(col, 20, axis=1)))
    pf.pp.residual_null(adata_low, model="nb", depth_bins=4, device="cpu")
    with pytest.raises(ValueError, match="fewer than requested 4"):
        pf.tl.rank_scan(
            adata_low, [4], n_folds=2, n_permutations=2, oversample=4, n_power=2,
            pca_method="krylov", device="cpu",
        )
    monkeypatch.setattr(_pca, "_krylov_memory_limit", lambda _xp: 1)
    with pytest.warns(UserWarning, match="falling back to method='power'"), pytest.raises(
        ValueError, match="fewer than requested 4"
    ):
        pf.tl.rank_scan(
            adata_low, [4], n_folds=2, n_permutations=2, oversample=4, n_power=2,
            pca_method="krylov", device="cpu",
        )


@requires_gpu
def test_block_krylov_gpu_matches_cpu():
    import cupy as cp

    rng = np.random.default_rng(23)
    counts = sparse.csr_matrix(rng.poisson(1.5, size=(300, 350)).astype(np.float32))
    depth = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    sf = depth / depth.mean()
    op_c = _pca.CentredOperator(
        NBResidualOperator(counts, size_factors=sf, depth_bins=8, device="cpu")
    )
    op_g = _pca.CentredOperator(
        NBResidualOperator(counts, size_factors=sf, depth_bins=8, device="gpu")
    )
    # Unsaturated: (8+1) * (12+8) = 180 < 300
    rc = _pca.randomized_pca(op_c, 12, oversample=8, n_power=8, seed=0, xp=np, method="krylov")
    rg = _pca.randomized_pca(op_g, 12, oversample=8, n_power=8, seed=0, xp=cp, method="krylov")
    agree = _pca.subspace_agreement(rc["scores"], rg["scores"])
    assert agree["min_canonical_correlation"] > 0.999
    np.testing.assert_allclose(rc["explained_variance"], rg["explained_variance"], rtol=1e-3)
    mc = _pca.score_invariant_metrics(op_c, rc["components"], rc["scores"], np)
    mg = _pca.score_invariant_metrics(op_g, rg["components"], rg["scores"], cp)
    assert mc["ritz_residual_max"] < 0.05 and mg["ritz_residual_max"] < 0.05
    assert np.isclose(mc["ritz_residual_max"], mg["ritz_residual_max"], atol=1e-3)
