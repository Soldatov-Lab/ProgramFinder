"""Contracts of the residual operators."""

import numpy as np
import pytest
from scipy import sparse

from programfinder import BernoulliResidualOperator, NBResidualOperator
from programfinder._backend import gpu_available
from programfinder._residual import _null_parameters

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="no CUDA device")


# --------------------------------------------------------------------------
# NB
# --------------------------------------------------------------------------

def test_nb_exact_products_match_materialized_residuals():
    rng = np.random.default_rng(5)
    counts = sparse.csr_matrix(rng.poisson(rng.uniform(0.1, 2, (35, 27))))
    operator = NBResidualOperator(counts, block_size=7, depth_bins=None, device="cpu")
    dense = operator.toarray()
    right = rng.normal(size=(27, 4))
    left = rng.normal(size=(35, 3))
    np.testing.assert_allclose(operator.matmat(right), dense @ right, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(operator.rmatmat(left), dense.T @ left, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(operator.column_sumsq(), np.square(dense).sum(0), rtol=2e-6)


def _binned_nb(seed=5, shape=(60, 41), bins=8):
    rng = np.random.default_rng(seed)
    counts = sparse.csr_matrix(rng.poisson(rng.uniform(0.1, 2, shape)))
    return NBResidualOperator(counts, block_size=7, depth_bins=bins, device="cpu")


def test_nb_binned_products_match_the_binned_residual():
    operator = _binned_nb()
    residual, _ = operator.dense_binned()
    rng = np.random.default_rng(21)
    right = rng.normal(size=(operator.shape[1], 4))
    left = rng.normal(size=(operator.shape[0], 3))
    np.testing.assert_allclose(operator.matmat(right), residual @ right, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(operator.rmatmat(left), residual.T @ left, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(operator.column_sumsq(), np.square(residual).sum(0),
                               rtol=2e-5, atol=2e-5)
    # chunks far smaller than a row: every boundary case of the nonzero pass
    np.testing.assert_allclose(operator.column_sumsq(nnz_chunk=5),
                               np.square(residual).sum(0), rtol=2e-5, atol=2e-5)


def test_nb_root_weighted_products_match_the_binned_residual():
    operator = _binned_nb()
    residual, root_weight = operator.dense_binned()
    rng = np.random.default_rng(1)
    left = rng.normal(size=(operator.shape[0], 3))
    right = rng.normal(size=(operator.shape[1], 4))
    np.testing.assert_allclose(operator.root_weighted_rmatmat(left),
                               (root_weight * residual).T @ left, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(operator.root_weighted_matmat(right),
                               (root_weight * residual) @ right, rtol=2e-5, atol=2e-5)


def test_nb_null_parameters_round_trip_through_the_constructor():
    """The recorded baseline/dispersion rebuild the identical operator."""
    rng = np.random.default_rng(3)
    counts = sparse.csr_matrix(rng.poisson(rng.uniform(0.1, 2, (50, 30))))
    first = NBResidualOperator(counts, block_size=7, depth_bins=6, device="cpu")
    second = NBResidualOperator(counts, size_factors=first.size_factors, block_size=7,
                                depth_bins=6, device="cpu", baseline=first.baseline,
                                dispersion=first.dispersion)
    np.testing.assert_array_equal(first.dense_binned()[0], second.dense_binned()[0])


# --------------------------------------------------------------------------
# Bernoulli
# --------------------------------------------------------------------------

def dense_bernoulli_reference(counts, depths, n_iter=200):
    X = (np.asarray(counts, dtype=np.float64) > 0).astype(np.float64)
    depths = np.asarray(depths, dtype=np.float64)
    totals = X.sum(axis=0)
    q = np.zeros(X.shape[1], dtype=np.float64)
    for j in range(X.shape[1]):
        if totals[j] == 0:
            continue
        low, high = 1e-12, 1.0
        for _ in range(n_iter):
            mid = np.sqrt(low * high)
            expected = (1.0 - (1.0 - mid) ** depths).sum()
            if expected > totals[j]:
                high = mid
            else:
                low = mid
        q[j] = min(np.sqrt(low * high), 1.0 - 1e-12)
    p = 1.0 - (1.0 - q[None, :]) ** depths[:, None]
    sd = np.sqrt(p * (1.0 - p))
    usable = sd > 0
    Z = np.where(usable, (X - p) / np.where(usable, sd, 1.0), 0.0)
    return q, p, Z


def _counts_and_depths(seed=0, shape=(70, 26)):
    rng = np.random.default_rng(seed)
    depths = rng.integers(3, 60, shape[0]).astype(np.float64)
    detected = rng.random(shape) < (depths[:, None] / 140.0)
    counts = detected * rng.integers(1, 6, shape)
    return sparse.csr_matrix(counts.astype(np.float64)), depths


def test_bernoulli_rate_and_residual_match_the_dense_reference():
    counts, depths = _counts_and_depths()
    q, _, Z = dense_bernoulli_reference(counts.toarray(), depths)
    operator = BernoulliResidualOperator(counts, depths, block_size=7, depth_bins=None,
                                         device="cpu")
    np.testing.assert_allclose(operator.detection_rate, q, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(operator.toarray(), Z, rtol=2e-5, atol=2e-5)


def test_bernoulli_expected_detections_match_the_observed_total():
    counts, depths = _counts_and_depths(seed=3)
    operator = BernoulliResidualOperator(counts, depths, block_size=9, depth_bins=None,
                                         device="cpu")
    p = operator._detection_probability(0, operator.shape[1])
    observed = np.asarray((counts > 0).sum(axis=0)).ravel()
    np.testing.assert_allclose(p.sum(axis=0), observed, rtol=1e-6, atol=1e-6)


def test_bernoulli_binned_products_match_the_binned_residual():
    counts, depths = _counts_and_depths(seed=2)
    operator = BernoulliResidualOperator(counts, depths, block_size=6, depth_bins=8,
                                         device="cpu")
    residual, _ = operator.dense_binned()
    rng = np.random.default_rng(5)
    right = rng.normal(size=(operator.shape[1], 3))
    left = rng.normal(size=(operator.shape[0], 2))
    np.testing.assert_allclose(operator.matmat(right), residual @ right, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(operator.rmatmat(left), residual.T @ left, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(operator.column_sumsq(), np.square(residual).sum(0),
                               rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(operator.column_sumsq(nnz_chunk=5),
                               np.square(residual).sum(0), rtol=1e-4, atol=1e-4)


def test_bernoulli_binned_probabilities_stay_calibrated():
    counts, depths = _counts_and_depths(seed=6)
    operator = BernoulliResidualOperator(counts, depths, block_size=6, depth_bins=9,
                                         device="cpu")
    expected = (operator.bin_p * operator.bin_counts[:, None]).sum(axis=0)
    np.testing.assert_allclose(expected, operator.detection_totals, rtol=1e-5, atol=1e-5)


def test_bernoulli_residual_null_is_not_the_root_fisher_weight():
    counts, depths = _counts_and_depths(seed=9)
    operator = BernoulliResidualOperator(counts, depths, block_size=6, depth_bins=8,
                                         device="cpu")
    p = operator.bin_p[:, :operator.shape[1]]
    residual_null = operator._residual_null_block(0, operator.shape[1], np)
    np.testing.assert_allclose(residual_null, np.sqrt(p / (1 - p)), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(operator.weight_block(0, operator.shape[1], np), p * (1 - p),
                               rtol=1e-5, atol=1e-6)
    assert not np.allclose(residual_null, operator._root_weight_block(0, operator.shape[1], np))


def test_bernoulli_raw_counts_are_binarized():
    depths = np.array([9.0, 11.0, 13.0, 17.0])
    raw = np.array([[4.0, 0.0], [7.0, 2.0], [0.0, 0.0], [1.0, 9.0]])
    kwargs = dict(block_size=2, depth_bins=None, device="cpu")
    np.testing.assert_allclose(
        BernoulliResidualOperator(sparse.csr_matrix(raw), depths, **kwargs).toarray(),
        BernoulliResidualOperator(sparse.csr_matrix((raw > 0) * 1.0), depths, **kwargs).toarray())


def test_bernoulli_degenerate_columns_and_zero_depths_stay_finite():
    depths = np.array([0.0, 0.0, 5.0, 7.0, 9.0, 11.0, 13.0, 20.0])
    counts = np.zeros((8, 4))
    counts[2:, 0] = 3.0
    counts[3, 2] = 1.0
    counts[5, 2] = 2.0
    counts[2, 3] = 1.0
    for bins in (None, 3):
        operator = BernoulliResidualOperator(sparse.csr_matrix(counts), depths, block_size=2,
                                             depth_bins=bins, device="cpu")
        dense = operator.toarray()
        assert np.isfinite(dense).all()
        assert np.abs(dense[:, 0]).max() == 0.0
        assert np.abs(dense[:, 1]).max() == 0.0
        if bins is not None:
            residual, root_weight = operator.dense_binned()
            assert np.abs(residual[:2]).max() == 0.0 and np.abs(root_weight[:2]).max() == 0.0


def test_bernoulli_validation():
    counts = sparse.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="zero depth"):
        BernoulliResidualOperator(counts, np.array([0.0, 5.0]), device="cpu")
    empty = sparse.csr_matrix(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="non-negative"):
        BernoulliResidualOperator(empty, np.array([-1.0, 2.0, 3.0]), device="cpu")
    with pytest.raises(ValueError, match="one value per cell"):
        BernoulliResidualOperator(empty, np.array([1.0, 2.0]), device="cpu")
    counts, depths = _counts_and_depths(seed=16, shape=(12, 3))
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="block_size"):
            BernoulliResidualOperator(counts, depths, block_size=bad, device="cpu")
        with pytest.raises(ValueError, match="block_size"):
            NBResidualOperator(counts, block_size=bad, device="cpu")


def _near_one_operator(device="cpu"):
    counts = np.zeros((4, 1))
    counts[0, 0] = 1.0
    return BernoulliResidualOperator(sparse.csr_matrix(counts), np.full(4, 26.0), block_size=1,
                                     depth_bins=1, device=device,
                                     detection_rate=np.array([0.5]))


def test_near_one_probability_is_not_rounded_away():
    operator = _near_one_operator()
    p = 1.0 - 0.5 ** 26
    assert operator.bin_p.dtype == np.float64
    residual, root_weight = operator.dense_binned()
    np.testing.assert_allclose(residual[1:, 0], -np.sqrt(p / (1 - p)), rtol=1e-6)
    np.testing.assert_allclose(root_weight[:, 0], np.sqrt(p * (1 - p)), rtol=1e-6)


@requires_gpu
def test_bernoulli_gpu_matches_cpu():
    counts, depths = _counts_and_depths(seed=21)
    kwargs = dict(block_size=6, depth_bins=8)
    host = BernoulliResidualOperator(counts, depths, device="cpu", **kwargs)
    device = BernoulliResidualOperator(counts, depths, device="gpu", **kwargs)
    np.testing.assert_allclose(host.detection_rate, device.detection_rate, rtol=1e-9, atol=1e-12)
    rng = np.random.default_rng(22)
    right = rng.normal(size=(host.shape[1], 3)).astype(np.float32)
    left = rng.normal(size=(host.shape[0], 2)).astype(np.float32)
    np.testing.assert_allclose(host.matmat(right), device.matmat(right).get(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(host.rmatmat(left), device.rmatmat(left).get(), rtol=1e-4, atol=1e-4)


@requires_gpu
def test_nb_gpu_matches_cpu():
    rng = np.random.default_rng(23)
    counts = sparse.csr_matrix(rng.poisson(rng.uniform(0.1, 2, (60, 41))))
    host = NBResidualOperator(counts, block_size=7, depth_bins=8, device="cpu")
    device = NBResidualOperator(counts, block_size=7, depth_bins=8, device="gpu")
    right = rng.normal(size=(41, 3)).astype(np.float32)
    np.testing.assert_allclose(host.matmat(right), device.matmat(right).get(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(host.column_sumsq(), device.column_sumsq().get(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("model", ["nb", "bernoulli"])
def test_null_block_width_does_not_change_the_binned_products(model):
    if model == "nb":
        wide = _binned_nb()
        narrow = _binned_nb()
    else:
        counts, depths = _counts_and_depths(seed=2)
        wide, narrow = (BernoulliResidualOperator(counts, depths, block_size=6, depth_bins=8,
                                                  device="cpu") for _ in range(2))
    # one element per block: width falls back to block_size, so every null
    # term spans several blocks, including a ragged last one
    narrow.null_block_elements = 1
    assert len(list(narrow._null_feature_blocks())) > 1
    assert len(list(wide._null_feature_blocks())) == 1
    rng = np.random.default_rng(3)
    right = rng.normal(size=(wide.shape[1], 3))
    left = rng.normal(size=(wide.shape[0], 2))
    for product, argument in [("matmat", right), ("rmatmat", left),
                              ("root_weighted_matmat", right),
                              ("root_weighted_rmatmat", left)]:
        np.testing.assert_allclose(getattr(narrow, product)(argument),
                                   getattr(wide, product)(argument), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(narrow.column_sumsq(), wide.column_sumsq(),
                               rtol=1e-5, atol=1e-5)



# --------------------------------------------------------------------------
# residual clip
# --------------------------------------------------------------------------

def _spiky_nb_counts(seed=11, shape=(80, 40)):
    """Mostly common genes, plus rare genes with a few large counts in shallow cells."""
    rng = np.random.default_rng(seed)
    depth = rng.lognormal(0, 0.6, shape[0])
    rates = np.r_[rng.uniform(0.5, 3, shape[1] - 8), np.full(8, 0.01)]
    counts = rng.poisson(depth[:, None] * rates[None, :])
    shallow = np.argsort(depth)[:10]
    counts[shallow[:8], shape[1] - 8 + np.arange(8)] += rng.integers(3, 8, 8)
    return sparse.csr_matrix(counts.astype(np.float64))


def _clipped_builder(model, depth_bins=8, residual="pearson"):
    """``build(clip)`` for a small fixture of either null."""
    if model == "nb":
        counts = _spiky_nb_counts()
        return lambda clip, device="cpu": NBResidualOperator(
            counts, block_size=7, depth_bins=depth_bins, device=device, clip=clip,
            residual=residual)
    counts, depths = _counts_and_depths(seed=2)
    return lambda clip, device="cpu": BernoulliResidualOperator(
        counts, depths, block_size=6, depth_bins=depth_bins, device=device, clip=clip,
        residual=residual)


def _clip_between(operator, residual):
    """A bound above every zero-observation residual but below the largest residuals."""
    zero_max = operator._max_residual_null()
    clip = max(1.05 * zero_max, float(np.quantile(residual[residual > 0], 0.99)))
    assert clip < residual.max(), "fixture has no residual to clip"
    return clip


@pytest.mark.parametrize("model", ["nb", "bernoulli"])
def test_binned_clip_is_the_clipped_binned_residual(model):
    build = _clipped_builder(model)
    plain = build(None)
    residual, root_weight = plain.dense_binned()
    clip = _clip_between(plain, residual)
    clipped = build(clip)
    expected = np.clip(residual, -clip, clip)
    got, got_root = clipped.dense_binned()
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(got_root, root_weight)
    assert clipped.n_clipped == int((np.abs(residual) > clip).sum()) > 0
    assert plain.n_clipped == 0

    rng = np.random.default_rng(4)
    right = rng.normal(size=(clipped.shape[1], 3))
    left = rng.normal(size=(clipped.shape[0], 2))
    np.testing.assert_allclose(clipped.matmat(right), expected @ right, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(clipped.rmatmat(left), expected.T @ left, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(clipped.column_sumsq(), np.square(expected).sum(0),
                               rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(clipped.column_sumsq(nnz_chunk=5), np.square(expected).sum(0),
                               rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(clipped.root_weighted_matmat(right),
                               (root_weight * expected) @ right, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(clipped.root_weighted_rmatmat(left),
                               (root_weight * expected).T @ left, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("model", ["nb", "bernoulli"])
def test_entries_the_clip_leaves_alone_are_bit_identical(model):
    build = _clipped_builder(model)
    plain, noop = build(None), build(1e6)
    assert noop.n_clipped == 0
    np.testing.assert_array_equal(noop._weighted_counts_host.data,
                                  plain._weighted_counts_host.data)
    np.testing.assert_array_equal(noop._root_weighted_counts_host.data,
                                  plain._root_weighted_counts_host.data)


@pytest.mark.parametrize("model", ["nb", "bernoulli"])
def test_exact_mode_clips_both_signs(model):
    build = _clipped_builder(model, depth_bins=None)
    dense = build(None).toarray()
    clip = 0.8 * min(-dense.min(), dense.max())
    assert (dense < -clip).any() and (dense > clip).any()
    clipped = build(clip)
    assert clipped.n_clipped is None            # not counted in the exact mode
    expected = np.clip(dense, -clip, clip)
    np.testing.assert_allclose(clipped.toarray(), expected, rtol=2e-6, atol=2e-6)
    rng = np.random.default_rng(8)
    right = rng.normal(size=(dense.shape[1], 3))
    left = rng.normal(size=(dense.shape[0], 2))
    np.testing.assert_allclose(clipped.matmat(right), expected @ right, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(clipped.rmatmat(left), expected.T @ left, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(clipped.column_sumsq(), np.square(expected).sum(0),
                               rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("model", ["nb", "bernoulli"])
def test_binned_clip_refuses_zero_residuals_above_it_and_names_them(model):
    build = _clipped_builder(model)
    plain = build(None)
    by_feature = plain._residual_null_max_by_feature()
    worst = int(np.argmax(by_feature))
    with pytest.raises(ValueError, match=rf"exceed clip .* worst: {worst} \("):
        build(0.5 * by_feature.max())
    # a zero residual exactly at the bound is not changed by it
    at_bound = build(float(by_feature.max()))
    assert at_bound.n_clipped >= 0


def test_clip_check_skips_bins_without_cells():
    counts = _spiky_nb_counts()
    parent = NBResidualOperator(counts, block_size=7, depth_bins=8, device="cpu")
    shallow = np.sort(np.argsort(parent.size_factors)[:20])
    kwargs = dict(size_factors=parent.size_factors[shallow], block_size=7, depth_bins=8,
                  device="cpu", baseline=parent.baseline, dispersion=parent.dispersion,
                  bin_assignment=(parent.bin_index[shallow], parent.bin_size_factors))
    subset_max = NBResidualOperator(counts[shallow], **kwargs)._max_residual_null()
    parent_max = parent._max_residual_null()
    assert subset_max < parent_max
    clip = 0.5 * (subset_max + parent_max)
    with pytest.raises(ValueError, match="exceed clip"):
        NBResidualOperator(counts, block_size=7, depth_bins=8, device="cpu", clip=clip)
    subset = NBResidualOperator(counts[shallow], clip=clip, **kwargs)
    np.testing.assert_allclose(subset.dense_binned()[0],
                               np.clip(parent.dense_binned()[0][shallow], -clip, clip),
                               rtol=2e-5, atol=2e-5)


def test_clip_with_no_features():
    empty = sparse.csr_matrix((10, 0))
    nb = NBResidualOperator(empty, size_factors=np.ones(10), depth_bins=4, device="cpu", clip=30)
    bern = BernoulliResidualOperator(empty, depths=np.full(10, 5.0), depth_bins=4,
                                     device="cpu", clip=30)
    assert nb.n_clipped == 0 and bern.n_clipped == 0


@pytest.mark.parametrize("clip", [0, -1.0, float("nan"), float("inf"), True, np.bool_(True),
                                  "30", np.array([30.0])])
def test_clip_validation_rejects(clip):
    with pytest.raises(ValueError, match="clip"):
        NBResidualOperator(_spiky_nb_counts(), depth_bins=8, device="cpu", clip=clip)


@pytest.mark.parametrize("clip", [30, 30.0, np.float32(30), np.int64(30)])
def test_clip_validation_accepts_real_scalars(clip):
    operator = NBResidualOperator(_spiky_nb_counts(), depth_bins=8, device="cpu", clip=clip)
    assert operator.clip == 30.0 and type(operator.clip) is float


def test_nb_clip_auto_scales_with_cell_count():
    counts = _spiky_nb_counts()
    op = NBResidualOperator(counts, depth_bins=8, device="cpu", clip="auto")
    assert op.clip == float(np.clip(np.sqrt(counts.shape[0] / 12.0), 10.0, 50.0))
    from programfinder._residual import _validate_clip
    assert _validate_clip("auto", 2700) == pytest.approx(15.0)
    assert _validate_clip("auto", 100) == 10.0
    assert _validate_clip("auto", 100_000) == 50.0
    with pytest.raises(ValueError, match="n_cells"):
        _validate_clip("auto", 0)


def test_nb_clip_is_validated_before_the_null_fit(monkeypatch):
    import programfinder._residual as residual_module

    def fail(*args, **kwargs):
        raise AssertionError("null fitted before clip was validated")
    monkeypatch.setattr(residual_module, "_null_parameters", fail)
    with pytest.raises(ValueError, match="clip"):
        NBResidualOperator(_spiky_nb_counts(), depth_bins=8, device="cpu", clip=-1)


@requires_gpu
@pytest.mark.parametrize("model,depth_bins", [("nb", 8), ("bernoulli", 8), ("nb", None)])
def test_clipped_gpu_matches_cpu(model, depth_bins):
    build = _clipped_builder(model, depth_bins=depth_bins)
    plain = build(None)
    if depth_bins is None:
        dense = plain.toarray()
        clip = 0.8 * min(-dense.min(), dense.max())
    else:
        clip = _clip_between(plain, plain.dense_binned()[0])
    host, device = build(clip), build(clip, device="gpu")
    assert host.n_clipped == device.n_clipped
    rng = np.random.default_rng(2)
    right = rng.normal(size=(host.shape[1], 3)).astype(np.float32)
    left = rng.normal(size=(host.shape[0], 2)).astype(np.float32)
    products = [("matmat", right), ("rmatmat", left)]
    if depth_bins is not None:
        products += [("root_weighted_matmat", right), ("root_weighted_rmatmat", left)]
    for name, argument in products:
        np.testing.assert_allclose(getattr(host, name)(argument),
                                   getattr(device, name)(argument).get(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(host.column_sumsq(), device.column_sumsq().get(),
                               rtol=1e-4, atol=1e-4)


# --------------------------------------------------------------------------
# Deviance residuals (NB, Poisson, Bernoulli)
# --------------------------------------------------------------------------

def _dense_nb_deviance_ref(counts, size_factors, rate, phi):
    X = np.asarray(counts, dtype=np.float64)
    mu = np.asarray(size_factors, dtype=np.float64)[:, None] * rate[None, :]
    p = np.asarray(phi, dtype=np.float64)[None, :]
    x_safe = np.where(X > 0, X, 1.0)
    t1 = np.where(X > 0, X * np.log(x_safe / mu), 0.0)
    p_safe = np.where(p > 0, p, 1.0)
    nb = t1 - (X + 1.0 / p_safe) * np.log((1.0 + p_safe * X) / (1.0 + p_safe * mu))
    pois = np.where(X > 0, t1 - (X - mu), mu)
    return np.sign(X - mu) * np.sqrt(np.maximum(2.0 * np.where(p > 0, nb, pois), 0.0))


def _assert_binned_products(op, right, left, *, nnz_chunk=None):
    residual, root_weight = op.dense_binned()
    np.testing.assert_allclose(op.matmat(right), residual @ right, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(op.rmatmat(left), residual.T @ left, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(
        op.root_weighted_matmat(right), (root_weight * residual) @ right, rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        op.root_weighted_rmatmat(left), (root_weight * residual).T @ left, rtol=2e-5, atol=2e-5
    )
    sumsq = np.square(residual).sum(0)
    np.testing.assert_allclose(op.column_sumsq(), sumsq, rtol=2e-5, atol=2e-5)
    if nnz_chunk is not None:
        np.testing.assert_allclose(
            op.column_sumsq(nnz_chunk=nnz_chunk), sumsq, rtol=2e-5, atol=2e-5
        )


@pytest.mark.parametrize("dispersion", [0.0, 0.01, "mom"])
def test_nb_deviance_exact_and_binned_match_reference(dispersion):
    rng = np.random.default_rng(17)
    counts = sparse.csr_matrix(rng.poisson(rng.uniform(0.05, 3.0, (45, 29))))
    exact = NBResidualOperator(
        counts, block_size=7, depth_bins=None, device="cpu",
        residual="deviance", dispersion=dispersion,
    )
    ref = _dense_nb_deviance_ref(counts.toarray(), exact.size_factors, exact.rate, exact.dispersion)
    dense = exact.toarray()
    np.testing.assert_allclose(dense, ref, rtol=1e-5, atol=1e-5)

    right = rng.normal(size=(29, 4)).astype(np.float32)
    left = rng.normal(size=(45, 3)).astype(np.float32)
    np.testing.assert_allclose(exact.matmat(right), dense @ right, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(exact.rmatmat(left), dense.T @ left, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(exact.column_sumsq(), np.square(dense).sum(0), rtol=1e-5, atol=1e-5)

    binned = NBResidualOperator(
        counts, block_size=7, depth_bins=8, device="cpu",
        residual="deviance", dispersion=dispersion,
    )
    _assert_binned_products(binned, right, left, nnz_chunk=7)

    full_bins = NBResidualOperator(
        counts, block_size=7, depth_bins=counts.shape[0], device="cpu",
        residual="deviance", dispersion=dispersion,
    )
    np.testing.assert_allclose(full_bins.dense_binned()[0], dense, rtol=2e-5, atol=2e-5)


def test_nb_deviance_default_dispersion_and_spike_compression():
    counts = _spiky_nb_counts()
    pearson = NBResidualOperator(counts, depth_bins=8, device="cpu", residual="pearson")
    deviance = NBResidualOperator(counts, depth_bins=8, device="cpu", residual="deviance")
    assert deviance.residual == "deviance"
    np.testing.assert_allclose(deviance.dispersion, 0.01)
    assert np.abs(deviance.dense_binned()[0]).max() < 0.35 * np.abs(pearson.dense_binned()[0]).max()


@pytest.mark.parametrize("model", ["nb", "bernoulli"])
def test_deviance_with_clip_matches_dense(model):
    build = _clipped_builder(model, residual="deviance")
    plain = build(None)
    z_plain, _ = plain.dense_binned()
    clip = _clip_between(plain, z_plain)
    clipped = build(clip)
    z_clip, w_clip = clipped.dense_binned()
    np.testing.assert_allclose(z_clip, np.clip(z_plain, -clip, clip), rtol=1e-5, atol=1e-5)
    rng = np.random.default_rng(9)
    right = rng.normal(size=(plain.shape[1], 3)).astype(np.float32)
    np.testing.assert_allclose(
        clipped.root_weighted_matmat(right), (w_clip * z_clip) @ right, rtol=2e-5, atol=2e-5
    )


def test_bernoulli_deviance_exact_and_binned_match_reference():
    rng = np.random.default_rng(19)
    mask = rng.random((40, 24)) < rng.uniform(0.05, 0.5, 24)
    counts = sparse.csr_matrix(mask.astype(np.float32))
    depths = rng.uniform(50.0, 200.0, size=40)
    exact = BernoulliResidualOperator(
        counts, depths=depths, block_size=7, depth_bins=None, device="cpu", residual="deviance"
    )
    p = -np.expm1(depths[:, None] * np.log1p(-exact.detection_rate)[None, :])
    usable = p * (1.0 - p) > 0
    ref = np.where(
        usable,
        np.where(counts.toarray() > 0, np.sqrt(-2.0 * np.log(np.where(usable, p, 1.0))),
                 -np.sqrt(-2.0 * np.log1p(-np.where(usable, p, 0.0)))),
        0.0,
    )
    np.testing.assert_allclose(exact.toarray(), ref, rtol=1e-5, atol=1e-5)

    binned = BernoulliResidualOperator(
        counts, depths=depths, block_size=7, depth_bins=6, device="cpu", residual="deviance"
    )
    _assert_binned_products(
        binned,
        rng.normal(size=(24, 3)).astype(np.float32),
        rng.normal(size=(40, 2)).astype(np.float32),
    )


@pytest.mark.parametrize("cls,kwargs,match", [
    (NBResidualOperator, {"residual": "bogus"}, "residual"),
    (BernoulliResidualOperator, {"residual": "bogus"}, "residual"),
    (NBResidualOperator, {"residual": "deviance", "dispersion": -0.1}, "dispersion"),
    (NBResidualOperator, {"residual": "deviance", "dispersion": True}, "dispersion"),
    (NBResidualOperator, {"residual": "deviance", "dispersion": "bad"}, "dispersion"),
    (NBResidualOperator, {"baseline": np.zeros(40), "dispersion": None}, "together"),
    (NBResidualOperator, {"baseline": np.zeros(40), "dispersion": "mom"}, "together"),
    (NBResidualOperator, {"baseline": np.zeros(40), "dispersion": np.zeros(3)}, "one value"),
    (NBResidualOperator, {"baseline": np.zeros(40), "dispersion": -0.1}, "non-negative"),
], ids=[
    "nb-bad-residual", "bern-bad-residual", "neg-dispersion", "bool-dispersion",
    "str-dispersion", "baseline-none-disp", "baseline-mom-disp",
    "baseline-bad-shape", "baseline-neg-disp",
])
def test_deviance_validation_errors(cls, kwargs, match):
    counts = _spiky_nb_counts()
    with pytest.raises(ValueError, match=match):
        cls(counts, depth_bins=8, device="cpu", **kwargs)


def test_nb_baseline_accepts_scalar_dispersion():
    counts = _spiky_nb_counts()
    base = NBResidualOperator(counts, depth_bins=8, device="cpu", residual="deviance")
    rebuilt = NBResidualOperator(
        counts, size_factors=base.size_factors, depth_bins=8, device="cpu",
        residual="deviance", baseline=base.baseline, dispersion=0.01,
    )
    np.testing.assert_array_equal(base.dense_binned()[0], rebuilt.dense_binned()[0])


@requires_gpu
@pytest.mark.parametrize("model,depth_bins,dispersion", [
    ("nb", 8, 0.0),
    ("nb", None, 0.01),
    ("bernoulli", 8, None),
])
def test_deviance_gpu_matches_cpu(model, depth_bins, dispersion):
    counts = _spiky_nb_counts()
    cls = NBResidualOperator if model == "nb" else BernoulliResidualOperator
    kw = dict(depth_bins=depth_bins, residual="deviance")
    if model == "nb":
        kw["dispersion"] = dispersion
    host, dev = cls(counts, device="cpu", **kw), cls(counts, device="gpu", **kw)
    rng = np.random.default_rng(4)
    right = rng.normal(size=(host.shape[1], 3)).astype(np.float32)
    left = rng.normal(size=(host.shape[0], 2)).astype(np.float32)
    products = [("matmat", right), ("rmatmat", left)]
    if depth_bins is not None:
        products += [("root_weighted_matmat", right), ("root_weighted_rmatmat", left)]
    for name, argument in products:
        np.testing.assert_allclose(
            getattr(host, name)(argument), getattr(dev, name)(argument).get(),
            rtol=1e-4, atol=1e-4,
        )
    np.testing.assert_allclose(host.column_sumsq(), dev.column_sumsq().get(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("model", ["nb", "bernoulli"])
@pytest.mark.parametrize("residual", ["pearson", "deviance"])
@pytest.mark.parametrize("clipped", [False, True])
def test_chunked_binned_construction_matches_single_chunk(model, residual, clipped, monkeypatch):
    build = _clipped_builder(model, residual=residual)
    plain = build(None)
    clip = _clip_between(plain, plain.dense_binned()[0]) if clipped else None
    ref = build(clip) if clipped else plain
    if clipped:
        assert ref.n_clipped > 0
    # Materialize lazy root-weighted cache BEFORE monkeypatching nnz_chunk.
    ref_rw = ref._root_weighted_counts_host.data.copy()
    cls = NBResidualOperator if model == "nb" else BernoulliResidualOperator
    monkeypatch.setattr(cls, "nnz_chunk", 17)
    chunked = build(clip)
    assert chunked.n_clipped == ref.n_clipped
    np.testing.assert_array_equal(
        chunked._weighted_counts_host.data, ref._weighted_counts_host.data
    )
    np.testing.assert_array_equal(chunked._root_weighted_counts_host.data, ref_rw)


@pytest.mark.parametrize("model", ["nb", "bernoulli"])
def test_lazy_root_weighted_shared_indices_and_exact_csc_cache(model):
    raw = _spiky_nb_counts().tocsr().astype(np.float32)
    raw.sort_indices()
    raw.sum_duplicates()
    raw.eliminate_zeros()
    if model == "bernoulli":
        raw.data[:] = 1.0
    cls = NBResidualOperator if model == "nb" else BernoulliResidualOperator
    op = cls(raw, depth_bins=8, device="cpu")
    # Canonical CSR input is reused without copying indices/indptr
    assert op._observations is raw
    assert op._weighted_counts_host.has_canonical_format
    assert np.shares_memory(op._weighted_counts_host.indices, raw.indices)
    assert np.shares_memory(op._weighted_counts_host.indptr, raw.indptr)
    # Root-weighted cache stays lazy until accessed
    assert op._root_weighted_counts_host_cache is None
    rw = op._root_weighted_counts_host
    assert op._root_weighted_counts_host_cache is rw
    assert rw.has_canonical_format
    assert np.shares_memory(rw.indices, op._weighted_counts_host.indices)
    assert np.shares_memory(rw.indptr, op._weighted_counts_host.indptr)
    # Exact mode lazily caches the CSC view across repeated products
    exact = cls(raw, depth_bins=None, device="cpu")
    assert exact._observations_csc is None
    right = np.ones((raw.shape[1], 2), dtype=np.float32)
    exact.matmat(right)
    cached_csc = exact._observations_csc
    assert sparse.isspmatrix_csc(cached_csc)
    exact.matmat(right)
    assert exact._observations_csc is cached_csc


def test_canonical_csr_edge_cases_and_buffer_immutability():
    # 1. Non-canonical CSR with duplicates, explicit zeros, and fractional values
    data = np.array([0.5, 0.5, 0.0, 2.0, 1.0], dtype=np.float32)
    indices = np.array([1, 1, 0, 2, 0], dtype=np.int32)
    indptr = np.array([0, 3, 5], dtype=np.int32)
    csr = sparse.csr_matrix((data, indices, indptr), shape=(2, 3))
    orig_data, orig_idx, orig_ptr = data.copy(), indices.copy(), indptr.copy()
    NBResidualOperator(csr, size_factors=np.array([1.0, 1.0]), depth_bins=2, device="cpu")
    bern = BernoulliResidualOperator(csr, depth_bins=2, device="cpu")
    np.testing.assert_array_equal(csr.data, orig_data)
    np.testing.assert_array_equal(csr.indices, orig_idx)
    np.testing.assert_array_equal(csr.indptr, orig_ptr)
    # Default depths=None uses pre-binarization row sums
    np.testing.assert_allclose(bern.depths, np.array([1.0, 3.0]))
    assert bern.binarized is True

    # 2. Canonical float32 CSR with explicit zeros (NB) and non-binary entries (Bernoulli)
    canon_zero = sparse.csr_matrix(
        (np.array([0.0, 2.0, 1.0], dtype=np.float32),
         np.array([0, 2, 0], dtype=np.int32),
         np.array([0, 2, 3], dtype=np.int32)),
        shape=(2, 3),
    )
    canon_zero.has_canonical_format = True
    cz_data = canon_zero.data.copy()
    nb_cz = NBResidualOperator(
        canon_zero, size_factors=np.array([1.0, 1.0]), depth_bins=2, device="cpu"
    )
    assert nb_cz._observations is not canon_zero
    assert nb_cz._observations.nnz == 2
    np.testing.assert_array_equal(canon_zero.data, cz_data)

    # 3. Unpruned canonical CSR (len(data) > indptr[-1])
    unpruned = sparse.csr_matrix(
        (np.array([1.0, 1.0, 9.0], dtype=np.float32),
         np.array([0, 1, 2], dtype=np.int32),
         np.array([0, 1, 2], dtype=np.int32)),
        shape=(2, 3),
    )
    unpruned.has_canonical_format = True
    nb_up = NBResidualOperator(
        unpruned, size_factors=np.array([1.0, 1.0]), depth_bins=2, device="cpu"
    )
    b_up = BernoulliResidualOperator(
        unpruned, depths=np.array([1.0, 1.0]), depth_bins=2, device="cpu"
    )
    assert nb_up._weighted_counts_host.data.size == nb_up._weighted_counts_host.nnz == 2
    assert b_up._weighted_counts_host.data.size == b_up._weighted_counts_host.nnz == 2

    # 4. Empty canonical CSR (nnz == 0)
    empty = sparse.csr_matrix((4, 3), dtype=np.float32)
    empty.has_canonical_format = True
    nb_e = NBResidualOperator(empty, size_factors=np.ones(4), depth_bins=2, device="cpu")
    b_e = BernoulliResidualOperator(empty, depths=np.ones(4), depth_bins=2, device="cpu")
    assert nb_e._observations is empty and b_e._observations is empty
    right = np.ones((3, 2), dtype=np.float32)
    np.testing.assert_array_equal(b_e.matmat(right), np.zeros((4, 2), dtype=np.float32))
    assert np.all(np.isfinite(nb_e.matmat(right)))


def test_null_parameters_chunked_and_duplicate_csr():
    counts = _spiky_nb_counts().tocsr().astype(np.float32)
    sf = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    sf = sf / sf.mean()
    base_full, phi_full = _null_parameters(counts, sf)
    base_chunk, phi_chunk = _null_parameters(counts, sf, nnz_chunk=17)
    np.testing.assert_allclose(base_chunk, base_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(phi_chunk, phi_full, rtol=1e-12, atol=1e-12)

    # Duplicate-index CSR must sum duplicates before squaring: (a + b)^2 != a^2 + b^2
    dup = sparse.csr_matrix(
        (np.array([2.0, 3.0, 1.0], dtype=np.float32),
         np.array([0, 0, 1], dtype=np.int32),
         np.array([0, 2, 3], dtype=np.int32)),
        shape=(2, 2),
    )
    ref = dup.copy()
    ref.sum_duplicates()
    b_dup, p_dup = _null_parameters(dup, np.array([1.0, 1.0]))
    b_ref, p_ref = _null_parameters(ref, np.array([1.0, 1.0]))
    np.testing.assert_allclose(b_dup, b_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_dup, p_ref, rtol=1e-12, atol=1e-12)


@requires_gpu
def test_bernoulli_gpu_bin_p_exact_one_near_saturation():
    # 34 cells in one bin with p_ij == 1.0: summing then dividing keeps bin_p == 1.0
    # exact on GPU instead of 34 * (1/34) = 1 - 1.11e-16 blowing up zero residuals.
    counts = sparse.csr_matrix(([1.0], ([0], [0])), shape=(34, 1), dtype=np.float32)
    depths = np.full(34, 64.0)
    rate = np.array([0.5])
    op = BernoulliResidualOperator(
        counts, depths=depths, detection_rate=rate, depth_bins=1, device="gpu"
    )
    assert op.bin_p[0, 0] == 1.0
    assert op._max_residual_null() == 0.0
    np.testing.assert_array_equal(op.dense_binned()[0], np.zeros((34, 1), dtype=np.float32))
    clipped = BernoulliResidualOperator(
        counts, depths=depths, detection_rate=rate, depth_bins=1, clip=5.0, device="gpu"
    )
    assert clipped.n_clipped == 0


@requires_gpu
@pytest.mark.parametrize("model", ["nb", "bernoulli"])
@pytest.mark.parametrize("residual", ["pearson", "deviance"])
@pytest.mark.parametrize("clipped", [False, True])
def test_gpu_binned_null_matches_cpu(model, residual, clipped, monkeypatch):
    build = _clipped_builder(model, residual=residual)
    plain = build(None)
    clip = _clip_between(plain, plain.dense_binned()[0]) if clipped else None
    cls = NBResidualOperator if model == "nb" else BernoulliResidualOperator
    monkeypatch.setattr(cls, "nnz_chunk", 17)
    host = build(clip, device="cpu")
    dev = build(clip, device="gpu")
    if clipped:
        assert host.n_clipped > 0
    assert dev.n_clipped == host.n_clipped
    if model == "bernoulli":
        np.testing.assert_allclose(dev.bin_p, host.bin_p, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        dev._weighted_counts_host.data, host._weighted_counts_host.data, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        dev._root_weighted_counts_host.data, host._root_weighted_counts_host.data,
        rtol=1e-5, atol=1e-5,
    )
