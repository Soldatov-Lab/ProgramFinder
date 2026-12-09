"""JADE: the first tests the module has ever had.

The contract under test is the one the rest of the package relies on:
``sources == unmixing @ whitening @ (p - p.mean(1)[:, None])`` exactly, a
converged joint diagonalisation, planted heavy-tailed sources recovered up to
permutation and sign, and invariance of the *solution* (not the path) to the
Jacobi pair ordering on well-separated data.
"""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from programfinder import _jade
from programfinder._backend import gpu_available

requires_gpu = pytest.mark.skipif(not gpu_available(), reason="no CUDA device")


def _planted(seed=0, m=8, T=20000):
    rng = np.random.default_rng(seed)
    S = rng.laplace(size=(m, T))
    S[: m // 2] = rng.standard_normal((m // 2, T)) ** 3
    A = rng.standard_normal((m, m))
    return A @ S, S


def _matched_abs_corr(a, b):
    corr = np.abs(np.corrcoef(a, b)[: a.shape[0], a.shape[0]:])
    i, j = linear_sum_assignment(-corr)
    return corr[i, j]


def test_round_robin_covers_every_pair_once_per_sweep():
    for m in (4, 7, 12):
        rounds = _jade.round_robin_pairs(m, schedule_seed=3)
        pairs = [tuple(sorted(p)) for left, right in rounds
                 for p in zip(left.tolist(), right.tolist())]
        assert len(pairs) == len(set(pairs)) == m * (m - 1) // 2
        for left, right in rounds:                      # disjoint within a round
            assert len(set(left.tolist()) | set(right.tolist())) == 2 * left.size


def test_whitening_produces_unit_covariance():
    X, _ = _planted()
    W, centred = _jade.whiten(X)
    z = W @ centred
    np.testing.assert_allclose(z @ z.T / z.shape[1], np.eye(z.shape[0]), atol=1e-10)


def test_contract_identity_and_convergence_cpu():
    X, S = _planted()
    whitening, unmixing, sources, diag = _jade.jade(X, use_gpu=False)
    centred = X - X.mean(1)[:, None]
    np.testing.assert_allclose(unmixing @ whitening @ centred, sources, atol=1e-12)
    np.testing.assert_allclose(unmixing @ unmixing.T, np.eye(X.shape[0]), atol=1e-10)
    assert diag["converged"] and diag["device"] == "cpu"
    assert _matched_abs_corr(sources, S).min() > 0.98


def test_solution_is_invariant_to_the_jacobi_schedule_on_separable_data():
    X, _ = _planted(seed=1)
    _, _, base, _ = _jade.jade(X, use_gpu=False)
    for seed in (1, 2):
        _, _, alt, _ = _jade.jade(X, use_gpu=False, schedule_seed=seed)
        assert _matched_abs_corr(base, alt).min() > 0.999


def test_gaussian_data_does_not_get_invented_structure():
    """No fourth-order structure: the fit must not manufacture non-Gaussian sources."""
    from scipy.stats import kurtosis

    rng = np.random.default_rng(4)
    X = rng.standard_normal((5, 5)) @ rng.standard_normal((5, 20000))
    _, _, sources, diag = _jade.jade(X, use_gpu=False)
    assert diag["converged"]
    assert np.abs(kurtosis(sources, axis=1, fisher=True)).max() < 0.2


@requires_gpu
def test_gpu_and_cpu_agree():
    X, _ = _planted(seed=2)
    _, U_cpu, src_cpu, _ = _jade.jade(X, use_gpu=False)
    _, U_gpu, src_gpu, diag = _jade.jade(X, use_gpu=True)
    assert diag["device"] == "gpu"
    assert _matched_abs_corr(src_cpu, src_gpu).min() > 0.9999


def test_cumulant_matrices_matches_fourth_order_definition():
    rng = np.random.default_rng(7)
    m, n_obs = 5, 2500
    z = rng.laplace(size=(m, n_obs))
    stack = _jade.cumulant_matrices(z, np)
    # 1024 B forces multi-chunk P @ P.T AND multi-tile subtraction (pair_chunk=5 < 15) on CPU
    stack_chunked = _jade.cumulant_matrices(z, np, max_chunk_bytes=1024)
    r = (z @ z.T) / n_obs
    pi, pj = np.tril_indices(m)
    ref = np.empty_like(stack)
    for k, (i, j) in enumerate(zip(pi, pj)):
        zij = z[i] * z[j]
        c = ((zij[None, :] * z) @ z.T) / n_obs
        c -= r[i, j] * r + np.outer(r[:, i], r[:, j]) + np.outer(r[:, j], r[:, i])
        if i != j:
            c *= np.sqrt(2.0)
        ref[k] = c
    np.testing.assert_allclose(stack, ref, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(stack_chunked, ref, atol=1e-12, rtol=1e-12)


def test_jacobi_diagonalises_45_degree_symmetry_singularity():
    """tn < 0, tf == 0 (pure off-diagonal 2x2) must rotate by pi/4, not falsely converge."""
    stack = np.array([[[0.0, 1.0], [1.0, 0.0]]], dtype=np.float64)
    rot, diag = _jade.joint_diagonalise(stack.copy(), 2, 1e-10, 20, np)
    assert diag["converged"] and diag["rotations"] >= 1
    rotated = rot.T @ stack[0] @ rot
    assert abs(rotated[0, 1]) < 1e-12
    # Shape validation on CPU (and GPU inside test_gpu_jacobi_edge_cases_and_noncontiguous_copyback)
    with pytest.raises(ValueError, match="cumulant stack must have shape"):
        _jade.joint_diagonalise(np.zeros((3, 4, 4), dtype=np.float64), 5, 1e-6, 10, np)
    if gpu_available():
        import cupy as cp

        rot_g, diag_g = _jade.joint_diagonalise(cp.asarray(stack), 2, 1e-10, 20, cp)
        assert diag_g["converged"] and diag_g["rotations"] >= 1
        rotated_g = cp.asnumpy(rot_g).T @ stack[0] @ cp.asnumpy(rot_g)
        assert abs(rotated_g[0, 1]) < 1e-12


@requires_gpu
@pytest.mark.parametrize("m", [1, 7, 24])
def test_gpu_cumulants_and_jacobi_match_cpu(m):
    import cupy as cp

    # m=24 yields nbcm=300 > 256, exercising the strided reduction loop in jacobi_angles
    X, _ = _planted(seed=3 + m, m=m, T=4000)
    W, centred = _jade.whiten(X)
    z_cpu = W @ centred
    s_cpu = _jade.cumulant_matrices(z_cpu, np)
    s_gpu = _jade.cumulant_matrices(cp.asarray(z_cpu), cp, max_chunk_bytes=65536)
    np.testing.assert_allclose(cp.asnumpy(s_gpu), s_cpu, atol=1e-12, rtol=1e-12)

    thr = 1.0 / np.sqrt(z_cpu.shape[1]) / 100.0
    rot_cpu, diag_cpu = _jade.joint_diagonalise(s_cpu.copy(), m, thr, 200, np, schedule_seed=3)
    rot_gpu, diag_gpu = _jade.joint_diagonalise(s_gpu.copy(), m, thr, 200, cp, schedule_seed=3)
    assert diag_cpu["converged"] and diag_gpu["converged"]
    np.testing.assert_allclose(cp.asnumpy(rot_gpu), rot_cpu, atol=1e-10, rtol=1e-10)


@requires_gpu
def test_gpu_jacobi_edge_cases_and_noncontiguous_copyback():
    import cupy as cp

    # Shape validation before CUDA launch
    with pytest.raises(ValueError, match="cumulant stack must have shape"):
        _jade.joint_diagonalise(cp.zeros((3, 4, 4), dtype=cp.float64), 5, 1e-6, 10, cp)

    # Empty stack (nbcm == 0) and max_sweeps == 0 match CPU diagnostics
    for max_sweeps in (0, 10):
        r_cpu, d_cpu = _jade.joint_diagonalise(np.zeros((0, 4, 4)), 4, 1e-6, max_sweeps, np)
        r_gpu, d_gpu = _jade.joint_diagonalise(cp.zeros((0, 4, 4)), 4, 1e-6, max_sweeps, cp)
        np.testing.assert_allclose(cp.asnumpy(r_gpu), r_cpu)
        assert d_gpu["sweeps"] == d_cpu["sweeps"]
        assert d_gpu["converged"] == d_cpu["converged"]
        assert d_gpu["max_angle_final"] == d_cpu["max_angle_final"]

    # Non-contiguous stack is mutated in place with R.T @ S @ R
    X, _ = _planted(seed=11, m=6, T=3000)
    W, centred = _jade.whiten(X)
    s_orig = _jade.cumulant_matrices(W @ centred, np)
    buf = cp.zeros((s_orig.shape[0] * 2, 6, 6), dtype=cp.float64)
    buf[::2] = cp.asarray(s_orig)
    view = buf[::2]
    assert not view.flags.c_contiguous
    rot_g, diag_g = _jade.joint_diagonalise(view, 6, 1e-6, 200, cp)
    assert diag_g["converged"]
    R = cp.asnumpy(rot_g)
    expected = np.einsum("ij,kjl,lm->kim", R.T, s_orig, R)
    np.testing.assert_allclose(cp.asnumpy(view), expected, atol=1e-10, rtol=1e-10)
