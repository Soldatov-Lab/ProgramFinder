"""JADE (Cardoso & Souloumiac 1993) for the feature-independent ICA arm.

Written from the published algorithm, not derived from `jadeR.py`, which is
GPL-3 and would relicense this repository.

Contract is identical to picard's
`picard(..., ortho=True, whiten=True, centering=True)`: observations are
columns of `p` (genes or peaks), the estimate is an orthogonal rotation of the
whitened data, and the returned triple satisfies

    sources == unmixing @ whitening @ (p - p.mean(1)[:, None])

exactly. Only the contrast differs: a fourth-order cumulant joint
diagonalisation instead of the tanh log-density.

GPU notes. Both stages run on the device when cupy is importable. The cumulant
stage is a batch of m(m+1)/2 GEMMs of shape (m x T)(T x m) and is bandwidth
bound; the Jacobi stage is latency bound -- each rotation touches only
4 * nbcm * m doubles -- so it is driven with the round-robin pair ordering,
which retires floor(m/2) DISJOINT pairs per launch instead of one. Rotations on
disjoint index pairs commute, and a pair's angle reads only the four entries
(p,p), (p,q), (q,p), (q,q), which the other pairs of the round never touch, so
a batched round is numerically identical to applying those same rotations one
at a time -- it is the classical cyclic Jacobi under a different, equally valid
pair ordering, not an approximation of it.

Peak device memory is one (T x m) whitened copy plus the (nbcm, m, m) cumulant
stack: 88 MB + 26 MB at m=50, T=221330.
"""
from __future__ import annotations

import time

import numpy as np

from ._backend import array_module as _array_module


def round_robin_pairs(m, schedule_seed=None):
    """Circle method: m-1 rounds of disjoint pairs covering every pair once.

    An odd m gets a bye index that is dropped from the round it appears in.

    `schedule_seed` permutes the order of the rounds. Any ordering that covers
    every pair once per sweep is a valid cyclic Jacobi sweep, so this leaves the
    algorithm intact while changing the path it takes. JADE has no random
    initialisation, so re-fitting under permuted schedules is what replaces the
    optimiser-restart check the tanh arm uses: columns that agree across
    schedules are identified by the cumulants, and columns that move are not.
    """
    order = list(range(m))
    bye = None
    if m % 2:
        bye = m
        order.append(bye)
    n = len(order)
    rounds = []
    for _ in range(n - 1):
        pairs = [(order[i], order[n - 1 - i]) for i in range(n // 2)]
        if bye is not None:
            pairs = [(a, b) for a, b in pairs if bye not in (a, b)]
        rounds.append((np.array([a for a, _ in pairs], np.intp),
                       np.array([b for _, b in pairs], np.intp)))
        order = [order[0], order[-1], *order[1:-1]]
    if schedule_seed is not None:
        np.random.default_rng(schedule_seed).shuffle(rounds)
    seen = {tuple(sorted(pair)) for left, right in rounds
            for pair in zip(left.tolist(), right.tolist())}
    if len(seen) != m * (m - 1) // 2:
        raise AssertionError("round-robin schedule does not cover every pair once")
    return rounds


def whiten(p):
    """Centre over observations and whiten to unit-variance components."""
    x = np.asarray(p, np.float64)
    x = x - x.mean(1)[:, None]
    m, n_obs = x.shape
    covariance = (x @ x.T) / n_obs
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    if values[-1] <= 0:
        raise ValueError("Whitening requires a full-rank centred loading matrix")
    return (vectors / np.sqrt(values)).T, x


_CUDA_JACOBI_SRC = r"""
extern "C" __global__
void jacobi_angles(
    const double* __restrict__ stack,
    const int* __restrict__ left,
    const int* __restrict__ right,
    int nbcm, int m, int n_pairs, double threshold,
    double* __restrict__ cos_out,
    double* __restrict__ sin_out,
    double* __restrict__ max_out,
    int* __restrict__ cnt_out
) {
    int pair_idx = blockIdx.x;
    if (pair_idx >= n_pairs) return;
    int p = left[pair_idx];
    int q = right[pair_idx];
    size_t m2 = (size_t)m * (size_t)m;
    double ton = 0.0, toff = 0.0;
    for (int k = threadIdx.x; k < nbcm; k += blockDim.x) {
        const double* M = stack + (size_t)k * m2;
        double g0 = M[p * m + p] - M[q * m + q];
        double g1 = M[p * m + q] + M[q * m + p];
        ton += g0 * g0 - g1 * g1;
        toff += 2.0 * g0 * g1;
    }
    __shared__ double s_ton[256];
    __shared__ double s_toff[256];
    s_ton[threadIdx.x] = ton;
    s_toff[threadIdx.x] = toff;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_ton[threadIdx.x] += s_ton[threadIdx.x + stride];
            s_toff[threadIdx.x] += s_toff[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double tn = s_ton[0], tf = s_toff[0];
        double hyp = hypot(tn, tf);
        double theta = 0.5 * atan2(tf, tn + hyp);
        double mag = fabs(theta);
        max_out[pair_idx] = mag;
        if (mag > threshold) {
            cos_out[pair_idx] = cos(theta);
            sin_out[pair_idx] = sin(theta);
            atomicAdd(cnt_out, 1);
        } else {
            cos_out[pair_idx] = 1.0;
            sin_out[pair_idx] = 0.0;
        }
    }
}

extern "C" __global__
void jacobi_rotate_rows(
    double* __restrict__ stack,
    const int* __restrict__ left,
    const int* __restrict__ right,
    const double* __restrict__ cs,
    const double* __restrict__ sn,
    int nbcm, int m, int n_pairs
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)nbcm * (size_t)n_pairs * (size_t)m;
    if (idx >= total) return;
    int col = (int)(idx % (size_t)m);
    size_t tmp = idx / (size_t)m;
    int pair_idx = (int)(tmp % (size_t)n_pairs);
    size_t k = tmp / (size_t)n_pairs;
    double c = cs[pair_idx], s = sn[pair_idx];
    if (s == 0.0) return;
    int p = left[pair_idx], q = right[pair_idx];
    double* M = stack + k * (size_t)m * (size_t)m;
    double vp = M[p * m + col];
    double vq = M[q * m + col];
    M[p * m + col] = c * vp + s * vq;
    M[q * m + col] = c * vq - s * vp;
}

extern "C" __global__
void jacobi_rotate_cols(
    double* __restrict__ stack,
    const int* __restrict__ left,
    const int* __restrict__ right,
    const double* __restrict__ cs,
    const double* __restrict__ sn,
    int nbcm, int m, int n_pairs
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)nbcm * (size_t)n_pairs * (size_t)m;
    if (idx >= total) return;
    int row = (int)(idx % (size_t)m);
    size_t tmp = idx / (size_t)m;
    int pair_idx = (int)(tmp % (size_t)n_pairs);
    size_t k = tmp / (size_t)n_pairs;
    double c = cs[pair_idx], s = sn[pair_idx];
    if (s == 0.0) return;
    int p = left[pair_idx], q = right[pair_idx];
    double* M = stack + k * (size_t)m * (size_t)m;
    double vp = M[row * m + p];
    double vq = M[row * m + q];
    M[row * m + p] = c * vp + s * vq;
    M[row * m + q] = c * vq - s * vp;
}
"""
_CUDA_JACOBI_KERNELS = None


def _get_cuda_jacobi_kernels(xp):
    global _CUDA_JACOBI_KERNELS
    if _CUDA_JACOBI_KERNELS is None:
        mod = xp.RawModule(code=_CUDA_JACOBI_SRC)
        _CUDA_JACOBI_KERNELS = (
            mod.get_function("jacobi_angles"),
            mod.get_function("jacobi_rotate_rows"),
            mod.get_function("jacobi_rotate_cols"),
        )
    return _CUDA_JACOBI_KERNELS


def cumulant_matrices(z, xp):
    """The m(m+1)/2 distinct fourth-order cumulant slices, stacked.

    Off-diagonal slices carry the sqrt(2) weight that makes the stacked
    criterion equal the one over the full, doubly-counted cumulant set.
    Uses chunked symmetric pairwise products ``P @ P.T`` to exploit full
    4-tuple symmetry in large saturated GEMMs.
    """
    m, n_obs = z.shape
    pi_np, pj_np = np.tril_indices(m)
    n_pairs = int(pi_np.size)
    pi, pj = xp.asarray(pi_np), xp.asarray(pj_np)

    # Accumulate symmetric pairwise fourth moments G[(i,j),(a,b)] = mean_t (z_i z_j z_a z_b)
    # in chunks bounded to ~256 MB so large m stay well inside VRAM.
    itemsize = int(np.dtype(z.dtype).itemsize)
    chunk = max(1024, min(int(n_obs), int(256_000_000 // max(n_pairs * itemsize, 1))))
    G = xp.zeros((n_pairs, n_pairs), dtype=z.dtype)
    for start in range(0, int(n_obs), chunk):
        zc = z[:, start : min(start + chunk, int(n_obs))]
        P = zc[pi] * zc[pj]
        G += P @ P.T
        del P
    G /= n_obs

    stack = xp.empty((n_pairs, m, m), dtype=z.dtype)
    stack[:, pi, pj] = G
    stack[:, pj, pi] = G
    del G

    # Empirical second moments rather than the identity: z is whitened only to
    # working precision, and the cumulant definition wants the moments in hand.
    r = (z @ z.T) / n_obs
    ri, rj = r[:, pi].T, r[:, pj].T
    stack -= r[pi, pj][:, None, None] * r[None, :, :]
    stack -= ri[:, :, None] * rj[:, None, :]
    stack -= rj[:, :, None] * ri[:, None, :]
    off = pi != pj
    if bool(off.any()):
        stack[off] *= float(np.sqrt(2.0))
    return stack


def _joint_diagonalise_gpu(stack, m, threshold, max_sweeps, xp, schedule_seed=None):
    """In-place CUDA cyclic Jacobi (zero temporary stack copies, 1 sync per sweep)."""
    k_angles, k_rows, k_cols = _get_cuda_jacobi_kernels(xp)
    stack_c = xp.ascontiguousarray(stack, dtype=xp.float64)
    nbcm = int(stack_c.shape[0])
    rotation = xp.eye(m, dtype=xp.float64)
    schedule = [
        (xp.asarray(left, dtype=xp.int32), xp.asarray(right, dtype=xp.int32))
        for left, right in round_robin_pairs(m, schedule_seed)
        if left.size > 0
    ]
    if not schedule:
        return rotation, dict(
            sweeps=1, rotations=0, converged=True, threshold=float(threshold),
            max_angle_final=0.0, max_angle_trace=[0.0],
        )
    max_pairs = max(int(left.size) for left, _ in schedule)
    cs = xp.empty(max_pairs, dtype=xp.float64)
    sn = xp.empty(max_pairs, dtype=xp.float64)
    mags = xp.empty(max_pairs, dtype=xp.float64)
    cnt_buf = xp.zeros(1, dtype=xp.int32)
    trace, sweeps, rotations = [], 0, 0
    active = True
    while active and sweeps < max_sweeps:
        sweeps += 1
        cnt_buf.fill(0)
        sweep_max = xp.zeros((), dtype=xp.float64)
        for left, right in schedule:
            npairs = int(left.size)
            k_angles(
                (npairs,), (256,),
                (stack_c, left, right, nbcm, m, npairs, float(threshold), cs, sn, mags, cnt_buf),
            )
            sweep_max = xp.maximum(sweep_max, mags[:npairs].max())
            grid = (nbcm * npairs * m + 255) // 256
            k_rows((grid,), (256,), (stack_c, left, right, cs, sn, nbcm, m, npairs))
            k_cols((grid,), (256,), (stack_c, left, right, cs, sn, nbcm, m, npairs))
            k_cols(((npairs * m + 255) // 256,), (256,), (rotation, left, right, cs, sn, 1, m, npairs))
        cnt = int(cnt_buf[0])
        rotations += cnt
        trace.append(float(sweep_max))
        active = cnt > 0
    if stack_c is not stack:
        stack[...] = stack_c
    return rotation, dict(
        sweeps=sweeps, rotations=rotations, converged=not active, threshold=float(threshold),
        max_angle_final=float(trace[-1]) if trace else None,
        max_angle_trace=[float(v) for v in trace],
    )


def joint_diagonalise(stack, m, threshold, max_sweeps, xp, schedule_seed=None):
    """Batched cyclic Jacobi. Returns (rotation, diagnostics)."""
    if xp is not np and np.dtype(stack.dtype) == np.float64:
        return _joint_diagonalise_gpu(stack, m, threshold, max_sweeps, xp, schedule_seed)
    rotation = xp.eye(m, dtype=stack.dtype)
    schedule = [(xp.asarray(left), xp.asarray(right))
                for left, right in round_robin_pairs(m, schedule_seed)
                if left.size > 0]
    trace, sweeps, rotations = [], 0, 0
    active = True
    while active and sweeps < max_sweeps:
        active = False
        sweeps += 1
        sweep_max = 0.0
        for left, right in schedule:
            # Angle from the (p,p), (q,q), (p,q) entries only -- untouched by
            # this round's other, index-disjoint pairs.
            g0 = stack[:, left, left] - stack[:, right, right]
            g1 = stack[:, left, right] + stack[:, right, left]
            ton = (g0 * g0 - g1 * g1).sum(0)
            toff = (2.0 * g0 * g1).sum(0)
            hypot = xp.sqrt(ton * ton + toff * toff)
            theta = 0.5 * xp.arctan2(toff, ton + hypot)
            magnitude = xp.abs(theta)
            turning = magnitude > threshold
            count = int(turning.sum())
            sweep_max = max(sweep_max, float(magnitude.max()))
            if not count:
                continue
            active = True
            rotations += count
            theta = xp.where(turning, theta, 0.0)
            cos, sin = xp.cos(theta), xp.sin(theta)
            rows_p, rows_q = stack[:, left, :], stack[:, right, :]
            cr, sr = cos[None, :, None], sin[None, :, None]
            stack[:, left, :] = cr * rows_p + sr * rows_q
            stack[:, right, :] = cr * rows_q - sr * rows_p
            cols_p, cols_q = stack[:, :, left], stack[:, :, right]
            cc, sc = cos[None, None, :], sin[None, None, :]
            stack[:, :, left] = cc * cols_p + sc * cols_q
            stack[:, :, right] = cc * cols_q - sc * cols_p
            vec_p, vec_q = rotation[:, left], rotation[:, right]
            cv, sv = cos[None, :], sin[None, :]
            rotation[:, left] = cv * vec_p + sv * vec_q
            rotation[:, right] = cv * vec_q - sv * vec_p
        trace.append(sweep_max)
    return rotation, dict(sweeps=sweeps, rotations=rotations,
                          converged=not active, threshold=float(threshold),
                          max_angle_final=float(trace[-1]) if trace else None,
                          max_angle_trace=[float(v) for v in trace])


def jade(p, max_sweeps=600, threshold=None, use_gpu=True, schedule_seed=None):
    """Whitening, unmixing and sources, matching picard's return convention.

    `threshold` defaults to Cardoso's 1/sqrt(n_obs)/100 statistical floor:
    below it a rotation is not distinguishable from cumulant sampling noise.
    """
    whitening, centred = whiten(p)
    m, n_obs = centred.shape
    if threshold is None:
        threshold = 1.0 / np.sqrt(n_obs) / 100.0
    xp, on_gpu = _array_module(use_gpu)

    start = time.time()
    z = xp.asarray(whitening @ centred)
    stack = cumulant_matrices(z, xp)
    if on_gpu:
        xp.cuda.Stream.null.synchronize()
    cumulant_seconds = time.time() - start

    start = time.time()
    rotation, diagnostics = joint_diagonalise(
        stack, m, threshold, max_sweeps, xp, schedule_seed)
    if on_gpu:
        xp.cuda.Stream.null.synchronize()
    jacobi_seconds = time.time() - start

    del stack
    unmixing = xp.asnumpy(rotation).T if on_gpu else np.asarray(rotation).T
    sources = unmixing @ whitening @ centred
    diagnostics.update(device="gpu" if on_gpu else "cpu",
                       schedule_seed=schedule_seed,
                       n_observations=int(n_obs), n_components=int(m),
                       n_cumulant_matrices=int(m * (m + 1) // 2),
                       cumulant_seconds=round(cumulant_seconds, 2),
                       jacobi_seconds=round(jacobi_seconds, 2))
    if on_gpu:
        xp.get_default_memory_pool().free_all_blocks()
    return whitening, unmixing, sources, diagnostics
