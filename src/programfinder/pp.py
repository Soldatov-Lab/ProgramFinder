"""Preprocessing: the residual null model of an AnnData count matrix.

``pp.residual_null`` fits the feature-wise null once and records its
parameters on the AnnData, so the matrix-free residual operator can be rebuilt
deterministically by ``pp.residual_operator`` (or by ``tl.pca``) without a
second fit and without ever storing a dense cells x features matrix.

Where things land (default ``key="pf_residual"``):

- ``adata.uns[key]``: model, depth binning, block size, layer, depth source,
  residual clip and the number of clipped entries;
- ``adata.var[f"{key}_baseline"]`` / ``adata.var[f"{key}_dispersion"]`` (NB);
- ``adata.var[f"{key}_detection_rate"]`` (Bernoulli);
- ``adata.obs[f"{key}_depth"]``: the per-cell size factor (NB) or depth
  (Bernoulli) the null was fitted with.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ._backend import resolve_device
from ._residual import RESIDUALS, BernoulliResidualOperator, NBResidualOperator

__all__ = ["residual_null", "residual_operator", "feature_coordinates", "MODELS", "RESIDUALS"]


def feature_coordinates(adata, *, chrom_key=None, start_key=None, end_key=None, copy=False):
    """Record each feature's genomic coordinates in ``var``.

    Reads existing ``var`` columns when the keys are given, otherwise parses
    ``var_names`` of the form ``chr1:1000-1500``. Writes ``var["pf_chrom"]``,
    ``var["pf_start"]``, ``var["pf_end"]`` and ``var["pf_mid"]`` (bp), which
    every chromosome-scale tool reads.
    """
    from ._genome import parse_feature_names

    adata = adata.copy() if copy else adata
    if chrom_key is None and start_key is None and end_key is None:
        chrom, start, end = parse_feature_names(adata.var_names)
    else:
        if None in (chrom_key, start_key, end_key):
            raise ValueError("pass chrom_key, start_key and end_key together")
        chrom = np.asarray(adata.var[chrom_key]).astype(str)
        start = np.asarray(adata.var[start_key], np.int64)
        end = np.asarray(adata.var[end_key], np.int64)
    adata.var["pf_chrom"] = chrom
    adata.var["pf_start"] = start
    adata.var["pf_end"] = end
    adata.var["pf_mid"] = (start + end) // 2
    return adata if copy else None

MODELS = ("nb", "bernoulli")


def _counts(adata, layer):
    X = adata.layers[layer] if layer is not None else adata.X
    if X is None:
        raise ValueError("adata has no matrix at the requested layer")
    if not sparse.issparse(X):
        X = sparse.csr_matrix(np.asarray(X))
    return X


def _depth(adata, depth_key, counts, model):
    if depth_key is None:
        if model == "bernoulli":
            raise ValueError(
                "the Bernoulli null needs the genome-wide per-cell depth (e.g. fragment "
                "count) from adata.obs; pass depth_key=. Row sums of a filtered peak "
                "matrix are not the depth of the modality.")
        depth = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    else:
        depth = np.asarray(adata.obs[depth_key], np.float64)
    if depth.shape != (adata.n_obs,):
        raise ValueError("depth must have one value per cell")
    return depth


def residual_null(adata, *, model="nb", residual="pearson", dispersion=None,
                  layer=None, depth_key=None, depth_bins=256, block_size=512,
                  clip=None, device="auto", key="pf_residual", copy=False):
    """Fit and record the feature-wise null of the count matrix.

    Parameters
    ----------
    adata : AnnData with raw counts in ``.X`` or ``.layers[layer]``
    model : ``"nb"`` (UMI counts) or ``"bernoulli"`` (detections, e.g. ATAC)
    residual : ``"pearson"`` (default) or ``"deviance"``
    dispersion : NB overdispersion ``phi`` (only for ``model="nb"``).
        ``None`` uses per-feature method-of-moments (``"mom"``) for Pearson
        residuals and fixed ``0.01`` (``theta = 100``) for deviance residuals
        so program variance is not absorbed into ``phi``. Pass ``0.0`` for
        exact Poisson deviance, a positive float for fixed-dispersion NB, or
        ``"mom"`` for per-feature method-of-moments.
    layer : layer holding the counts; ``None`` uses ``.X``
    depth_key : ``adata.obs`` column with the per-cell depth. For NB the
        default is the row sum, turned into a size factor. For Bernoulli it is
        required and must be the depth of the whole modality.
    depth_bins : number of equal-count depth bins for the binned null, or
        ``None`` for the exact blockwise evaluation (no PCA possible then)
    block_size : features densified per block on the compute device
    clip : bound on the residual, ``Z -> clip(Z, -clip, clip)``, ``"auto"``, or
        ``None``. ``"auto"`` uses ``clip(sqrt(n_cells / 12), 10, 50)`` to damp
        rare-gene single-cell bursts while preserving populations of >= ~12
        cells. It changes the residual, not the null: the null parameters
        are fitted on the raw counts either way. Recorded with the null so
        ``residual_operator`` (and ``tl.pca``) rebuild the clipped operator.
        With depth bins only observed entries may exceed the bound; a null
        whose zero-observation residual reaches it is refused.
    device : ``"auto"``, ``"cpu"`` or ``"gpu"``
    key : name under which the null is recorded
    copy : return a modified copy instead of editing in place

    Returns the AnnData when ``copy=True``, else ``None``.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if residual not in RESIDUALS:
        raise ValueError(f"residual must be one of {RESIDUALS}, got {residual!r}")
    if model == "bernoulli" and dispersion is not None:
        raise ValueError("dispersion applies only to model='nb'")
    adata = adata.copy() if copy else adata
    device = resolve_device(device)
    counts = _counts(adata, layer)
    depth = _depth(adata, depth_key, counts, model)
    if model == "nb":
        size_factors = depth / depth.mean()
        operator = NBResidualOperator(
            counts, size_factors=size_factors, depth_bins=depth_bins,
            block_size=block_size, device=device, clip=clip,
            residual=residual, dispersion=dispersion,
        )
        adata.var[f"{key}_baseline"] = operator.baseline
        adata.var[f"{key}_dispersion"] = operator.dispersion
        adata.obs[f"{key}_depth"] = size_factors
    else:
        operator = BernoulliResidualOperator(
            counts, depths=depth, depth_bins=depth_bins,
            block_size=block_size, device=device, clip=clip,
            residual=residual,
        )
        adata.var[f"{key}_detection_rate"] = operator.detection_rate
        adata.obs[f"{key}_depth"] = depth
    adata.uns[key] = {
        "model": model,
        "residual": operator.residual,
        "layer": layer,
        "depth_key": depth_key,
        "depth_bins": depth_bins,
        "block_size": int(block_size),
        "clip": operator.clip,
        # None in the exact blockwise mode, where clipping is not counted
        "n_clipped": None if operator.n_clipped is None else int(operator.n_clipped),
        "n_cells": int(adata.n_obs),
        "n_features": int(adata.n_vars),
        "effect_link": operator.effect_link,
    }
    return adata if copy else None


_RECORDED = object()


def residual_operator(adata, *, key="pf_residual", device="auto",
                      clip=_RECORDED, residual=_RECORDED):
    """Rebuild the matrix-free residual operator recorded by ``residual_null``.

    The null parameters, residual type, and clip are read back from ``.var``,
    ``.obs`` and ``.uns``, so the operator is identical to the one fitted, on
    whichever device is asked for.

    ``clip`` and ``residual`` override the recorded settings without refitting
    the null. ``tl.pca`` always uses the recorded values.
    """
    if key not in adata.uns:
        raise KeyError(f"adata.uns[{key!r}] not found; run pp.residual_null first")
    spec = adata.uns[key]
    if (int(spec["n_cells"]), int(spec["n_features"])) != adata.shape:
        raise ValueError(
            f"the null was fitted on {spec['n_cells']} x {spec['n_features']} but adata is "
            f"{adata.n_obs} x {adata.n_vars}; refit with pp.residual_null after subsetting")
    device = resolve_device(device)
    counts = _counts(adata, spec["layer"])
    depth = np.asarray(adata.obs[f"{key}_depth"], np.float64)
    depth_bins = spec["depth_bins"]
    depth_bins = None if depth_bins is None else int(depth_bins)
    if clip is _RECORDED:
        clip = spec.get("clip")   # absent from nulls recorded before the clip existed
    if residual is _RECORDED:
        residual = spec.get("residual", "pearson")
    if spec["model"] == "nb":
        return NBResidualOperator(
            counts, size_factors=depth, depth_bins=depth_bins,
            block_size=int(spec["block_size"]), device=device, clip=clip,
            residual=residual,
            baseline=np.asarray(adata.var[f"{key}_baseline"], np.float64),
            dispersion=np.asarray(adata.var[f"{key}_dispersion"], np.float64))
    return BernoulliResidualOperator(
        counts, depths=depth, depth_bins=depth_bins,
        block_size=int(spec["block_size"]), device=device, clip=clip,
        residual=residual,
        detection_rate=np.asarray(adata.var[f"{key}_detection_rate"], np.float64))
