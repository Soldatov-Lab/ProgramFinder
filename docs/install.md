# Installation

ProgramFinder needs Python 3.11 or newer. It runs on CPU out of the box and
accelerates matrix-free residual PCA, JADE gICA, and feature-split GLM screening
on an NVIDIA GPU (CUDA 12) when CuPy is installed.

## CPU

```bash
pip install -e ".[io,plot,test]"
```

## NVIDIA GPU (CUDA 12)

Install the `gpu` extra (CuPy for CUDA 12) alongside
[cuglm](https://github.com/LouisFaure/cuglm) for GPU-accelerated joint Negative
Binomial and Bernoulli GLMs used in {func}`~programfinder.tl.rank_screen` and
{func}`~programfinder.tl.feature_split_glm`:

```bash
pip install -e ".[gpu,io,plot,test]"
```

With `uv` (assuming `cuglm` is checked out beside `ProgramFinder` as `../cuglm`):

```bash
uv sync --extra gpu --extra io --extra plot --extra test
```

## Optional extras

| Extra | Packages | Used for |
|---|---|---|
| `gpu` | `cupy-cuda12x` | GPU matrix-free PCA, JADE gICA, genomic autocorrelation |
| `io` | `h5py` | Streaming subsets from large `.h5ad` files ({func}`~programfinder.io.read_h5ad_rows`) |
| `picard` | `python-picard` | Picard tanh-contrast gICA (`contrast="picard"`) |
| `plot` | `matplotlib` | Rank-screening and chromosome-scale figures ({mod}`programfinder.pl`) |
| `test` | `pytest` | Running the unit and GPU parity test suite |
