# Installation

ProgramFinder needs Python 3.11 or newer. It runs on CPU out of the box—including
vectorized NumPy ForceAtlas2 for IC stability maps—and accelerates matrix-free
residual PCA, JADE gICA, IC map ForceAtlas2 (`cugraph`), and feature-split GLM
screening on an NVIDIA GPU (CUDA 12 or CUDA 13) when RAPIDS is installed.

## CPU

```bash
pip install -e ".[graph,io,plot,test]"
```

## NVIDIA GPU (RAPIDS CUDA 12 / CUDA 13)

Install the `rapids-cu12` (CUDA 12) or `rapids-cu13` (CUDA 13) extra alongside
[cuglm](https://github.com/LouisFaure/cuglm) for GPU-accelerated joint Negative
Binomial and Bernoulli GLMs used in {func}`~programfinder.tl.rank_screen` and
{func}`~programfinder.tl.feature_split_glm`:

```bash
pip install -e ".[rapids-cu12,graph,io,plot,test]"
# or for CUDA 13:
pip install -e ".[rapids-cu13,graph,io,plot,test]"
```

With `uv` (assuming `cuglm` is checked out beside `ProgramFinder` as `../cuglm`):

```bash
uv sync --extra rapids-cu12 --extra graph --extra io --extra plot --extra test
```

## Optional extras

| Extra | Packages | Used for |
|---|---|---|
| `rapids-cu12` / `rapids-cu13` | `cudf`, `cugraph`, `cupy-cuda{12,13}x[ctk]` | GPU matrix-free PCA, JADE gICA, `cugraph` ForceAtlas2, genomic autocorrelation |
| `graph` | `igraph`, `leidenalg` | Deterministic Leiden clustering for bootstrap IC stability maps ({func}`~programfinder.tl.gica_stability`) |
| `glm` | `cuglm` | GPU-accelerated joint NB & Binomial GLMs ({func}`~programfinder.tl.feature_split_glm`, {func}`~programfinder.tl.rank_screen`) |
| `io` | `h5py` | Streaming subsets from large `.h5ad` files ({func}`~programfinder.io.read_h5ad_rows`) |
| `picard` | `python-picard` | Picard tanh-contrast gICA (`contrast="picard"`) |
| `plot` | `matplotlib` | Rank-screening, pole diagnostic, IC stability map, and genomic figures ({mod}`programfinder.pl`) |
| `test` | `pytest` | Running the unit and GPU parity test suite |
