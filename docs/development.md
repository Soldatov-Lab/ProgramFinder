# Development

Clone `ProgramFinder` beside `cuglm` (referenced as a `uv` editable path source
at `../cuglm`), then install the development and test extras:

```bash
uv sync --extra rapids-cu12 --extra graph --extra io --extra plot --extra test
pytest
```

On CPU-only machines, drop `--extra rapids-cu12`: the CPU tests run without CUDA, and
GPU parity tests skip automatically when CuPy / CUDA is unavailable.

## Linting

```bash
ruff check src tests
```

## Building the documentation

The documentation builds without a GPU (pre-executed notebooks are rendered
with `myst-nb` in `nb_execution_mode = "off"` and GPU imports are mocked):

```bash
uv run --no-default-groups --only-group docs sphinx-build -W docs docs/_build/html
```

Intersphinx inventories are fetched live, with committed copies in `docs/_inv/`
as a fallback when a site is unreachable. Refresh them from time to time:

```bash
cd docs/_inv
curl -fsSLo python.inv https://docs.python.org/3/objects.inv
curl -fsSLo numpy.inv https://numpy.org/doc/stable/objects.inv
curl -fsSLo scipy.inv https://docs.scipy.org/doc/scipy/objects.inv
curl -fsSLo pandas.inv https://pandas.pydata.org/docs/objects.inv
curl -fsSLo anndata.inv https://anndata.scverse.org/en/stable/objects.inv
```

To re-execute the PBMC3k tutorial notebook before rebuilding the site, run it
in an environment with `scanpy`, `programfinder`, `cuglm`, and `matplotlib`.

## License

ProgramFinder is released under the MIT license.
