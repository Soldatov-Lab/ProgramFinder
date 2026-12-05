# Development

Clone `ProgramFinder` beside `cuglm` (referenced as a `uv` editable path source
at `../cuglm`), then install the development and test extras:

```bash
uv sync --extra gpu --extra io --extra plot --extra test
pytest
```

On CPU-only machines, drop `--extra gpu`: the CPU tests run without CUDA, and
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

To re-execute the PBMC3k tutorial notebook before rebuilding the site, run it
in an environment with `scanpy`, `programfinder`, `cuglm`, and `matplotlib`.

## License

ProgramFinder is released under the MIT license.
