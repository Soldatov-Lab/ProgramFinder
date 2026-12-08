"""Sphinx configuration of the ProgramFinder documentation, after cubam/cubwa."""

import sys
from importlib import metadata
from pathlib import Path

# Read the Docs installs the docs group alone: the `glm` extra (cuglm) is a
# private git repo, and the API pages only need the sources.
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

project = "ProgramFinder"
author = "Louis Faure"
copyright = "2026, Louis Faure"
try:
    release = metadata.version("programfinder")
except metadata.PackageNotFoundError:
    release = "0.1.0.dev0"
version = release

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
    # The theme of the scanpy docs, and its autosummary templates for the API pages.
    "scverse_doc.theme",
    "scverse_doc.autodoc",
]
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "amsmath"]
myst_heading_anchors = 3
nb_execution_mode = "off"
nb_output_stderr = "remove"
exclude_patterns = ["_build", "**.ipynb_checkpoints"]

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_mock_imports = [
    "cudf",
    "cugraph",
    "cuglm",
    "cupy",
    "cupyx",
    "h5py",
    "igraph",
    "leidenalg",
    "picard",
]
autosummary_generate = True
napoleon_numpy_docstring = True
napoleon_google_docstring = False

# Each inventory is fetched from its site first, then from the copy committed in
# docs/_inv/ if the site is slow or down (docs.scipy.org often times out on RTD).
# With a working fallback Sphinx logs the failed fetch as info, not a warning, so
# fail_on_warning does not break the build. Refresh the copies as described in
# docs/development.md.
intersphinx_timeout = 10
_intersphinx_urls = {
    "python": "https://docs.python.org/3",
    "numpy": "https://numpy.org/doc/stable",
    "scipy": "https://docs.scipy.org/doc/scipy",
    "pandas": "https://pandas.pydata.org/docs",
    "anndata": "https://anndata.scverse.org/en/stable",
}
intersphinx_mapping = {
    name: (url, (None, f"_inv/{name}.inv")) for name, url in _intersphinx_urls.items()
}

source_repository = "https://github.com/LouisFaure/ProgramFinder"

html_theme = "scverse"
html_title = "ProgramFinder: Residual PCA & feature-space ICA cell-program discovery"
html_show_sphinx = False
html_theme_options = {
    # ProgramFinder is not an scverse package: drop the scverse menu, banner and footer.
    "show_ecosystem_dropdown": False,
    "announcement": "",
    "article_header_end": ["theme-switcher", "navbar-icon-links", "toggle-secondary-sidebar"],
    "footer_start": ["copyright"],
    # Amber, for the sepia of dark mode; custom.css keeps blue links on light
    # and pins the exact shades of both modes.
    "accent": "#e68c2c",
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "logo": {
        "image_light": "_static/logo_light.svg",
        "image_dark": "_static/logo_dark.svg",
        "alt_text": "ProgramFinder",
    },
}
templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["custom.css"]


def _drop_scverse_links(app):
    """Remove the scverse Discourse link that the theme adds to the header icons."""
    options = app.config.html_theme_options
    options["icon_links"] = [
        link for link in options.get("icon_links", []) if "scverse.org" not in link["url"]
    ]


def _merge_stream_outputs(app, doctree):
    """Join consecutive stdout/stderr chunks inside one notebook cell output."""
    from docutils import nodes

    def is_stream(node):
        return isinstance(node, nodes.literal_block) and (
            "stream" in node["classes"] or "stderr" in node["classes"]
        )

    for container in doctree.findall(nodes.container):
        if "cell_output" not in container["classes"]:
            continue
        children, run = [], []
        for child in [*container.children, None]:
            if child is not None and is_stream(child):
                run.append(child)
                continue
            if run:
                text = "".join(node.astext() for node in run)
                block = run[0]
                block["classes"] = ["stream" if c == "stderr" else c for c in block["classes"]]
                block.rawsource = text
                block.children = []
                block += nodes.Text(text)
                children.append(block)
                run = []
            if child is not None:
                children.append(child)
        container.children = []
        container.extend(children)


def setup(app):
    # After the theme's own builder-inited hook, which appends the scverse link.
    app.connect("builder-inited", _drop_scverse_links, priority=900)
    app.connect("doctree-read", _merge_stream_outputs)
