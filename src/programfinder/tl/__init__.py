"""Tools: ``decomposition`` (pca, gica, gica_stability, gica_dependence),
``screen`` (gica_screen, rank_screen) and ``genomic`` read-outs.

All submodules are re-exported here, so ``pf.tl.pca``, ``pf.tl.rank_screen``
and ``pf.tl.genomic_autocorr`` work directly.
"""

from . import decomposition, genomic, screen
from .decomposition import gica, gica_dependence, gica_stability, pca
from .genomic import chromosome_effects, copy_number_routes, genome_profiles, genomic_autocorr
from .screen import gica_screen, rank_screen

__all__ = [
    "decomposition", "genomic", "screen",
    "pca", "gica", "gica_stability", "gica_dependence",
    "gica_screen", "rank_screen",
    "genomic_autocorr", "chromosome_effects", "copy_number_routes", "genome_profiles",
]
