"""Tools: ``decomposition`` (pca, gica, gica_stability, gica_dependence),
``joint`` (joint_pca, mcv_weight_sweep, joint_rank_scan, rank_scan),
``screen`` (rank_screen, feature_split_glm) and ``genomic`` read-outs.

All submodules are re-exported here, so ``pf.tl.pca``, ``pf.tl.joint_pca``,
``pf.tl.rank_scan``, ``pf.tl.rank_screen`` and ``pf.tl.genomic_autocorr`` work directly.
"""

from . import decomposition, genomic, joint, screen
from .decomposition import gica, gica_dependence, gica_stability, pca
from .genomic import chromosome_effects, copy_number_routes, genome_profiles, genomic_autocorr
from .joint import joint_pca, joint_rank_scan, mcv_weight_sweep, rank_scan
from .screen import feature_split_glm, joint_rank_screen, rank_screen

__all__ = [
    "decomposition", "genomic", "joint", "screen",
    "pca", "gica", "gica_stability", "gica_dependence",
    "joint_pca", "mcv_weight_sweep", "joint_rank_scan", "joint_rank_screen", "rank_scan",
    "feature_split_glm", "rank_screen",
    "genomic_autocorr", "chromosome_effects", "copy_number_routes", "genome_profiles",
]
