# Tools — `programfinder.tl`

Decomposition, rank screening, stability / subspace analysis, and
chromosome-scale dosage read-outs on `AnnData`.

## Decomposition & stability

```{eval-rst}
.. currentmodule:: programfinder.tl

.. autosummary::
   :toctree: generated
   :nosignatures:

   pca
   gica
   gica_stability
   gica_dependence
```

## Multi-modal joint PCA & selection

```{eval-rst}
.. currentmodule:: programfinder.tl

.. autosummary::
   :toctree: generated
   :nosignatures:

   joint_pca
   mcv_weight_sweep
   joint_rank_scan
   joint_rank_screen
```

## Rank screening & pole classification

```{eval-rst}
.. currentmodule:: programfinder.tl

.. autosummary::
   :toctree: generated
   :nosignatures:

   rank_scan
   rank_screen
   feature_split_glm
   classify_poles
```

## Genomic read-outs

```{eval-rst}
.. currentmodule:: programfinder.tl

.. autosummary::
   :toctree: generated
   :nosignatures:

   genomic_autocorr
   chromosome_effects
   copy_number_routes
   genome_profiles
```
