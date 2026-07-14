"""
lesionkit — group-level analyses for brain lesion data.

Public API
----------

Modules exposed at the top level:

    lesionkit.io          Subject-list loading, NIfTI validation
    lesionkit.overlap     Voxelwise lesion overlap maps
    lesionkit.volumes     Lesion volume computation and regression
    lesionkit.viz         Visualization helpers
    lesionkit.stats       Shared statistical helpers

Modules that require optional dependencies:

    lesionkit.vlsm        Voxelwise lesion-symptom mapping (needs PALM)
    lesionkit.tbm         Tensor-based morphometry (needs PALM)
    lesionkit.harmonize   ComBat harmonization (needs neurocombat-sklearn)

Usage
-----

Most users will interact with lesionkit through the module functions:

    >>> import lesionkit as lk
    >>> overlap = lk.overlap.overlap_map(lesion_files, output="cohort.nii.gz")
    >>> result = lk.volumes.volume_regression(df, outcome="score", ...)

See the README and the notebooks under `examples/` for worked examples.
"""

from __future__ import annotations

__version__ = "0.1.0"

# Re-export the always-available submodules so `lesionkit.overlap.*` works
# without users having to do `from lesionkit import overlap`.
from lesionkit import io, overlap, stats, viz, volumes

__all__ = [
    "__version__",
    "io",
    "overlap",
    "stats",
    "viz",
    "volumes",
]
