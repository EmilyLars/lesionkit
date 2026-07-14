"""
lesionkit.overlap — voxelwise lesion overlap maps.

The overlap map is the fundamental descriptive of a lesion cohort: at each
voxel, how many subjects have a lesion there. This module produces the map,
computes summary statistics, and optionally splits the cohort by a grouping
variable (e.g., young vs old, injury type).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from lesionkit.io import load_lesion_arrays, validate_images


@dataclass
class OverlapResult:
    """Result of computing a cohort lesion overlap map.

    Attributes
    ----------
    counts : np.ndarray
        3D array of subject counts per voxel.
    n_subjects : int
        Total subjects in the cohort.
    affine : np.ndarray
        Affine of the input images (preserved for saving).
    output_path : Path or None
        Where the counts image was saved (if `output=` was passed).
    """

    counts: np.ndarray
    n_subjects: int
    affine: np.ndarray
    output_path: Path | None = None

    @property
    def max_overlap(self) -> int:
        """Maximum count across all voxels."""
        return int(self.counts.max())

    @property
    def n_voxels_any_lesion(self) -> int:
        """Number of voxels with at least one subject."""
        return int((self.counts > 0).sum())

    def n_voxels_at_least(self, k: int) -> int:
        """Number of voxels with at least k subjects."""
        return int((self.counts >= k).sum())

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            "Cohort lesion overlap map",
            f"  Subjects:                 {self.n_subjects}",
            f"  Max overlap (any voxel):  {self.max_overlap} subjects",
            f"  Voxels with any lesion:   {self.n_voxels_any_lesion:,}",
            f"  Voxels with >= 5:         {self.n_voxels_at_least(5):,}",
            f"  Voxels with >= 10:        {self.n_voxels_at_least(10):,}",
        ]
        if self.output_path is not None:
            lines.append(f"  Written to:               {self.output_path}")
        return "\n".join(lines)


def overlap_map(
    lesion_files: Sequence[str | Path],
    *,
    output: str | Path | None = None,
    validate: bool = True,
) -> OverlapResult:
    """Compute a voxelwise lesion overlap map for a cohort.

    All lesion masks must be in the same template space (same shape,
    same affine). If ``validate=True`` (default), this is checked first
    and a clear error is raised on mismatch.

    Parameters
    ----------
    lesion_files : sequence of paths
        Binary lesion mask NIfTI files.
    output : str or Path, optional
        If provided, save the overlap map here as a NIfTI file.
    validate : bool
        Run shape/affine validation before loading. Default True.

    Returns
    -------
    OverlapResult

    Raises
    ------
    ValueError
        If validation fails and any files have mismatched shape or affine.
    """
    files = [Path(f) for f in lesion_files]
    if not files:
        raise ValueError("No lesion files provided.")

    if validate:
        report = validate_images(files)
        if not report.ok:
            raise ValueError(
                "Cannot compute overlap map — input files failed validation:\n" + report.summary()
            )

    # Load all lesions into a 4D stack. For memory-conscious users with
    # thousands of subjects, this could be replaced with a streaming sum,
    # but for cohorts up to a few thousand at typical MNI resolution, the
    # stack fits comfortably in RAM.
    stack = load_lesion_arrays(files, binarize=True)
    counts = stack.sum(axis=-1).astype(np.int32)

    # Grab affine from the first file for saving
    affine = nib.load(str(files[0])).affine

    output_path = None
    if output is not None:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img = nib.Nifti1Image(counts.astype(np.int16), affine)
        nib.save(img, str(output_path))

    return OverlapResult(
        counts=counts,
        n_subjects=len(files),
        affine=affine,
        output_path=output_path,
    )


def overlap_by_group(
    lesion_files: Sequence[str | Path],
    groups: Sequence,
    *,
    output_dir: str | Path | None = None,
    validate: bool = True,
) -> dict:
    """Compute separate overlap maps per group.

    Parameters
    ----------
    lesion_files : sequence of paths
        Lesion mask files.
    groups : sequence
        Group label per subject (same length as `lesion_files`). Can be
        strings, ints, or anything hashable.
    output_dir : str or Path, optional
        If provided, saves one NIfTI per group as `overlap_<group>.nii.gz`.
    validate : bool
        Run shape/affine validation before loading.

    Returns
    -------
    dict[group_label, OverlapResult]
    """
    if len(groups) != len(lesion_files):
        raise ValueError(f"Length mismatch: {len(lesion_files)} files, {len(groups)} group labels.")

    groups_arr = np.asarray(groups)
    unique = np.unique(groups_arr)

    results = {}
    for group in unique:
        idx = np.where(groups_arr == group)[0]
        group_files = [lesion_files[i] for i in idx]
        out = None
        if output_dir is not None:
            out = Path(output_dir) / f"overlap_{group}.nii.gz"
        results[group] = overlap_map(
            group_files,
            output=out,
            validate=validate,
        )
    return results
