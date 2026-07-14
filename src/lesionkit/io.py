"""
lesionkit.io — subject list loading and NIfTI validation.

This module handles the boring but load-bearing bits: reading subject tables,
resolving lesion file paths, validating that images have compatible shapes
and affines, and reporting problems in a way that helps the user fix them
before running a long analysis.

Everything else in lesionkit assumes inputs have been through the checks
here.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

# =============================================================================
# Data classes
# =============================================================================


@dataclass
class ImageValidationReport:
    """Result of validating a set of NIfTI images for shape/affine consistency.

    Attributes
    ----------
    n_files : int
        Number of files inspected.
    reference_shape : tuple[int, ...]
        Voxel shape of the first file (the reference).
    reference_affine : np.ndarray
        Affine of the first file.
    shape_mismatches : list[str]
        Paths of files whose shape differed from the reference.
    affine_mismatches : list[str]
        Paths of files whose affine differed from the reference beyond tolerance.
    missing : list[str]
        Paths that did not exist on disk.
    unreadable : list[tuple[str, str]]
        (path, error_message) for files that existed but could not be loaded.
    """

    n_files: int
    reference_shape: tuple[int, ...]
    reference_affine: np.ndarray
    shape_mismatches: list[str] = field(default_factory=list)
    affine_mismatches: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unreadable: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True iff all files loaded and matched the reference."""
        return not (
            self.shape_mismatches or self.affine_mismatches or self.missing or self.unreadable
        )

    def summary(self) -> str:
        """Human-readable summary suitable for printing."""
        lines = [f"Validated {self.n_files} NIfTI files."]
        lines.append(f"  Reference shape:  {self.reference_shape}")
        if self.ok:
            lines.append("  All files match reference shape and affine.")
        else:
            if self.missing:
                lines.append(f"  Missing files:    {len(self.missing)}")
                for p in self.missing[:5]:
                    lines.append(f"    - {p}")
                if len(self.missing) > 5:
                    lines.append(f"    ... and {len(self.missing) - 5} more")
            if self.unreadable:
                lines.append(f"  Unreadable files: {len(self.unreadable)}")
                for p, err in self.unreadable[:5]:
                    lines.append(f"    - {p}: {err}")
            if self.shape_mismatches:
                lines.append(f"  Shape mismatches: {len(self.shape_mismatches)}")
                for p in self.shape_mismatches[:5]:
                    lines.append(f"    - {p}")
            if self.affine_mismatches:
                lines.append(f"  Affine mismatches: {len(self.affine_mismatches)}")
                for p in self.affine_mismatches[:5]:
                    lines.append(f"    - {p}")
        return "\n".join(lines)


# =============================================================================
# Subject list loading
# =============================================================================


def load_subjects(
    path: str | Path,
    *,
    id_column: str | None = None,
    lesion_column: str | None = None,
) -> pd.DataFrame:
    """Load a subject table from CSV or Excel.

    The table must contain, at minimum, a subject identifier column and a
    column giving the path to each subject's lesion mask. Other columns
    (covariates, outcomes) are passed through unchanged.

    Parameters
    ----------
    path : str or Path
        Path to a .csv, .tsv, or .xlsx file.
    id_column : str, optional
        Name of the subject-ID column. If None, tries ``subject_id``,
        ``subject``, ``id``, ``sub``.
    lesion_column : str, optional
        Name of the column containing lesion-file paths. If None, tries
        ``lesion_file``, ``lesion``, ``Lesion``.

    Returns
    -------
    pd.DataFrame
        The subject table with a validated index (subject IDs).

    Raises
    ------
    ValueError
        If the required columns cannot be located.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Subject table not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".tsv":
        df = pd.read_csv(path, sep="\t")
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        raise ValueError(
            f"Unsupported file extension {suffix!r}. Supported: .csv, .tsv, .xlsx, .xls"
        )

    # Locate the ID column
    id_col_candidates = ["subject_id", "subject", "id", "sub"]
    if id_column is None:
        for candidate in id_col_candidates:
            if candidate in df.columns:
                id_column = candidate
                break
    if id_column is None or id_column not in df.columns:
        raise ValueError(
            f"Could not find subject-ID column. Tried {id_col_candidates}. "
            f"Available columns: {list(df.columns)}. "
            "Pass `id_column=` explicitly."
        )

    # Locate the lesion column
    lesion_col_candidates = ["lesion_file", "lesion", "Lesion", "lesion_path"]
    if lesion_column is None:
        for candidate in lesion_col_candidates:
            if candidate in df.columns:
                lesion_column = candidate
                break
    if lesion_column is None or lesion_column not in df.columns:
        # Not strictly required for all analyses — some (e.g., volume regressions
        # on already-computed volumes) don't need the file. Warn but don't fail.
        warnings.warn(
            f"No lesion-file column located. Tried {lesion_col_candidates}. "
            "Analyses that require loading lesion masks will fail.",
            stacklevel=2,
        )
    else:
        # Rename to a canonical name so downstream code is simple
        df = df.rename(columns={lesion_column: "lesion_file"})

    # Rename ID to canonical name too
    if id_column != "subject_id":
        df = df.rename(columns={id_column: "subject_id"})

    # Basic sanity: no duplicate subject IDs
    dupes = df["subject_id"][df["subject_id"].duplicated()].tolist()
    if dupes:
        raise ValueError(f"Duplicate subject IDs in table: {dupes}")

    return df


# =============================================================================
# NIfTI validation
# =============================================================================


def validate_images(
    files: Iterable[str | Path],
    *,
    reference: str | Path | None = None,
    affine_tol: float = 1e-4,
) -> ImageValidationReport:
    """Check that a set of NIfTI images have compatible shape and affine.

    A lot of surprising VLSM/TBM behavior comes down to subjects being in
    slightly different template spaces because their registration went to
    a differently-resampled template, or because they were resampled with
    different interpolation, or because one file has an extra singleton
    dimension. This function catches those cases up front.

    Parameters
    ----------
    files : iterable of str or Path
        Paths to NIfTI files. Missing files are reported, not raised.
    reference : str or Path, optional
        Which file to compare all others against. If None, uses the first
        file in ``files``.
    affine_tol : float
        Maximum element-wise absolute difference allowed between affines
        before declaring a mismatch. Default 1e-4 is loose enough to allow
        floating-point noise but tight enough to catch different templates.

    Returns
    -------
    ImageValidationReport
    """
    files = [Path(f) for f in files]
    if not files:
        raise ValueError("Empty file list passed to validate_images.")

    if reference is None:
        # Use the first file that actually exists as the reference
        reference_path = next((f for f in files if f.exists()), None)
        if reference_path is None:
            # All missing — return an empty report with all files listed
            return ImageValidationReport(
                n_files=len(files),
                reference_shape=(),
                reference_affine=np.eye(4),
                missing=[str(f) for f in files],
            )
    else:
        reference_path = Path(reference)
        if not reference_path.exists():
            raise FileNotFoundError(f"Reference image not found: {reference_path}")

    ref_img = nib.load(str(reference_path))
    ref_shape = tuple(int(d) for d in ref_img.shape[:3])  # ignore trailing dims
    ref_affine = ref_img.affine

    report = ImageValidationReport(
        n_files=len(files),
        reference_shape=ref_shape,
        reference_affine=ref_affine,
    )

    for f in files:
        if not f.exists():
            report.missing.append(str(f))
            continue

        try:
            img = nib.load(str(f))
        except Exception as e:
            report.unreadable.append((str(f), str(e)))
            continue

        img_shape = tuple(int(d) for d in img.shape[:3])
        if img_shape != ref_shape:
            report.shape_mismatches.append(str(f))
            continue

        if not np.allclose(img.affine, ref_affine, atol=affine_tol):
            report.affine_mismatches.append(str(f))
            continue

    return report


# =============================================================================
# Convenience: bulk-load lesion arrays
# =============================================================================


def load_lesion_arrays(
    files: Sequence[str | Path],
    *,
    binarize: bool = True,
    threshold: float = 0.5,
) -> np.ndarray:
    """Load a set of lesion masks into a 4D stack (X, Y, Z, N_subjects).

    All files must have the same shape (validate with `validate_images`
    first). Binary masks are the expected input; the ``binarize`` argument
    is a safety net for masks that ended up as float32 after resampling
    with linear interpolation.

    Parameters
    ----------
    files : sequence of str or Path
        Lesion mask files.
    binarize : bool
        If True (default), threshold and cast to uint8. If your inputs are
        probabilistic (e.g. tract-density maps), pass ``binarize=False``.
    threshold : float
        Threshold used when binarizing. Default 0.5.

    Returns
    -------
    stack : np.ndarray
        4D array with shape (X, Y, Z, N_subjects). Dtype uint8 if binarized,
        else float32.
    """
    if len(files) == 0:
        raise ValueError("No files provided.")

    first = nib.load(str(files[0])).get_fdata()
    stack = np.zeros((*first.shape, len(files)), dtype=(np.uint8 if binarize else np.float32))

    for i, f in enumerate(files):
        arr = nib.load(str(f)).get_fdata()
        if binarize:
            stack[..., i] = (arr > threshold).astype(np.uint8)
        else:
            stack[..., i] = arr.astype(np.float32)

    return stack
