"""
tests/synth.py — synthetic lesion cohort generator for the test suite.

Produces small (30-mm shaped, 20-40 subjects) but structurally realistic
lesion cohorts. Not fMRI-realistic — the point is to exercise the code paths
in lesionkit, not to test statistical properties.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def make_synthetic_cohort(
    root: Path,
    n_subjects: int = 30,
    shape: tuple[int, int, int] = (30, 40, 30),
    seed: int = 42,
    outcome_true_effect: float | None = -0.4,
) -> pd.DataFrame:
    """Build a small synthetic lesion cohort under ``root``.

    Writes ``root/sub-XX_Lesion.nii.gz`` for each subject and returns a
    DataFrame with columns:
        subject_id, lesion_file, age, sex, outcome

    Lesions are small ellipsoidal blobs at randomized (but constrained)
    locations. About half of subjects have a lesion in the "eloquent"
    region (centered off-axis), and the outcome is generated to correlate
    with (a) log lesion volume with effect ``outcome_true_effect``, and
    (b) age (small positive effect).
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    affine = np.eye(4)
    affine[0, 0] = 2.0  # 2mm isotropic
    affine[1, 1] = 2.0
    affine[2, 2] = 2.0

    subjects = []
    for i in range(n_subjects):
        sub = f"sub-{i:03d}"

        # Random lesion parameters
        cx = rng.integers(shape[0] // 4, 3 * shape[0] // 4)
        cy = rng.integers(shape[1] // 4, 3 * shape[1] // 4)
        cz = rng.integers(shape[2] // 4, 3 * shape[2] // 4)
        # Bias toward "eloquent" location for half the subjects
        if i % 2 == 0:
            cx = shape[0] // 2 + rng.integers(-2, 3)
            cy = shape[1] // 2 + rng.integers(-2, 3)
        rx = rng.integers(2, 6)
        ry = rng.integers(2, 6)
        rz = rng.integers(2, 6)

        zz, yy, xx = np.mgrid[: shape[2], : shape[1], : shape[0]]
        ellipsoid = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 + ((zz - cz) / rz) ** 2
        lesion = (ellipsoid < 1).astype(np.uint8).transpose(2, 1, 0)

        path = root / f"{sub}_Lesion.nii.gz"
        nib.save(nib.Nifti1Image(lesion, affine), str(path))

        # Covariates
        age = int(rng.integers(6, 22))
        sex = rng.choice(["M", "F"])

        # Volume in mm³ (2mm iso voxels -> 8 mm³ each)
        volume_mm3 = int(lesion.sum()) * 8.0

        # Outcome: linear function of log volume + age + noise
        log_v = np.log(volume_mm3 + 1.0)
        base = 0.0
        effect_v = outcome_true_effect * (log_v - 4.0) if outcome_true_effect else 0.0
        effect_age = 0.03 * (age - 14)
        noise = rng.normal(0, 0.5)
        outcome = 10.0 + base + effect_v + effect_age + noise

        subjects.append(
            {
                "subject_id": sub,
                "lesion_file": str(path),
                "age": age,
                "sex": sex,
                "outcome": outcome,
                "lesion_volume_mm3": volume_mm3,
            }
        )

    df = pd.DataFrame(subjects)
    df.to_csv(root / "subjects.csv", index=False)
    return df
