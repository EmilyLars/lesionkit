"""
lesionkit.volumes — lesion volume computation and regression.

Lesion volume is the simplest possible lesion-outcome analysis: a single
scalar per subject, related to an outcome via ordinary least squares.
It's a baseline every VLSM paper needs to report, and it's a valuable
sensitivity check for VLSM results (Sperber & Karnath 2017 showed that
adding lesion volume as a covariate to VLSM can produce misleading
direction reversals when volume is highly correlated with lesion location).

This module:

1. Computes total lesion volume in mm³ from a lesion mask NIfTI, using
   the voxel dimensions from the image header (no manual mm-conversion).
2. Runs OLS regression of an outcome on lesion volume plus covariates,
   with optional log-transformation of volume (recommended — lesion
   volumes are usually right-skewed).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import statsmodels.api as sm

# =============================================================================
# Volume computation
# =============================================================================


def compute_volume(lesion_file: str | Path, threshold: float = 0.5) -> float:
    """Return total lesion volume in mm³ for one subject.

    Volume is computed as ``(number of voxels above threshold) × voxel volume``,
    where voxel volume is read from the NIfTI header (product of the diagonal
    of the affine, absolute value).

    Parameters
    ----------
    lesion_file : str or Path
        Path to a lesion mask NIfTI.
    threshold : float
        Voxels with value > threshold are counted. Default 0.5 (for probability
        maps that got nearest-neighbour resampled and might have some fractional
        values). For strictly binary masks, threshold has no effect.

    Returns
    -------
    volume_mm3 : float
    """
    img = nib.load(str(lesion_file))
    data = img.get_fdata()
    n_voxels = int((data > threshold).sum())
    voxel_dims = np.abs(np.diag(img.affine)[:3])
    voxel_volume_mm3 = float(np.prod(voxel_dims))
    return n_voxels * voxel_volume_mm3


def compute_volumes(
    lesion_files: Iterable[str | Path],
    threshold: float = 0.5,
) -> np.ndarray:
    """Return an array of lesion volumes (mm³) for a cohort.

    Parameters
    ----------
    lesion_files : iterable of str or Path
    threshold : float

    Returns
    -------
    volumes : np.ndarray of float, shape (N,)
    """
    return np.array(
        [compute_volume(f, threshold=threshold) for f in lesion_files],
        dtype=np.float64,
    )


# =============================================================================
# Regression
# =============================================================================


@dataclass
class VolumeRegressionResult:
    """Result of a lesion-volume regression.

    Attributes
    ----------
    outcome : str
        Name of the outcome variable.
    log_transformed : bool
        Whether lesion volume was log-transformed before regression.
    coefficients : pd.DataFrame
        Table of term, estimate, std_err, t, p_value, ci_lo, ci_hi.
    r_squared : float
    n_observations : int
    formula : str
        Human-readable description of the model.
    """

    outcome: str
    log_transformed: bool
    coefficients: pd.DataFrame
    r_squared: float
    n_observations: int
    formula: str

    def __repr__(self) -> str:
        lines = [
            f"VolumeRegressionResult: {self.outcome} ~ {self.formula}",
            f"  N = {self.n_observations}, R² = {self.r_squared:.3f}",
            "",
            self.coefficients.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        ]
        return "\n".join(lines)

    def volume_effect(self) -> dict:
        """Return just the lesion-volume term's coefficient, SE, t, and p."""
        vol_row = self.coefficients[self.coefficients["term"].str.contains("volume", case=False)]
        if vol_row.empty:
            return {}
        return vol_row.iloc[0].to_dict()


def volume_regression(
    df: pd.DataFrame,
    *,
    outcome: str,
    volume_column: str = "lesion_volume_mm3",
    covariates: Sequence[str] = (),
    log_transform_volume: bool = True,
    log_offset: float = 1.0,
    drop_missing: bool = True,
) -> VolumeRegressionResult:
    """OLS regression of an outcome on lesion volume plus covariates.

    The typical use is testing whether total lesion burden predicts a
    cognitive outcome, adjusting for age, sex, and time-since-injury.

    Parameters
    ----------
    df : pd.DataFrame
        Subject-level data. Must contain ``outcome``, ``volume_column``,
        and each name in ``covariates``.
    outcome : str
        Name of the outcome column.
    volume_column : str
        Name of the lesion-volume column. Default "lesion_volume_mm3", which
        matches the convention `df['lesion_volume_mm3'] = lk.volumes.compute_volumes(df['lesion_file'])`.
    covariates : sequence of str
        Names of covariate columns. May be empty.
    log_transform_volume : bool
        If True (default), regress on ``log(volume + log_offset)`` instead of
        raw volume. Lesion volumes are typically right-skewed and log-transform
        is standard in the literature.
    log_offset : float
        Constant added before log-transforming, to handle subjects with zero
        volume without producing -inf. Default 1.0 mm³.
    drop_missing : bool
        If True (default), drop rows with NaN in any modeled variable. If
        False, statsmodels will do its own handling (usually complete-case).

    Returns
    -------
    VolumeRegressionResult
    """
    required = [outcome, volume_column, *covariates]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in df: {missing_cols}")

    work = df[required].copy()
    if drop_missing:
        n_before = len(work)
        work = work.dropna()
        n_dropped = n_before - len(work)
        if n_dropped > 0:
            print(f"[volume_regression] Dropped {n_dropped} rows with missing data")

    if log_transform_volume:
        vol_term = f"log({volume_column} + {log_offset})"
        work[vol_term] = np.log(work[volume_column] + log_offset)
        predictors = [vol_term, *covariates]
    else:
        vol_term = volume_column
        predictors = [vol_term, *covariates]

    # Handle categorical covariates by one-hot encoding (drop-first to
    # avoid multicollinearity with the intercept). We detect both object
    # dtype and pandas CategoricalDtype robustly across pandas versions.
    X = work[predictors].copy()
    categorical = [
        c
        for c in X.columns
        if X[c].dtype == "object"
        or isinstance(X[c].dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(X[c])
    ]
    if categorical:
        X = pd.get_dummies(X, columns=categorical, drop_first=True, dtype=float)
    # statsmodels' OLS with a design matrix that is not all-float can produce
    # dtype: object columns that break the fit. Force numeric.
    X = X.astype(np.float64)
    X = sm.add_constant(X, has_constant="add")

    y = work[outcome].astype(np.float64).to_numpy()

    model = sm.OLS(y, X.to_numpy(), missing="raise")
    fit = model.fit()

    conf_int = fit.conf_int()
    coef_df = pd.DataFrame(
        {
            "term": ["(intercept)", *X.columns.tolist()[1:]],
            "estimate": fit.params,
            "std_err": fit.bse,
            "t": fit.tvalues,
            "p_value": fit.pvalues,
            "ci_lo": conf_int[:, 0],
            "ci_hi": conf_int[:, 1],
        }
    )

    formula = " + ".join(predictors)

    return VolumeRegressionResult(
        outcome=outcome,
        log_transformed=log_transform_volume,
        coefficients=coef_df,
        r_squared=float(fit.rsquared),
        n_observations=int(fit.nobs),
        formula=formula,
    )
