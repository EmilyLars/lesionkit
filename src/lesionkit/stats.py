"""
lesionkit.stats — shared statistical helpers.

Small utilities used by the analysis modules. Nothing here is analysis-specific;
if you find yourself writing a function that's specific to VLSM or TBM, it
belongs in that module, not here.
"""

from __future__ import annotations

import numpy as np


def fdr_bh(p_values: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, float]:
    """Benjamini-Hochberg FDR correction.

    Parameters
    ----------
    p_values : np.ndarray
        1D array of raw p-values.
    alpha : float
        Target false discovery rate. Default 0.05.

    Returns
    -------
    reject : np.ndarray
        Boolean array, True where the null is rejected at FDR alpha.
    threshold : float
        The largest p-value that survives correction, or 0.0 if none.
    """
    p = np.asarray(p_values, dtype=np.float64)
    n = p.size
    if n == 0:
        return np.zeros(0, dtype=bool), 0.0

    order = np.argsort(p)
    ranked = p[order]
    # BH threshold for each rank: (rank / n) * alpha
    thresholds = (np.arange(1, n + 1) / n) * alpha
    below = ranked <= thresholds
    if not below.any():
        reject = np.zeros(n, dtype=bool)
        return reject, 0.0

    # Largest rank at which p_(k) <= (k/n)*alpha
    k = np.max(np.where(below)[0])
    cutoff = ranked[k]
    reject_sorted = ranked <= cutoff
    reject = np.zeros(n, dtype=bool)
    reject[order] = reject_sorted
    return reject, float(cutoff)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d for two independent samples, pooled SD.

    Parameters
    ----------
    x, y : np.ndarray
        1D samples.

    Returns
    -------
    d : float
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nx, ny = x.size, y.size
    if nx < 2 or ny < 2:
        return float("nan")
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if pooled == 0:
        return float("nan")
    return float((mx - my) / pooled)


def zscore(x: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Z-score along an axis (or the whole array if axis is None).

    NaN-safe: uses nanmean and nanstd.
    """
    x = np.asarray(x, dtype=np.float64)
    mu = np.nanmean(x, axis=axis, keepdims=True)
    sd = np.nanstd(x, axis=axis, ddof=1, keepdims=True)
    sd = np.where(sd == 0, np.nan, sd)
    return (x - mu) / sd
