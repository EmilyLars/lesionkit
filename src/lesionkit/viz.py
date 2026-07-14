"""
lesionkit.viz — visualization helpers.

Simple matplotlib-based figures for the analyses this package produces.
Intentionally lightweight — the goal is publication-adequate defaults for
quick inspection, not production figures. For final publication figures,
users typically re-plot with their own styling.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

# matplotlib is imported lazily inside functions so that `import lesionkit`
# still works on machines without display libraries.


def plot_overlap_map(
    counts: np.ndarray,
    *,
    output: str | Path | None = None,
    slice_indices: Sequence[int] | None = None,
    orientation: str = "axial",
    cmap: str = "hot",
    max_count: int | None = None,
    title: str | None = None,
):
    """Render a 3x3 mosaic of an overlap-count volume.

    Parameters
    ----------
    counts : np.ndarray
        3D array of voxelwise counts (from `lesionkit.overlap.overlap_map`).
    output : str or Path, optional
        Save the figure here (PNG). If None, returns the Figure object.
    slice_indices : sequence of int, optional
        Three slice indices along the chosen axis. If None, chosen automatically
        as 35%, 50%, 65% of the axis length.
    orientation : str
        One of "axial", "coronal", "sagittal". Default "axial".
    cmap : str
        Matplotlib colormap. Default "hot".
    max_count : int, optional
        Upper bound of the colorbar. If None, uses the max in the data.
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    axis_map = {"sagittal": 0, "coronal": 1, "axial": 2}
    if orientation not in axis_map:
        raise ValueError(f"orientation must be one of {list(axis_map)}, got {orientation!r}")
    axis = axis_map[orientation]

    dim = counts.shape[axis]
    if slice_indices is None:
        slice_indices = [int(dim * f) for f in (0.35, 0.50, 0.65)]

    vmax = max_count if max_count is not None else max(1, int(counts.max()))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor="black")
    for ax, idx in zip(axes, slice_indices):
        if axis == 0:
            sl = counts[idx, :, :]
        elif axis == 1:
            sl = counts[:, idx, :]
        else:
            sl = counts[:, :, idx]
        sl = np.rot90(sl)
        # Mask zeros so background is black
        masked = np.ma.masked_where(sl <= 0, sl)
        im = ax.imshow(
            masked, cmap=cmap, vmin=1, vmax=vmax, origin="lower", interpolation="nearest"
        )
        ax.set_axis_off()
        ax.set_facecolor("black")

    # Shared colorbar
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("Subjects", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    for label in cbar.ax.get_yticklabels():
        label.set_color("white")

    if title:
        fig.suptitle(title, color="white", y=0.98)

    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output), facecolor="black", dpi=120, bbox_inches="tight")

    return fig


def plot_volume_regression(
    df,
    *,
    volume_column: str = "lesion_volume_mm3",
    outcome: str,
    log_transform_volume: bool = True,
    output: str | Path | None = None,
    title: str | None = None,
):
    """Scatter plot of lesion volume vs. an outcome, with an OLS trend line.

    Parameters
    ----------
    df : pd.DataFrame
        Subject-level data.
    volume_column : str
        Column containing lesion volume in mm³.
    outcome : str
        Outcome column.
    log_transform_volume : bool
        Plot log volume on the x axis. Default True.
    output : str or Path, optional
        Save PNG here.
    title : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    work = df[[volume_column, outcome]].dropna()
    x = work[volume_column].to_numpy(dtype=np.float64)
    if log_transform_volume:
        x_plot = np.log(x + 1.0)
        xlabel = f"log({volume_column} + 1)"
    else:
        x_plot = x
        xlabel = volume_column
    y = work[outcome].to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x_plot, y, s=25, alpha=0.7)

    # OLS line
    if len(x_plot) >= 2:
        b, a = np.polyfit(x_plot, y, 1)
        xr = np.linspace(x_plot.min(), x_plot.max(), 100)
        ax.plot(xr, a + b * xr, color="red", linewidth=1.5)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(outcome)
    ax.set_title(title or f"{outcome} vs. lesion volume  (N = {len(work)})")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output), dpi=120, bbox_inches="tight")

    return fig
