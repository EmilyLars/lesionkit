"""Tests for lesionkit.viz — smoke tests only, no image comparisons."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402

from lesionkit.overlap import overlap_map
from lesionkit.viz import plot_overlap_map, plot_volume_regression


class TestPlotOverlapMap:
    def test_returns_figure(self, cohort_df):
        files = cohort_df["lesion_file"].tolist()
        result = overlap_map(files)
        fig = plot_overlap_map(result.counts)
        assert fig is not None

    def test_saves_png(self, cohort_df, tmp_path):
        files = cohort_df["lesion_file"].tolist()
        result = overlap_map(files)
        out = tmp_path / "overlap.png"
        plot_overlap_map(result.counts, output=out)
        assert out.exists()
        assert out.stat().st_size > 1000


class TestPlotVolumeRegression:
    def test_returns_figure(self, cohort_df):
        fig = plot_volume_regression(
            cohort_df,
            outcome="outcome",
            volume_column="lesion_volume_mm3",
        )
        assert fig is not None
