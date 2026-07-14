"""Tests for lesionkit.volumes."""

from __future__ import annotations

from lesionkit.volumes import compute_volume, compute_volumes, volume_regression


class TestComputeVolume:
    def test_returns_positive_float(self, cohort_df):
        v = compute_volume(cohort_df["lesion_file"].iloc[0])
        assert isinstance(v, float)
        assert v > 0

    def test_matches_saved_value(self, cohort_df):
        # We saved the true volume in the synthetic cohort table
        v = compute_volume(cohort_df["lesion_file"].iloc[0])
        expected = cohort_df["lesion_volume_mm3"].iloc[0]
        assert v == expected


class TestComputeVolumes:
    def test_length(self, cohort_df):
        vols = compute_volumes(cohort_df["lesion_file"].tolist())
        assert len(vols) == len(cohort_df)

    def test_all_positive(self, cohort_df):
        vols = compute_volumes(cohort_df["lesion_file"].tolist())
        assert (vols > 0).all()


class TestVolumeRegression:
    def test_recovers_direction(self, cohort_df):
        # We generated the synthetic outcome with a negative effect of
        # log(volume). Check that the regression recovers that sign.
        result = volume_regression(
            df=cohort_df,
            outcome="outcome",
            covariates=["age"],
            log_transform_volume=True,
        )
        vol_effect = result.volume_effect()
        assert vol_effect["estimate"] < 0  # should be negative

    def test_reports_r_squared(self, cohort_df):
        result = volume_regression(
            df=cohort_df,
            outcome="outcome",
            covariates=["age"],
        )
        assert 0.0 <= result.r_squared <= 1.0

    def test_repr(self, cohort_df):
        result = volume_regression(df=cohort_df, outcome="outcome")
        text = repr(result)
        assert "outcome" in text
        assert "N =" in text

    def test_missing_columns_raise(self, cohort_df):
        import pytest

        with pytest.raises(ValueError, match="Missing columns"):
            volume_regression(
                df=cohort_df,
                outcome="outcome",
                covariates=["nonexistent"],
            )

    def test_categorical_covariate(self, cohort_df):
        # sex is object dtype in the synthetic cohort. Should be one-hot encoded.
        result = volume_regression(
            df=cohort_df,
            outcome="outcome",
            covariates=["age", "sex"],
        )
        # One of the coefficient rows should be for sex_M or sex_F
        terms = result.coefficients["term"].tolist()
        assert any("sex" in t.lower() for t in terms)
