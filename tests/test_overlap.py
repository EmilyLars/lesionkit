"""Tests for lesionkit.overlap."""

from __future__ import annotations

import nibabel as nib

from lesionkit.overlap import overlap_by_group, overlap_map


class TestOverlapMap:
    def test_basic(self, cohort_df):
        files = cohort_df["lesion_file"].tolist()
        result = overlap_map(files)
        assert result.n_subjects == 30
        assert result.counts.ndim == 3
        assert result.max_overlap >= 1
        assert result.max_overlap <= 30

    def test_saves_nifti(self, cohort_df, tmp_path):
        files = cohort_df["lesion_file"].tolist()
        out = tmp_path / "overlap.nii.gz"
        result = overlap_map(files, output=out)
        assert out.exists()
        img = nib.load(str(out))
        assert img.shape == result.counts.shape

    def test_summary_string(self, cohort_df):
        files = cohort_df["lesion_file"].tolist()
        result = overlap_map(files)
        text = result.summary()
        assert "Subjects" in text
        assert "Max overlap" in text

    def test_empty_files_raises(self):
        import pytest

        with pytest.raises(ValueError):
            overlap_map([])


class TestOverlapByGroup:
    def test_split_by_sex(self, cohort_df):
        files = cohort_df["lesion_file"].tolist()
        results = overlap_by_group(files, cohort_df["sex"].tolist())
        assert set(results.keys()).issubset({"M", "F"})
        total = sum(r.n_subjects for r in results.values())
        assert total == len(files)

    def test_length_mismatch_raises(self, cohort_df):
        import pytest

        files = cohort_df["lesion_file"].tolist()
        with pytest.raises(ValueError, match="Length mismatch"):
            overlap_by_group(files, ["M"] * 3)
