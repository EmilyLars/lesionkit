"""Tests for lesionkit.io."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from lesionkit.io import load_lesion_arrays, load_subjects, validate_images


class TestLoadSubjects:
    def test_load_csv(self, cohort_dir):
        df = load_subjects(cohort_dir / "subjects.csv")
        assert len(df) == 30
        assert "subject_id" in df.columns
        assert "lesion_file" in df.columns

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_subjects(tmp_path / "does_not_exist.csv")

    def test_duplicate_ids_raise(self, tmp_path):
        df = pd.DataFrame(
            {
                "subject_id": ["a", "b", "a"],
                "lesion_file": ["x.nii.gz", "y.nii.gz", "z.nii.gz"],
            }
        )
        p = tmp_path / "dupes.csv"
        df.to_csv(p, index=False)
        with pytest.raises(ValueError, match="Duplicate"):
            load_subjects(p)

    def test_custom_id_column(self, tmp_path):
        df = pd.DataFrame(
            {
                "participant": ["a", "b", "c"],
                "lesion": ["x.nii.gz", "y.nii.gz", "z.nii.gz"],
            }
        )
        p = tmp_path / "custom.csv"
        df.to_csv(p, index=False)
        out = load_subjects(p, id_column="participant", lesion_column="lesion")
        assert "subject_id" in out.columns
        assert "lesion_file" in out.columns


class TestValidateImages:
    def test_all_match(self, cohort_df):
        files = cohort_df["lesion_file"].tolist()
        report = validate_images(files)
        assert report.ok
        assert report.n_files == 30

    def test_missing_file_reported(self, cohort_df, tmp_path):
        files = cohort_df["lesion_file"].tolist()
        files.append(str(tmp_path / "does_not_exist.nii.gz"))
        report = validate_images(files)
        assert not report.ok
        assert len(report.missing) == 1

    def test_shape_mismatch_reported(self, cohort_df, tmp_path):
        # Create an image with a different shape
        odd = tmp_path / "wrong_shape.nii.gz"
        arr = np.zeros((10, 10, 10), dtype=np.uint8)
        nib.save(nib.Nifti1Image(arr, np.eye(4)), str(odd))
        files = cohort_df["lesion_file"].tolist() + [str(odd)]
        report = validate_images(files)
        assert not report.ok
        assert len(report.shape_mismatches) == 1


class TestLoadLesionArrays:
    def test_shape(self, cohort_df):
        files = cohort_df["lesion_file"].tolist()
        stack = load_lesion_arrays(files)
        assert stack.ndim == 4
        assert stack.shape[-1] == 30

    def test_binarized_dtype(self, cohort_df):
        files = cohort_df["lesion_file"].tolist()
        stack = load_lesion_arrays(files, binarize=True)
        assert stack.dtype == np.uint8

    def test_not_binarized_dtype(self, cohort_df):
        files = cohort_df["lesion_file"].tolist()
        stack = load_lesion_arrays(files, binarize=False)
        assert stack.dtype == np.float32
