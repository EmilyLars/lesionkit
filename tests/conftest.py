"""pytest configuration: shared fixtures used by tests in this directory."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make tests/synth.py importable
sys.path.insert(0, str(Path(__file__).parent))
from synth import make_synthetic_cohort  # noqa: E402


@pytest.fixture(scope="session")
def cohort_dir(tmp_path_factory) -> Path:
    """A session-scoped synthetic cohort of 30 subjects."""
    root = tmp_path_factory.mktemp("cohort")
    make_synthetic_cohort(root, n_subjects=30, seed=42)
    return root


@pytest.fixture(scope="session")
def cohort_df(cohort_dir):
    import pandas as pd

    return pd.read_csv(cohort_dir / "subjects.csv")
