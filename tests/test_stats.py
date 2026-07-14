"""Tests for lesionkit.stats."""

from __future__ import annotations

import numpy as np

from lesionkit.stats import cohens_d, fdr_bh, zscore


class TestFDR:
    def test_all_significant_when_all_small(self):
        p = np.array([0.001, 0.002, 0.003, 0.004])
        reject, _ = fdr_bh(p, alpha=0.05)
        assert reject.all()

    def test_none_significant_when_all_large(self):
        p = np.array([0.5, 0.6, 0.7, 0.8])
        reject, _ = fdr_bh(p, alpha=0.05)
        assert not reject.any()

    def test_empty(self):
        reject, threshold = fdr_bh(np.array([]))
        assert reject.size == 0
        assert threshold == 0.0


class TestCohensD:
    def test_positive_effect(self):
        x = np.random.default_rng(0).normal(1.0, 1.0, 100)
        y = np.random.default_rng(1).normal(0.0, 1.0, 100)
        d = cohens_d(x, y)
        assert d > 0
        assert 0.7 < d < 1.3  # true d is ~1.0

    def test_zero_variance(self):
        x = np.zeros(50)
        y = np.zeros(50)
        d = cohens_d(x, y)
        assert np.isnan(d)


class TestZscore:
    def test_mean_zero_sd_one(self):
        x = np.random.default_rng(0).normal(5.0, 2.0, 1000)
        z = zscore(x)
        assert abs(z.mean()) < 0.01
        assert abs(z.std(ddof=1) - 1.0) < 0.01

    def test_handles_zero_variance(self):
        x = np.ones(10)
        z = zscore(x)
        assert np.isnan(z).all()
