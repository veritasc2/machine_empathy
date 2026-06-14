"""Tests for statistical significance testing."""

import numpy as np
import pytest

from ilumina.emotions.baselines import BaselineDistribution
from ilumina.emotions.scorer import EmotionScore
from ilumina.stats.testing import (
    SignificanceResult,
    fdr_correction,
    permutation_test,
    check_all_emotions,
    check_emotion_significance,
    zscore_test,
)


@pytest.fixture
def baseline():
    """Create a baseline distribution with known properties."""
    np.random.seed(42)
    scores = np.random.randn(100) * 0.1 + 0.5  # mean ~0.5, std ~0.1
    return BaselineDistribution.from_scores("fear", scores)


@pytest.fixture
def high_emotion_score():
    """An emotion score well above baseline."""
    return EmotionScore(
        emotion="fear",
        display_name="Fear",
        timeseries=np.ones(10) * 1.0,
        mean_score=1.0,  # way above baseline mean of 0.5
        peak_score=1.2,
        peak_time_seconds=5.0,
        sustained_duration_seconds=8.0,
        roi_contributions={"G_insular_short": 0.5},
    )


@pytest.fixture
def low_emotion_score():
    """An emotion score at baseline level."""
    return EmotionScore(
        emotion="fear",
        display_name="Fear",
        timeseries=np.ones(10) * 0.5,
        mean_score=0.5,  # right at baseline mean
        peak_score=0.6,
        peak_time_seconds=3.0,
        sustained_duration_seconds=2.0,
        roi_contributions={"G_insular_short": 0.25},
    )


class TestZscoreTest:
    def test_high_score_significant(self, baseline):
        z, p, d = zscore_test(1.0, baseline)
        assert z > 2.0  # well above baseline
        assert p < 0.05

    def test_baseline_score_not_significant(self, baseline):
        z, p, d = zscore_test(0.5, baseline)
        assert abs(z) < 2.0
        assert p > 0.05

    def test_zero_variance_baseline(self):
        bl = BaselineDistribution.from_scores("test", np.array([0.5]))
        z, p, d = zscore_test(1.0, bl)
        assert z == 0.0
        assert p == 1.0


class TestPermutationTest:
    def test_high_score_significant(self, baseline):
        p, d = permutation_test(1.0, baseline)
        assert p < 0.05

    def test_baseline_score_not_significant(self, baseline):
        p, d = permutation_test(0.5, baseline)
        assert p > 0.1


class TestFDRCorrection:
    def test_preserves_length(self):
        pvals = [0.01, 0.04, 0.2, 0.5]
        corrected = fdr_correction(pvals)
        assert len(corrected) == len(pvals)

    def test_corrected_not_smaller(self):
        pvals = [0.01, 0.04, 0.2, 0.5]
        corrected = fdr_correction(pvals)
        for raw, adj in zip(pvals, corrected):
            assert adj >= raw or np.isclose(adj, raw)

    def test_empty_list(self):
        assert fdr_correction([]) == []


class TestIntegration:
    def test_significance_result_structure(self, high_emotion_score, baseline):
        result = check_emotion_significance(high_emotion_score, baseline)
        assert isinstance(result, SignificanceResult)
        assert result.emotion == "fear"
        assert result.is_significant

    def test_all_emotions_with_fdr(self, high_emotion_score, low_emotion_score, baseline):
        results = check_all_emotions(
            [high_emotion_score, low_emotion_score],
            {"fear": baseline},
        )
        assert len(results) == 2
        # FDR p-values should be set
        for r in results:
            assert r.p_value_fdr is not None

    def test_to_dict_serializable(self, high_emotion_score, baseline):
        result = check_emotion_significance(high_emotion_score, baseline)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "p_value" in d
        assert "z_score" in d
