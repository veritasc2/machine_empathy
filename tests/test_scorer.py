"""Tests for emotion scoring."""

import numpy as np
import pytest

from ilumina.brain.roi import ROIActivation
from ilumina.emotions.definitions import EMOTION_REGISTRY, FEAR, get_emotion
from ilumina.emotions.scorer import EmotionScore, score_emotion, score_all_emotions


@pytest.fixture
def mock_roi_activation():
    """Create mock ROI activation with known values."""
    n_timesteps = 20
    np.random.seed(42)

    # Create activations for all regions used by emotions
    from ilumina.emotions.definitions import get_all_required_regions

    regions = get_all_required_regions()
    region_means = {}
    for region in regions:
        region_means[region] = np.random.randn(n_timesteps).astype(np.float32)

    return ROIActivation(
        region_means=region_means,
        n_timesteps=n_timesteps,
        atlas_info=None,  # not needed for scoring
    )


class TestScoreEmotion:
    def test_returns_emotion_score(self, mock_roi_activation):
        result = score_emotion(mock_roi_activation, FEAR)
        assert isinstance(result, EmotionScore)
        assert result.emotion == "fear"

    def test_timeseries_length(self, mock_roi_activation):
        result = score_emotion(mock_roi_activation, FEAR)
        assert len(result.timeseries) == mock_roi_activation.n_timesteps

    def test_peak_within_timeseries(self, mock_roi_activation):
        result = score_emotion(mock_roi_activation, FEAR)
        assert result.peak_score == result.timeseries.max()

    def test_string_emotion_lookup(self, mock_roi_activation):
        result = score_emotion(mock_roi_activation, "anger")
        assert result.emotion == "anger"

    def test_to_dict_serializable(self, mock_roi_activation):
        result = score_emotion(mock_roi_activation, FEAR)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "emotion" in d
        assert "timeseries" in d
        assert isinstance(d["timeseries"], list)


class TestScoreAllEmotions:
    def test_scores_all_default(self, mock_roi_activation):
        results = score_all_emotions(mock_roi_activation)
        assert len(results) == len(EMOTION_REGISTRY)

    def test_scores_subset(self, mock_roi_activation):
        results = score_all_emotions(mock_roi_activation, ["fear", "anger"])
        assert len(results) == 2
        assert {r.emotion for r in results} == {"fear", "anger"}


class TestEmotionDefinitions:
    def test_all_emotions_have_regions(self):
        for name, emotion in EMOTION_REGISTRY.items():
            assert len(emotion.regions) > 0, f"Emotion '{name}' has no regions"

    def test_get_emotion_valid(self):
        assert get_emotion("fear").name == "fear"

    def test_get_emotion_invalid(self):
        with pytest.raises(KeyError, match="Unknown emotion"):
            get_emotion("nonexistent_emotion")
