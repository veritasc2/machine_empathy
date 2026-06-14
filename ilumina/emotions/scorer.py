"""Compute emotion scores from ROI activations.

Takes per-region activation timeseries and emotion definitions,
produces weighted composite emotion scores.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from ilumina.brain.roi import ROIActivation
from ilumina.emotions.definitions import EmotionDefinition, get_emotion

logger = logging.getLogger(__name__)


@dataclass
class EmotionScore:
    """Scored emotion from brain predictions."""

    emotion: str           # emotion name
    display_name: str      # human-readable name
    timeseries: np.ndarray  # score at each TR (timestep)
    mean_score: float
    peak_score: float
    peak_time_seconds: float
    sustained_duration_seconds: float  # seconds above mean + 1 SD
    roi_contributions: dict[str, float]  # per-region mean contribution

    def to_dict(self) -> dict:
        """JSON-serializable representation."""
        return {
            "emotion": self.emotion,
            "display_name": self.display_name,
            "mean_score": round(self.mean_score, 6),
            "peak_score": round(self.peak_score, 6),
            "peak_time_seconds": round(self.peak_time_seconds, 2),
            "sustained_duration_seconds": round(self.sustained_duration_seconds, 2),
            "roi_contributions": {
                k: round(v, 6) for k, v in self.roi_contributions.items()
            },
            "timeseries": self.timeseries.tolist(),
        }


def score_emotion(
    roi_activation: ROIActivation,
    emotion: EmotionDefinition | str,
) -> EmotionScore:
    """Compute a composite emotion score from ROI activations.

    For each timestep, the score is the weighted average of region activations,
    where weights come from the emotion definition (primary=1.0, secondary=0.5).

    Args:
        roi_activation: Per-region activation timeseries.
        emotion: EmotionDefinition or emotion name string.

    Returns:
        EmotionScore with timeseries and summary statistics.
    """
    if isinstance(emotion, str):
        emotion = get_emotion(emotion)

    n_timesteps = roi_activation.n_timesteps
    weighted_sum = np.zeros(n_timesteps)
    total_weight = 0.0
    roi_contributions: dict[str, float] = {}
    missing_regions: list[str] = []

    for rw in emotion.regions:
        if rw.region not in roi_activation.region_means:
            missing_regions.append(rw.region)
            continue

        region_ts = roi_activation.region_means[rw.region]
        weighted_sum += rw.weight * region_ts
        total_weight += rw.weight
        roi_contributions[rw.region] = float(rw.weight * region_ts.mean())

    if missing_regions:
        logger.warning(
            "Emotion '%s': missing regions %s (not in ROI activation data)",
            emotion.name,
            missing_regions,
        )

    if total_weight == 0:
        logger.error("Emotion '%s': no valid regions found!", emotion.name)
        return EmotionScore(
            emotion=emotion.name,
            display_name=emotion.display_name,
            timeseries=np.zeros(n_timesteps),
            mean_score=0.0,
            peak_score=0.0,
            peak_time_seconds=0.0,
            sustained_duration_seconds=0.0,
            roi_contributions={},
        )

    # Normalize by total weight
    emotion_timeseries = weighted_sum / total_weight

    # Summary statistics
    mean_score = float(emotion_timeseries.mean())
    peak_idx = int(np.argmax(emotion_timeseries))
    peak_score = float(emotion_timeseries[peak_idx])
    peak_time = float(peak_idx)  # 1 TR = 1 second

    # Sustained activation: count seconds above (mean + 1 SD)
    threshold = mean_score + emotion_timeseries.std()
    sustained_mask = emotion_timeseries > threshold
    sustained_duration = float(sustained_mask.sum())  # each True = 1 second

    return EmotionScore(
        emotion=emotion.name,
        display_name=emotion.display_name,
        timeseries=emotion_timeseries,
        mean_score=mean_score,
        peak_score=peak_score,
        peak_time_seconds=peak_time,
        sustained_duration_seconds=sustained_duration,
        roi_contributions=roi_contributions,
    )


def score_all_emotions(
    roi_activation: ROIActivation,
    emotion_names: list[str] | None = None,
) -> list[EmotionScore]:
    """Score multiple emotions from ROI activations.

    Args:
        roi_activation: Per-region activation timeseries.
        emotion_names: List of emotion names to score. If None, scores all
                       defined emotions.

    Returns:
        List of EmotionScore, one per emotion.
    """
    from ilumina.emotions.definitions import EMOTION_REGISTRY

    if emotion_names is None:
        emotion_names = list(EMOTION_REGISTRY.keys())

    scores = []
    for name in emotion_names:
        score = score_emotion(roi_activation, name)
        scores.append(score)
        logger.info(
            "  %s: mean=%.4f, peak=%.4f @ %.0fs",
            score.display_name,
            score.mean_score,
            score.peak_score,
            score.peak_time_seconds,
        )

    return scores
