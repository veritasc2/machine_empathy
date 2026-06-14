"""Ilumina analysis pipeline: stimulus -> emotion significance report.

Orchestrates the full flow:
1. TRIBE v2 prediction
2. ROI extraction via Destrieux atlas
3. Emotion scoring
4. Statistical significance testing (if baselines available)
5. Report generation
"""

from __future__ import annotations

import logging
from pathlib import Path

from ilumina.brain.atlas import load_destrieux_atlas
from ilumina.brain.roi import extract_roi_activations
from ilumina.config import DEFAULT_EMOTIONS
from ilumina.emotions.definitions import get_all_required_regions
from ilumina.emotions.scorer import score_all_emotions
from ilumina.reporting.report import EmotionReport
from ilumina.tribe.wrapper import TribePredictor

logger = logging.getLogger(__name__)


def analyze(
    stimulus_path: str | Path,
    emotions: list[str] | None = None,
    baseline_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str | None = None,
    use_cache: bool = True,
    test_method: str = "zscore",
    alpha: float = 0.05,
) -> EmotionReport:
    """Run the full Ilumina analysis pipeline.

    Args:
        stimulus_path: Path to stimulus file (video, audio, text, or image).
        emotions: List of emotion names to analyze. Defaults to all.
        baseline_dir: Directory containing baseline distributions.
                      If None or baselines don't exist, skips significance testing.
        cache_dir: Directory for model weights and prediction cache.
        device: Device for TRIBE v2 inference ('cuda', 'mps', 'cpu', or None).
        use_cache: Whether to use cached predictions.
        test_method: Statistical test method ('zscore' or 'permutation').
        alpha: Significance threshold (default 0.05).

    Returns:
        EmotionReport with scores and (optionally) significance results.
    """
    stimulus_path = Path(stimulus_path)
    emotions = emotions or DEFAULT_EMOTIONS

    # Step 1: Run TRIBE v2 prediction
    logger.info("Step 1/4: Running TRIBE v2 prediction...")
    predictor = TribePredictor(cache_dir=cache_dir, device=device)
    prediction = predictor.predict(stimulus_path, use_cache=use_cache)
    logger.info(
        "  Prediction: %d timesteps x %d vertices (%.1fs, %s)",
        prediction.n_timesteps,
        prediction.n_vertices,
        prediction.duration_seconds,
        prediction.modality,
    )

    # Step 2: Extract ROI activations
    logger.info("Step 2/4: Extracting ROI activations...")
    atlas = load_destrieux_atlas()
    required_regions = list(get_all_required_regions())
    roi_activation = extract_roi_activations(
        prediction.preds, atlas, regions=required_regions
    )

    # Step 3: Score emotions
    logger.info("Step 3/4: Scoring emotions...")
    emotion_scores = score_all_emotions(roi_activation, emotion_names=emotions)

    # Step 4: Statistical significance (if baselines available)
    significance_results = None
    logger.info("Step 4/4: Testing statistical significance...")

    try:
        from ilumina.emotions.baselines import load_baselines
        from ilumina.stats.testing import check_all_emotions

        baselines = load_baselines(baseline_dir)
        baseline_dists = {
            emotion: baselines.get(emotion)
            for emotion in emotions
            if baselines.get(emotion) is not None
        }

        if baseline_dists:
            significance_results = check_all_emotions(
                emotion_scores, baseline_dists, method=test_method, alpha=alpha
            )
            logger.info("  Significance testing complete (%d emotions).", len(significance_results))
        else:
            logger.warning("  No matching baselines found for requested emotions.")
    except FileNotFoundError:
        logger.info(
            "  No baselines available — skipping significance testing. "
            "Run 'python -m scripts.build_baselines' to enable."
        )

    # Build report
    report = EmotionReport(
        stimulus_path=str(stimulus_path),
        modality=prediction.modality,
        duration_seconds=prediction.duration_seconds,
        n_timesteps=prediction.n_timesteps,
        n_vertices=prediction.n_vertices,
        emotion_scores=emotion_scores,
        significance_results=significance_results,
    )

    return report
