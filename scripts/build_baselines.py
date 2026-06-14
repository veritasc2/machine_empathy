"""Build baseline distributions from neutral stimuli.

Runs TRIBE v2 on a set of neutral stimuli and computes emotion score
distributions for use in significance testing.

Usage:
    python -m scripts.build_baselines --stimuli-dir ./neutral_stimuli
"""

import argparse
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Build baseline emotion distributions from neutral stimuli."
    )
    parser.add_argument(
        "--stimuli-dir",
        type=Path,
        required=True,
        help="Directory containing neutral stimulus files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for baselines (default: project baselines/).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="TRIBE v2 model and prediction cache directory.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device for inference (cuda/mps/cpu).",
    )
    args = parser.parse_args()

    from ilumina.brain.atlas import load_destrieux_atlas
    from ilumina.brain.roi import extract_roi_activations
    from ilumina.config import BASELINES_DIR, VIDEO_EXTENSIONS, AUDIO_EXTENSIONS, TEXT_EXTENSIONS, IMAGE_EXTENSIONS
    from ilumina.emotions.baselines import BaselineDistribution, BaselineSet, save_baselines
    from ilumina.emotions.definitions import EMOTION_REGISTRY, get_all_required_regions
    from ilumina.emotions.scorer import score_all_emotions
    from ilumina.tribe.wrapper import TribePredictor

    output_dir = args.output_dir or BASELINES_DIR

    # Find all stimulus files
    all_extensions = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS | TEXT_EXTENSIONS | IMAGE_EXTENSIONS
    stimuli = sorted(
        f for f in args.stimuli_dir.iterdir()
        if f.suffix.lower() in all_extensions
    )

    if not stimuli:
        logger.error("No stimulus files found in '%s'", args.stimuli_dir)
        return

    logger.info("Found %d neutral stimuli in '%s'", len(stimuli), args.stimuli_dir)

    # Initialize
    predictor = TribePredictor(cache_dir=args.cache_dir, device=args.device)
    atlas = load_destrieux_atlas()
    required_regions = list(get_all_required_regions())
    emotion_names = list(EMOTION_REGISTRY.keys())

    # Collect scores per emotion
    all_scores: dict[str, list[float]] = {name: [] for name in emotion_names}

    for i, stimulus_path in enumerate(stimuli):
        logger.info("[%d/%d] Processing '%s'...", i + 1, len(stimuli), stimulus_path.name)

        try:
            prediction = predictor.predict(stimulus_path)
            roi_activation = extract_roi_activations(
                prediction.preds, atlas, regions=required_regions
            )
            emotion_scores = score_all_emotions(roi_activation, emotion_names=emotion_names)

            for es in emotion_scores:
                all_scores[es.emotion].append(es.mean_score)

        except Exception as e:
            logger.error("  Failed: %s", e)
            continue

    # Build baseline set
    distributions = {}
    for emotion, scores in all_scores.items():
        if scores:
            distributions[emotion] = BaselineDistribution.from_scores(
                emotion, np.array(scores)
            )
            logger.info(
                "  %s: n=%d, mean=%.4f, std=%.4f",
                emotion,
                len(scores),
                distributions[emotion].mean,
                distributions[emotion].std,
            )

    baselines = BaselineSet(
        distributions=distributions,
        corpus_info={
            "stimuli_dir": str(args.stimuli_dir),
            "n_stimuli": len(stimuli),
            "stimulus_files": [f.name for f in stimuli],
        },
    )

    save_baselines(baselines, output_dir)
    logger.info("Baselines saved to '%s'", output_dir)


if __name__ == "__main__":
    main()
