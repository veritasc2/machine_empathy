"""Baseline distribution management for emotion scoring.

Stores and loads empirical null distributions built from neutral stimuli,
used for statistical comparison against target stimulus scores.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ilumina.config import BASELINES_DIR

logger = logging.getLogger(__name__)


@dataclass
class BaselineDistribution:
    """Empirical null distribution for a single emotion."""

    emotion: str
    scores: np.ndarray  # array of mean scores from neutral stimuli
    mean: float
    std: float
    n_stimuli: int

    @classmethod
    def from_scores(cls, emotion: str, scores: np.ndarray) -> BaselineDistribution:
        return cls(
            emotion=emotion,
            scores=scores,
            mean=float(scores.mean()),
            std=float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
            n_stimuli=len(scores),
        )


@dataclass
class BaselineSet:
    """Collection of baseline distributions, one per emotion."""

    distributions: dict[str, BaselineDistribution]
    corpus_info: dict  # metadata about the neutral stimuli used

    def get(self, emotion: str) -> BaselineDistribution | None:
        return self.distributions.get(emotion)


def save_baselines(baselines: BaselineSet, directory: Path | None = None) -> Path:
    """Save baseline distributions to disk.

    Saves as a .npz file (scores) + .json file (metadata).
    """
    directory = Path(directory or BASELINES_DIR)
    directory.mkdir(parents=True, exist_ok=True)

    npz_path = directory / "baselines.npz"
    json_path = directory / "baselines_meta.json"

    # Save scores
    score_arrays = {
        emotion: dist.scores
        for emotion, dist in baselines.distributions.items()
    }
    np.savez_compressed(npz_path, **score_arrays)

    # Save metadata
    meta = {
        "corpus_info": baselines.corpus_info,
        "emotions": {
            emotion: {
                "mean": dist.mean,
                "std": dist.std,
                "n_stimuli": dist.n_stimuli,
            }
            for emotion, dist in baselines.distributions.items()
        },
    }
    json_path.write_text(json.dumps(meta, indent=2))

    logger.info("Saved baselines to '%s'", directory)
    return npz_path


def load_baselines(directory: Path | None = None) -> BaselineSet:
    """Load baseline distributions from disk.

    Raises FileNotFoundError if baselines haven't been generated yet.
    """
    directory = Path(directory or BASELINES_DIR)
    npz_path = directory / "baselines.npz"
    json_path = directory / "baselines_meta.json"

    if not npz_path.exists():
        raise FileNotFoundError(
            f"No baselines found at '{npz_path}'. "
            f"Run 'python -m scripts.build_baselines' to generate them."
        )

    data = np.load(npz_path)
    meta = json.loads(json_path.read_text()) if json_path.exists() else {}

    distributions = {}
    for emotion in data.files:
        scores = data[emotion]
        distributions[emotion] = BaselineDistribution.from_scores(emotion, scores)

    logger.info(
        "Loaded baselines: %d emotions, %s stimuli each",
        len(distributions),
        {e: d.n_stimuli for e, d in distributions.items()},
    )

    return BaselineSet(
        distributions=distributions,
        corpus_info=meta.get("corpus_info", {}),
    )
