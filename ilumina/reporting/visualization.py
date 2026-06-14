"""Brain surface visualization wrapping TRIBE v2's PlotBrain.

Uses tribev2.plotting.PlotBrain for fsaverage5 mesh rendering,
with optional ROI overlays for emotion-relevant regions.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def plot_brain_predictions(
    preds: np.ndarray,
    segments: list | None = None,
    n_timesteps: int = 15,
    output_path: str | Path | None = None,
    **kwargs,
):
    """Plot predicted brain activity on fsaverage5 surface.

    Wraps tribev2.plotting.PlotBrain.plot_timesteps().

    Args:
        preds: Brain predictions, shape (n_timesteps, n_vertices).
        segments: Time segments from TRIBE v2 prediction.
        n_timesteps: Number of timesteps to display.
        output_path: If provided, save the figure to this path.
        **kwargs: Additional arguments passed to plot_timesteps.
    """
    try:
        from tribev2.plotting import PlotBrain
    except ImportError:
        raise ImportError(
            "tribev2[plotting] is required for brain visualization. "
            "Install with: pip install 'tribev2[plotting] @ "
            "git+https://github.com/facebookresearch/tribev2.git'"
        )

    plotter = PlotBrain(mesh="fsaverage5")

    plot_kwargs = {
        "cmap": "fire",
        "norm_percentile": 99,
        "vmin": 0.6,
        "alpha_cmap": (0, 0.2),
        "show_stimuli": segments is not None,
    }
    plot_kwargs.update(kwargs)

    n = min(n_timesteps, preds.shape[0])
    segs = segments[:n] if segments is not None else None

    fig = plotter.plot_timesteps(preds[:n], segments=segs, **plot_kwargs)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        logger.info("Brain visualization saved to '%s'", output_path)

    return fig


def plot_emotion_timeseries(
    emotion_scores: list,
    output_path: str | Path | None = None,
):
    """Plot emotion score timeseries for all scored emotions.

    Args:
        emotion_scores: List of EmotionScore objects.
        output_path: If provided, save the figure.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 5))

    for es in emotion_scores:
        ax.plot(es.timeseries, label=es.display_name, linewidth=1.5)

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Emotion Score (weighted ROI activation)")
    ax.set_title("Ilumina: Emotion Score Timeseries")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        logger.info("Emotion timeseries plot saved to '%s'", output_path)

    return fig
