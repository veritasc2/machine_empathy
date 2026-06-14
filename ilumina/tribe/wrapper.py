"""Thin wrapper around TRIBE v2's TribeModel for Ilumina.

Handles modality detection, image-to-video conversion,
prediction caching, and structured output.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ilumina.config import (
    IMAGE_VIDEO_DURATION_SEC,
    IMAGE_VIDEO_FPS,
    MODEL_CACHE_DIR,
    PREDICTION_CACHE_DIR,
    TRIBE_MODEL_ID,
    detect_modality,
)

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Structured output from TRIBE v2 prediction."""

    preds: np.ndarray  # shape: (n_timesteps, n_vertices)
    segments: list[Any]  # time segments with associated events
    modality: str  # 'video', 'audio', 'text', or 'image'
    duration_seconds: float  # stimulus duration in seconds
    stimulus_path: str  # original stimulus file path
    n_timesteps: int = field(init=False)
    n_vertices: int = field(init=False)

    def __post_init__(self):
        self.n_timesteps, self.n_vertices = self.preds.shape

    def to_dict(self) -> dict:
        """JSON-serializable representation (excludes large arrays)."""
        return {
            "modality": self.modality,
            "duration_seconds": self.duration_seconds,
            "stimulus_path": self.stimulus_path,
            "n_timesteps": self.n_timesteps,
            "n_vertices": self.n_vertices,
        }


def _hash_file(filepath: Path) -> str:
    """Compute SHA-256 hash of a file for caching."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _image_to_video(image_path: Path, output_dir: Path) -> Path:
    """Convert a static image to a silent video clip.

    Creates a video of IMAGE_VIDEO_DURATION_SEC seconds at IMAGE_VIDEO_FPS fps
    displaying the static image, with a silent audio track.

    Args:
        image_path: Path to the input image.
        output_dir: Directory to write the temporary video file.

    Returns:
        Path to the generated .mp4 file.
    """
    try:
        from moviepy import ImageClip
    except ImportError:
        raise ImportError(
            "moviepy is required for image input support. "
            "Install it with: pip install moviepy"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / f"{image_path.stem}_stimulus.mp4"

    clip = ImageClip(str(image_path), duration=IMAGE_VIDEO_DURATION_SEC)
    clip.write_videofile(
        str(video_path),
        fps=IMAGE_VIDEO_FPS,
        audio=False,
        logger=None,  # suppress moviepy output
    )
    clip.close()

    logger.info(
        "Converted image '%s' to %ds video at '%s'",
        image_path.name,
        IMAGE_VIDEO_DURATION_SEC,
        video_path,
    )
    return video_path


class TribePredictor:
    """Wrapper around TRIBE v2's TribeModel.

    Handles:
    - Model loading from HuggingFace
    - Modality detection and routing
    - Image-to-video conversion
    - Prediction caching (SHA-256 keyed)
    - Structured output via PredictionResult
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        device: str | None = None,
    ):
        """Initialize the TRIBE v2 model.

        Args:
            cache_dir: Directory for model weights and prediction cache.
                       Defaults to PROJECT_ROOT/cache.
            device: Device to run inference on ('cuda', 'mps', 'cpu', or None for auto).
        """
        self.cache_dir = Path(cache_dir or MODEL_CACHE_DIR)
        self.prediction_cache_dir = self.cache_dir / "predictions"
        self.prediction_cache_dir.mkdir(parents=True, exist_ok=True)

        self._temp_dir = tempfile.mkdtemp(prefix="ilumina_")

        logger.info("Loading TRIBE v2 model from '%s'...", TRIBE_MODEL_ID)

        from tribev2.demo_utils import TribeModel

        kwargs = {"cache_folder": self.cache_dir}
        if device is not None:
            kwargs["device"] = device

        self.model = TribeModel.from_pretrained(TRIBE_MODEL_ID, **kwargs)
        logger.info("TRIBE v2 model loaded successfully.")

    def predict(
        self,
        stimulus_path: str | Path,
        use_cache: bool = True,
    ) -> PredictionResult:
        """Run TRIBE v2 prediction on a stimulus file.

        Args:
            stimulus_path: Path to the stimulus file (video, audio, text, or image).
            use_cache: Whether to use cached predictions if available.

        Returns:
            PredictionResult with brain activity predictions.
        """
        stimulus_path = Path(stimulus_path)
        if not stimulus_path.exists():
            raise FileNotFoundError(f"Stimulus file not found: {stimulus_path}")

        modality = detect_modality(stimulus_path)
        file_hash = _hash_file(stimulus_path)
        cache_path = self.prediction_cache_dir / f"{file_hash}.npz"

        # Check cache
        if use_cache and cache_path.exists():
            logger.info("Using cached prediction for '%s'", stimulus_path.name)
            data = np.load(cache_path, allow_pickle=True)
            return PredictionResult(
                preds=data["preds"],
                segments=data["segments"].tolist(),
                modality=modality,
                duration_seconds=float(data["duration_seconds"]),
                stimulus_path=str(stimulus_path),
            )

        # Route to appropriate TRIBE v2 method based on modality
        if modality == "image":
            # Convert image to 5-second silent video
            video_path = _image_to_video(
                stimulus_path, Path(self._temp_dir)
            )
            df = self.model.get_events_dataframe(video_path=str(video_path))
        elif modality == "video":
            df = self.model.get_events_dataframe(video_path=str(stimulus_path))
        elif modality == "audio":
            df = self.model.get_events_dataframe(audio_path=str(stimulus_path))
        elif modality == "text":
            df = self.model.get_events_dataframe(text_path=str(stimulus_path))
        else:
            raise ValueError(f"Unknown modality: {modality}")

        # Run prediction
        logger.info(
            "Running TRIBE v2 prediction on '%s' (modality: %s)...",
            stimulus_path.name,
            modality,
        )
        preds, segments = self.model.predict(events=df)

        duration = float(preds.shape[0])  # 1 TR = 1 second
        logger.info(
            "Prediction complete: shape=%s, duration=%.1fs",
            preds.shape,
            duration,
        )

        # Cache the result
        if use_cache:
            np.savez_compressed(
                cache_path,
                preds=preds,
                segments=np.array(segments, dtype=object),
                duration_seconds=duration,
            )
            logger.info("Cached prediction to '%s'", cache_path)

        return PredictionResult(
            preds=preds,
            segments=segments,
            modality=modality,
            duration_seconds=duration,
            stimulus_path=str(stimulus_path),
        )
