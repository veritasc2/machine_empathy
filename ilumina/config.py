"""Global configuration for Ilumina."""

from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# TRIBE v2 model cache directory
MODEL_CACHE_DIR = PROJECT_ROOT / "cache"

# Prediction cache directory (stores .npz files keyed by stimulus hash)
PREDICTION_CACHE_DIR = MODEL_CACHE_DIR / "predictions"

# Baseline distributions directory
BASELINES_DIR = PROJECT_ROOT / "baselines"

# TRIBE v2 model identifier on HuggingFace
TRIBE_MODEL_ID = "facebook/tribev2"

# Image-to-video conversion settings
IMAGE_VIDEO_DURATION_SEC = 5  # seconds to display static image as video
IMAGE_VIDEO_FPS = 24

# fMRI timing
TR_SECONDS = 1.0  # TRIBE v2 outputs 1 prediction per second
HEMODYNAMIC_DELAY_SEC = 5  # offset to compensate for hemodynamic lag

# Supported file extensions by modality
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
TEXT_EXTENSIONS = {".txt"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# Statistical testing defaults
DEFAULT_ALPHA = 0.05  # significance threshold
DEFAULT_N_PERMUTATIONS = 10_000  # for permutation testing

# Default emotions to test
DEFAULT_EMOTIONS = ["fear", "anger", "disgust", "sadness", "pity"]


def detect_modality(filepath: Path) -> str:
    """Detect stimulus modality from file extension.

    Returns one of: 'video', 'audio', 'text', 'image'.
    Raises ValueError for unsupported extensions.
    """
    ext = filepath.suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        return "video"
    elif ext in AUDIO_EXTENSIONS:
        return "audio"
    elif ext in TEXT_EXTENSIONS:
        return "text"
    elif ext in IMAGE_EXTENSIONS:
        return "image"
    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Supported: {VIDEO_EXTENSIONS | AUDIO_EXTENSIONS | TEXT_EXTENSIONS | IMAGE_EXTENSIONS}"
        )
