"""ROI (Region of Interest) extraction from TRIBE v2 predictions.

Takes (n_timesteps, n_vertices) brain predictions and the Destrieux atlas,
and returns (n_timesteps, n_regions) mean activation per region.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ilumina.brain.atlas import AtlasInfo, get_region_vertex_mask

logger = logging.getLogger(__name__)


@dataclass
class ROIActivation:
    """Per-region activation extracted from brain predictions."""

    region_means: dict[str, np.ndarray]  # region_name -> (n_timesteps,)
    n_timesteps: int
    atlas_info: AtlasInfo


def extract_roi_activations(
    preds: np.ndarray,
    atlas: AtlasInfo,
    regions: list[str] | None = None,
) -> ROIActivation:
    """Extract mean activation per Destrieux region from TRIBE v2 predictions.

    Args:
        preds: Brain predictions, shape (n_timesteps, n_vertices).
        atlas: Loaded Destrieux atlas.
        regions: Optional list of specific region names to extract.
                 If None, extracts all regions.

    Returns:
        ROIActivation with per-region mean timeseries.
    """
    n_timesteps, n_vertices = preds.shape

    if n_vertices != atlas.n_vertices:
        raise ValueError(
            f"Prediction vertex count ({n_vertices}) does not match "
            f"atlas vertex count ({atlas.n_vertices}). "
            f"Expected {atlas.n_vertices} (fsaverage5)."
        )

    if regions is None:
        regions = atlas.labels

    region_means: dict[str, np.ndarray] = {}

    for region_name in regions:
        mask = get_region_vertex_mask(atlas, region_name)
        n_verts = mask.sum()

        if n_verts == 0:
            logger.warning("Region '%s' has no vertices, skipping.", region_name)
            region_means[region_name] = np.zeros(n_timesteps)
            continue

        # Mean activation across vertices in this region, per timestep
        region_means[region_name] = preds[:, mask].mean(axis=1)

    logger.info(
        "Extracted ROI activations for %d regions across %d timesteps.",
        len(region_means),
        n_timesteps,
    )

    return ROIActivation(
        region_means=region_means,
        n_timesteps=n_timesteps,
        atlas_info=atlas,
    )


def extract_bilateral_roi(
    preds: np.ndarray,
    atlas: AtlasInfo,
    region_name: str,
) -> dict[str, np.ndarray]:
    """Extract activation for a region split by hemisphere.

    Returns:
        Dict with keys 'left', 'right', 'bilateral' (mean of both).
    """
    left_mask = get_region_vertex_mask(atlas, region_name, hemisphere="L")
    right_mask = get_region_vertex_mask(atlas, region_name, hemisphere="R")

    left_ts = preds[:, left_mask].mean(axis=1) if left_mask.sum() > 0 else np.zeros(preds.shape[0])
    right_ts = preds[:, right_mask].mean(axis=1) if right_mask.sum() > 0 else np.zeros(preds.shape[0])
    bilateral_ts = (left_ts + right_ts) / 2

    return {
        "left": left_ts,
        "right": right_ts,
        "bilateral": bilateral_ts,
    }
