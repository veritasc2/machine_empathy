"""Destrieux surface atlas for fsaverage5 vertex-to-region mapping.

The Destrieux atlas provides 74 cortical regions per hemisphere on the
fsaverage5 surface mesh (10,242 vertices per hemisphere = 20,484 total).
This is the same surface space that TRIBE v2 predicts on, so no coordinate
transformation is needed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# Expected fsaverage5 vertex counts
VERTICES_PER_HEMISPHERE = 10_242
TOTAL_CORTICAL_VERTICES = VERTICES_PER_HEMISPHERE * 2


@dataclass
class AtlasInfo:
    """Container for loaded atlas data."""

    labels: list[str]  # region label strings (e.g., 'G_insular_short')
    label_ids: np.ndarray  # unique integer IDs corresponding to labels
    vertex_labels: np.ndarray  # shape (n_vertices,) — per-vertex region ID
    hemisphere_labels: np.ndarray  # shape (n_vertices,) — 'L' or 'R' per vertex
    n_regions: int
    n_vertices: int


def load_destrieux_atlas() -> AtlasInfo:
    """Load the Destrieux surface atlas in fsaverage5 space.

    Returns:
        AtlasInfo with per-vertex region labels for both hemispheres concatenated
        (left hemisphere first, then right hemisphere).
    """
    from nilearn.datasets import fetch_atlas_surf_destrieux

    logger.info("Loading Destrieux atlas (fsaverage5)...")
    destrieux = fetch_atlas_surf_destrieux()

    map_left = np.array(destrieux["map_left"])   # shape (10242,)
    map_right = np.array(destrieux["map_right"])  # shape (10242,)
    labels = [label.decode() if isinstance(label, bytes) else str(label)
              for label in destrieux["labels"]]

    assert map_left.shape[0] == VERTICES_PER_HEMISPHERE, (
        f"Expected {VERTICES_PER_HEMISPHERE} left vertices, got {map_left.shape[0]}"
    )
    assert map_right.shape[0] == VERTICES_PER_HEMISPHERE, (
        f"Expected {VERTICES_PER_HEMISPHERE} right vertices, got {map_right.shape[0]}"
    )

    # Concatenate hemispheres: left first, then right (matches TRIBE v2 output)
    vertex_labels = np.concatenate([map_left, map_right])

    # Track hemisphere per vertex
    hemisphere_labels = np.array(
        ["L"] * VERTICES_PER_HEMISPHERE + ["R"] * VERTICES_PER_HEMISPHERE
    )

    label_ids = np.unique(vertex_labels)

    logger.info(
        "Destrieux atlas loaded: %d labels, %d vertices (%d per hemisphere)",
        len(labels),
        len(vertex_labels),
        VERTICES_PER_HEMISPHERE,
    )

    return AtlasInfo(
        labels=labels,
        label_ids=label_ids,
        vertex_labels=vertex_labels,
        hemisphere_labels=hemisphere_labels,
        n_regions=len(labels),
        n_vertices=len(vertex_labels),
    )


def get_region_vertex_mask(
    atlas: AtlasInfo,
    region_name: str,
    hemisphere: str | None = None,
) -> np.ndarray:
    """Get a boolean mask for vertices belonging to a specific region.

    Args:
        atlas: Loaded AtlasInfo.
        region_name: Destrieux region label (e.g., 'G_insular_short').
        hemisphere: Optional 'L' or 'R' to restrict to one hemisphere.
                    If None, returns vertices from both hemispheres.

    Returns:
        Boolean array of shape (n_vertices,).
    """
    if region_name not in atlas.labels:
        raise ValueError(
            f"Region '{region_name}' not found in Destrieux atlas. "
            f"Available regions: {atlas.labels}"
        )

    region_id = atlas.labels.index(region_name)
    mask = atlas.vertex_labels == region_id

    if hemisphere is not None:
        hemisphere = hemisphere.upper()
        if hemisphere not in ("L", "R"):
            raise ValueError(f"hemisphere must be 'L' or 'R', got '{hemisphere}'")
        hemi_mask = atlas.hemisphere_labels == hemisphere
        mask = mask & hemi_mask

    return mask


def get_region_names() -> list[str]:
    """Return the list of Destrieux region names without loading the full atlas.

    Useful for validating emotion-to-ROI definitions.
    """
    from nilearn.datasets import fetch_atlas_surf_destrieux

    destrieux = fetch_atlas_surf_destrieux()
    return [label.decode() if isinstance(label, bytes) else str(label)
            for label in destrieux["labels"]]
