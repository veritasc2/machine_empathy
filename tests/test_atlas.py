"""Tests for brain atlas loading and vertex-to-region mapping."""

import numpy as np
import pytest

from ilumina.brain.atlas import (
    TOTAL_CORTICAL_VERTICES,
    VERTICES_PER_HEMISPHERE,
    AtlasInfo,
    get_region_vertex_mask,
    load_destrieux_atlas,
)


@pytest.fixture(scope="module")
def atlas():
    """Load atlas once for all tests in this module."""
    return load_destrieux_atlas()


class TestLoadAtlas:
    def test_vertex_count(self, atlas: AtlasInfo):
        assert atlas.n_vertices == TOTAL_CORTICAL_VERTICES

    def test_hemisphere_balance(self, atlas: AtlasInfo):
        left_count = (atlas.hemisphere_labels == "L").sum()
        right_count = (atlas.hemisphere_labels == "R").sum()
        assert left_count == VERTICES_PER_HEMISPHERE
        assert right_count == VERTICES_PER_HEMISPHERE

    def test_labels_not_empty(self, atlas: AtlasInfo):
        assert len(atlas.labels) > 0
        assert atlas.n_regions > 0

    def test_vertex_labels_shape(self, atlas: AtlasInfo):
        assert atlas.vertex_labels.shape == (TOTAL_CORTICAL_VERTICES,)


class TestRegionMask:
    def test_valid_region(self, atlas: AtlasInfo):
        # Use first non-background label
        region = atlas.labels[1] if len(atlas.labels) > 1 else atlas.labels[0]
        mask = get_region_vertex_mask(atlas, region)
        assert mask.shape == (TOTAL_CORTICAL_VERTICES,)
        assert mask.dtype == bool

    def test_invalid_region_raises(self, atlas: AtlasInfo):
        with pytest.raises(ValueError, match="not found"):
            get_region_vertex_mask(atlas, "NonExistentRegion_XYZ")

    def test_hemisphere_filter(self, atlas: AtlasInfo):
        region = atlas.labels[1] if len(atlas.labels) > 1 else atlas.labels[0]
        left_mask = get_region_vertex_mask(atlas, region, hemisphere="L")
        right_mask = get_region_vertex_mask(atlas, region, hemisphere="R")
        both_mask = get_region_vertex_mask(atlas, region)

        # Left + right should equal bilateral
        assert (left_mask | right_mask).sum() == both_mask.sum()
        # No overlap between hemispheres
        assert (left_mask & right_mask).sum() == 0
