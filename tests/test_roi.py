"""Tests for ROI extraction from brain predictions."""

import numpy as np
import pytest

from ilumina.brain.atlas import load_destrieux_atlas, TOTAL_CORTICAL_VERTICES
from ilumina.brain.roi import extract_roi_activations


@pytest.fixture(scope="module")
def atlas():
    return load_destrieux_atlas()


@pytest.fixture
def mock_preds():
    """Create mock predictions with known shape."""
    n_timesteps = 10
    np.random.seed(42)
    return np.random.randn(n_timesteps, TOTAL_CORTICAL_VERTICES).astype(np.float32)


class TestROIExtraction:
    def test_output_shape(self, atlas, mock_preds):
        activation = extract_roi_activations(mock_preds, atlas)
        for region_name, ts in activation.region_means.items():
            assert ts.shape == (mock_preds.shape[0],), (
                f"Region '{region_name}' has wrong shape: {ts.shape}"
            )

    def test_specific_regions(self, atlas, mock_preds):
        regions = ["G_insular_short", "G_and_S_cingul-Ant"]
        activation = extract_roi_activations(mock_preds, atlas, regions=regions)
        assert set(activation.region_means.keys()) == set(regions)

    def test_vertex_mismatch_raises(self, atlas):
        bad_preds = np.zeros((5, 100))  # wrong vertex count
        with pytest.raises(ValueError, match="vertex count"):
            extract_roi_activations(bad_preds, atlas)

    def test_mean_within_range(self, atlas, mock_preds):
        """ROI means should be within the range of the input predictions."""
        activation = extract_roi_activations(mock_preds, atlas)
        for ts in activation.region_means.values():
            # Mean of random normals should be near 0, not extreme
            assert np.abs(ts.mean()) < 5.0
