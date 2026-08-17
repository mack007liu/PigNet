"""Shared pytest fixtures."""

import numpy as np
import pytest


@pytest.fixture
def rgb_frame() -> np.ndarray:
    """Synthetic 640x480 RGB frame."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def thermal_frame() -> np.ndarray:
    """Synthetic thermal frame with elevated center (high temp)."""
    frame = np.full((480, 640), 128, dtype=np.uint8)
    frame[200:280, 280:360] = 220  # hot region ~39°C at default scale
    return frame


@pytest.fixture
def identity_homography() -> np.ndarray:
    return np.eye(3, dtype=np.float64)
