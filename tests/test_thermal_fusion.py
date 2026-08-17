"""Tests for thermal fusion module."""

import numpy as np

from src.detection.detector import PigDetector
from src.thermal_fusion.fusion import ThermalFusion
from src.tracking.byte_tracker import ByteTracker


def test_map_point_identity(identity_homography) -> None:
    fusion = ThermalFusion()
    tx, ty = fusion.map_point((100.0, 200.0), identity_homography)
    assert abs(tx - 100.0) < 1.0
    assert abs(ty - 200.0) < 1.0


def test_extract_temperatures(rgb_frame, thermal_frame, identity_homography) -> None:
    detector = PigDetector(mock=True)
    tracker = ByteTracker(high_thresh=0.5)
    tracks = tracker.update(detector.detect(rgb_frame))

    fusion = ThermalFusion(temp_min=20.0, temp_max=45.0)
    readings = fusion.extract_temperatures(tracks, thermal_frame, identity_homography)

    assert len(readings) == len(tracks)
    reading = readings[0]
    assert reading.max_temp > reading.mean_temp
    assert "ear_root" in reading.keypoint_temps
    assert "eye_area" in reading.keypoint_temps


def test_hot_region_elevated_temp(rgb_frame, thermal_frame, identity_homography) -> None:
    detector = PigDetector(mock=True)
    tracks = ByteTracker(high_thresh=0.5).update(detector.detect(rgb_frame))
    fusion = ThermalFusion(temp_min=20.0, temp_max=45.0)
    reading = fusion.extract_temperatures(tracks, thermal_frame, identity_homography)[0]
    # Center detection should overlap hot patch
    assert reading.max_temp > 35.0
