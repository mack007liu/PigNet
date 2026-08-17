"""Tests for detection module."""

import numpy as np

from src.detection.detector import PigDetector
from src.types import Detection


def test_mock_detector_returns_coco_bbox(rgb_frame: np.ndarray) -> None:
    detector = PigDetector(mock=True)
    dets = detector.detect(rgb_frame)
    assert len(dets) == 1
    det = dets[0]
    assert isinstance(det, Detection)
    x, y, w, h = det.bbox
    assert w > 0 and h > 0
    assert det.confidence > 0
    assert det.category_id == 1


def test_mock_detection_centered(rgb_frame: np.ndarray) -> None:
    detector = PigDetector(mock=True)
    det = detector.detect(rgb_frame)[0]
    h, w = rgb_frame.shape[:2]
    cx = det.bbox[0] + det.bbox[2] / 2
    cy = det.bbox[1] + det.bbox[3] / 2
    assert abs(cx - w / 2) < 5
    assert abs(cy - h / 2) < 5
