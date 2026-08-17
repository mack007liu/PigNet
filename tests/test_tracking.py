"""Tests for ByteTrack module."""

from src.detection.detector import PigDetector
from src.tracking.byte_tracker import ByteTracker, _iou


def test_iou_identical_boxes() -> None:
    box = (10.0, 10.0, 50.0, 50.0)
    assert _iou(box, box) == 1.0


def test_iou_disjoint_boxes() -> None:
    assert _iou((0, 0, 10, 10), (100, 100, 10, 10)) == 0.0


def test_tracker_assigns_ids(rgb_frame) -> None:
    detector = PigDetector(mock=True)
    tracker = ByteTracker(high_thresh=0.5)
    dets = detector.detect(rgb_frame)
    tracks = tracker.update(dets)
    assert len(tracks) >= 1
    assert all(t.track_id > 0 for t in tracks)


def test_tracker_persists_id(rgb_frame) -> None:
    detector = PigDetector(mock=True)
    tracker = ByteTracker(high_thresh=0.5)
    dets = detector.detect(rgb_frame)
    t1 = tracker.update(dets)
    t2 = tracker.update(dets)
    assert t1[0].track_id == t2[0].track_id


def test_tracker_reset(rgb_frame) -> None:
    detector = PigDetector(mock=True)
    tracker = ByteTracker(high_thresh=0.5)
    dets = detector.detect(rgb_frame)
    tracker.update(dets)
    tracker.reset()
    tracks = tracker.update(dets)
    assert tracks[0].track_id == 1
