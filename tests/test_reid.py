"""Tests for Re-ID module."""

import numpy as np

from src.detection.detector import PigDetector
from src.reid.extractor import ReIDExtractor
from src.tracking.byte_tracker import ByteTracker


def test_reid_mock_embeddings(rgb_frame) -> None:
    detector = PigDetector(mock=True)
    tracker = ByteTracker(high_thresh=0.5)
    tracks = tracker.update(detector.detect(rgb_frame))

    extractor = ReIDExtractor(embedding_dim=64, mock=True)
    embeddings = extractor.extract(rgb_frame, tracks)

    assert len(embeddings) == len(tracks)
    for tid, vec in embeddings.items():
        assert tid == tracks[0].track_id if len(tracks) == 1 else tid in {t.track_id for t in tracks}
        assert vec.shape == (64,)
        assert np.isclose(np.linalg.norm(vec), 1.0)


def test_crop_bbox(rgb_frame) -> None:
    extractor = ReIDExtractor(mock=True)
    crop = extractor.crop_bbox(rgb_frame, (100, 100, 50, 50))
    assert crop.shape[0] == 50 and crop.shape[1] == 50
