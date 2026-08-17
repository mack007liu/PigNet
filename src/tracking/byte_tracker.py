"""ByteTrack-style multi-object tracker for pig detections."""

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.types import BBox, Detection, TrackResult


def _iou(box_a: BBox, box_b: BBox) -> float:
    """Compute IoU between two COCO bboxes (x, y, w, h)."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    union = aw * ah + bw * bh - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


class _Track:
    """Internal track state for ByteTracker."""

    def __init__(self, track_id: int, detection: Detection) -> None:
        self.track_id = track_id
        self.bbox = detection.bbox
        self.confidence = detection.confidence
        self.category_id = detection.category_id
        self.lost_count = 0


class ByteTracker:
    """
    Simplified ByteTrack multi-object tracker.

    Associates high-confidence detections first, then low-confidence recoveries,
    using greedy IoU matching. Suitable for scaffold; replace with full ByteTrack
    (Kalman + LAP) for production.
    """

    def __init__(
        self,
        high_thresh: float = 0.5,
        low_thresh: float = 0.1,
        match_thresh: float = 0.3,
        max_lost: int = 30,
    ) -> None:
        """
        Args:
            high_thresh: Detections above this confidence are primary matches.
            low_thresh: Detections between low and high are used for recovery.
            match_thresh: Minimum IoU to match detection to track.
            max_lost: Frames before a lost track is removed.
        """
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.max_lost = max_lost
        self._tracks: Dict[int, _Track] = {}
        self._next_id = 1

    def update(self, detections: List[Detection]) -> List[TrackResult]:
        """
        Update tracks with new detections for the current frame.

        Args:
            detections: List of Detection from the detector.

        Returns:
            List of TrackResult with stable track_id per pig.
        """
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [
            d for d in detections
            if self.low_thresh <= d.confidence < self.high_thresh
        ]

        matched_track_ids: set[int] = set()
        unmatched_high: List[Detection] = list(high_dets)

        # First association: high-confidence detections
        for track_id, track in list(self._tracks.items()):
            best_iou = 0.0
            best_det: Optional[Detection] = None
            best_idx = -1
            for idx, det in enumerate(unmatched_high):
                iou = _iou(track.bbox, det.bbox)
                if iou >= self.match_thresh and iou > best_iou:
                    best_iou = iou
                    best_det = det
                    best_idx = idx
            if best_det is not None:
                track.bbox = best_det.bbox
                track.confidence = best_det.confidence
                track.category_id = best_det.category_id
                track.lost_count = 0
                matched_track_ids.add(track_id)
                unmatched_high.pop(best_idx)

        # Second association: low-confidence recovery
        for track_id, track in list(self._tracks.items()):
            if track_id in matched_track_ids:
                continue
            best_iou = 0.0
            best_det: Optional[Detection] = None
            best_idx = -1
            for idx, det in enumerate(low_dets):
                iou = _iou(track.bbox, det.bbox)
                if iou >= self.match_thresh and iou > best_iou:
                    best_iou = iou
                    best_det = det
                    best_idx = idx
            if best_det is not None:
                track.bbox = best_det.bbox
                track.confidence = best_det.confidence
                track.category_id = best_det.category_id
                track.lost_count = 0
                matched_track_ids.add(track_id)
                low_dets.pop(best_idx)

        # Create new tracks for unmatched high-confidence detections
        for det in unmatched_high:
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _Track(tid, det)
            matched_track_ids.add(tid)

        # Increment lost count for unmatched tracks
        for track_id, track in list(self._tracks.items()):
            if track_id not in matched_track_ids:
                track.lost_count += 1
                if track.lost_count > self.max_lost:
                    del self._tracks[track_id]

        return [
            TrackResult(
                track_id=t.track_id,
                bbox=t.bbox,
                confidence=t.confidence,
                category_id=t.category_id,
            )
            for t in self._tracks.values()
        ]

    def reset(self) -> None:
        """Clear all tracks (e.g. new video sequence)."""
        self._tracks.clear()
        self._next_id = 1
