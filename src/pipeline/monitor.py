"""PigMonitorPipeline: orchestrates detection, tracking, thermal fusion, and anomaly."""

from typing import List, Optional

import numpy as np

from src.anomaly.detector import AnomalyDetector
from src.detection.detector import PigDetector
from src.reid.extractor import ReIDExtractor
from src.thermal_fusion.fusion import ThermalFusion
from src.tracking.byte_tracker import ByteTracker
from src.types import AnomalyResult, Detection, PipelineResult, TemperatureReading, TrackResult


class PigMonitorPipeline:
    """
    End-to-end pipeline for pig monitoring with RGB + thermal cameras.

    Steps: detect -> track -> (optional Re-ID) -> extract temperature -> anomaly check.
    All sub-modules are injectable for testing and algorithm swaps.
    """

    def __init__(
        self,
        detector: Optional[PigDetector] = None,
        tracker: Optional[ByteTracker] = None,
        thermal_fusion: Optional[ThermalFusion] = None,
        anomaly_detector: Optional[AnomalyDetector] = None,
        reid_extractor: Optional[ReIDExtractor] = None,
        homography_matrix: Optional[np.ndarray] = None,
        mock: bool = True,
    ) -> None:
        """
        Args:
            detector: YOLOv8 pig detector.
            tracker: ByteTrack instance.
            thermal_fusion: RGB-thermal fusion module.
            anomaly_detector: Temperature anomaly rules/model.
            reid_extractor: Optional Re-ID module (not required for run()).
            homography_matrix: 3x3 RGB->thermal homography; identity if None.
            mock: If True, use mock detector and default components.
        """
        self.mock = mock
        self.detector = detector or PigDetector(mock=mock)
        self.tracker = tracker or ByteTracker()
        self.thermal_fusion = thermal_fusion or ThermalFusion()
        self.anomaly_detector = anomaly_detector or AnomalyDetector()
        self.reid_extractor = reid_extractor

        if homography_matrix is not None:
            self.homography_matrix = homography_matrix.astype(np.float64)
        else:
            self.homography_matrix = np.eye(3, dtype=np.float64)

    def detect_pigs(self, rgb_frame: np.ndarray) -> List[Detection]:
        """Run pig detection on RGB frame."""
        return self.detector.detect(rgb_frame)

    def track_pigs(self, detections: List[Detection]) -> List[TrackResult]:
        """Associate detections with track IDs."""
        return self.tracker.update(detections)

    def extract_temperature(
        self,
        track_results: List[TrackResult],
        thermal_frame: np.ndarray,
        homography_matrix: Optional[np.ndarray] = None,
    ) -> List[TemperatureReading]:
        """Map tracks to thermal image and extract temperature stats."""
        h = homography_matrix if homography_matrix is not None else self.homography_matrix
        return self.thermal_fusion.extract_temperatures(
            track_results, thermal_frame, h
        )

    def check_anomaly(
        self,
        temperature_readings: List[TemperatureReading],
    ) -> List[AnomalyResult]:
        """Return anomaly results for pigs exceeding thresholds."""
        return self.anomaly_detector.check_batch(temperature_readings)

    def run(
        self,
        rgb_frame: np.ndarray,
        thermal_frame: np.ndarray,
        homography_matrix: Optional[np.ndarray] = None,
    ) -> List[PipelineResult]:
        """
        Full inference: detection, tracking, temperature, anomaly flagging.

        Args:
            rgb_frame: RGB/BGR image (H, W, 3).
            thermal_frame: Thermal image (H, W) or (H, W, 3).
            homography_matrix: Optional override for RGB->thermal mapping.

        Returns:
            List of PipelineResult per tracked pig with bbox, temp, anomaly flag.
        """
        h = homography_matrix if homography_matrix is not None else self.homography_matrix

        detections = self.detect_pigs(rgb_frame)
        tracks = self.track_pigs(detections)

        if self.reid_extractor is not None:
            self.reid_extractor.extract(rgb_frame, tracks)

        temp_readings = self.extract_temperature(tracks, thermal_frame, h)
        anomaly_results = self.anomaly_detector.check_batch(temp_readings)

        anomaly_map = {a.track_id: a for a in anomaly_results}

        results: List[PipelineResult] = []
        temp_map = {t.track_id: t for t in temp_readings}
        track_map = {t.track_id: t for t in tracks}

        for track_id, track in track_map.items():
            temp = temp_map.get(track_id)
            if temp is None:
                continue
            anomaly = anomaly_map.get(track_id)
            is_anomaly = anomaly.is_anomaly if anomaly else False
            score = anomaly.score if anomaly else 0.0
            results.append(
                PipelineResult(
                    track_id=track_id,
                    bbox=track.bbox,
                    confidence=track.confidence,
                    temperature=temp,
                    is_anomaly=is_anomaly,
                    anomaly_score=score,
                )
            )
        return results

    def reset_tracker(self) -> None:
        """Reset tracker state (new video / session)."""
        self.tracker.reset()
