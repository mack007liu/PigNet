"""RGB-thermal registration and temperature extraction via homography."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.types import BBox, TemperatureReading, TrackResult

# Relative keypoint offsets within bbox (fraction of w/h from top-left).
# ear_root: upper-left region; eye_area: upper-center (pig face).
DEFAULT_KEYPOINT_OFFSETS: Dict[str, Tuple[float, float]] = {
    "ear_root": (0.15, 0.20),
    "eye_area": (0.50, 0.25),
}


class ThermalFusion:
    """
    Map RGB detections to thermal image coordinates and extract temperature stats.

    Uses a homography matrix H (3x3) such that thermal_pt ~ H * rgb_pt.
    Thermal frames may be single-channel temperature (float) or pseudo-color uint8;
    uint8 is scaled to a configurable temperature range for scaffold testing.
    """

    def __init__(
        self,
        temp_min: float = 20.0,
        temp_max: float = 45.0,
        keypoint_offsets: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> None:
        """
        Args:
            temp_min: Minimum temperature (°C) mapped to pixel value 0 (uint8 mode).
            temp_max: Maximum temperature (°C) mapped to pixel value 255.
            keypoint_offsets: Named relative (fx, fy) positions inside each bbox.
        """
        self.temp_min = temp_min
        self.temp_max = temp_max
        self.keypoint_offsets = keypoint_offsets or dict(DEFAULT_KEYPOINT_OFFSETS)

    def map_point(
        self,
        rgb_point: Tuple[float, float],
        homography: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Map a single RGB image point to thermal image coordinates.

        Args:
            rgb_point: (x, y) in RGB pixel space.
            homography: 3x3 homography matrix (RGB -> thermal).

        Returns:
            (x, y) in thermal pixel space.
        """
        pt = np.array([[rgb_point]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, homography)
        return float(mapped[0, 0, 0]), float(mapped[0, 0, 1])

    def map_bbox(
        self,
        rgb_bbox: BBox,
        homography: np.ndarray,
    ) -> Tuple[int, int, int, int]:
        """
        Map RGB COCO bbox corners to thermal space and return axis-aligned bounds.

        Args:
            rgb_bbox: (x, y, w, h) in RGB space.
            homography: 3x3 homography matrix.

        Returns:
            (x1, y1, x2, y2) integer bounds in thermal image (exclusive x2,y2).
        """
        x, y, w, h = rgb_bbox
        corners = np.array(
            [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            dtype=np.float32,
        )
        mapped = cv2.perspectiveTransform(corners.reshape(1, 4, 2), homography)
        pts = mapped[0]
        x1 = int(np.floor(np.min(pts[:, 0])))
        y1 = int(np.floor(np.min(pts[:, 1])))
        x2 = int(np.ceil(np.max(pts[:, 0])))
        y2 = int(np.ceil(np.max(pts[:, 1])))
        return x1, y1, x2, y2

    def pixel_to_temperature(self, pixel_value: float) -> float:
        """Convert thermal pixel value to temperature in °C."""
        if self.temp_max <= self.temp_min:
            return self.temp_min
        ratio = pixel_value / 255.0
        return self.temp_min + ratio * (self.temp_max - self.temp_min)

    def _read_thermal_array(self, thermal_frame: np.ndarray) -> np.ndarray:
        """Normalize thermal frame to float temperature map (H, W)."""
        if thermal_frame.dtype == np.float32 or thermal_frame.dtype == np.float64:
            return thermal_frame.astype(np.float32)
        if thermal_frame.ndim == 3:
            gray = cv2.cvtColor(thermal_frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = thermal_frame
        temps = self.temp_min + (gray.astype(np.float32) / 255.0) * (
            self.temp_max - self.temp_min
        )
        return temps

    def extract_region_stats(
        self,
        thermal_frame: np.ndarray,
        thermal_bbox: Tuple[int, int, int, int],
    ) -> Tuple[float, float]:
        """
        Compute mean and max temperature in a thermal region.

        Args:
            thermal_frame: Thermal image (float temps or uint8).
            thermal_bbox: (x1, y1, x2, y2) bounds.

        Returns:
            (mean_temp, max_temp) in °C.
        """
        temps = self._read_thermal_array(thermal_frame)
        h, w = temps.shape[:2]
        x1, y1, x2, y2 = thermal_bbox
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return 0.0, 0.0
        region = temps[y1:y2, x1:x2]
        return float(np.mean(region)), float(np.max(region))

    def extract_keypoint_temperatures(
        self,
        rgb_bbox: BBox,
        thermal_frame: np.ndarray,
        homography: np.ndarray,
    ) -> Dict[str, float]:
        """
        Sample temperature at anatomical keypoints inside the pig bbox.

        Keypoints are defined as fractions of bbox width/height from top-left.
        """
        x, y, w, h = rgb_bbox
        temps_map = self._read_thermal_array(thermal_frame)
        th, tw = temps_map.shape[:2]
        keypoint_temps: Dict[str, float] = {}

        for name, (fx, fy) in self.keypoint_offsets.items():
            rgb_pt = (x + fx * w, y + fy * h)
            tx, ty = self.map_point(rgb_pt, homography)
            ix, iy = int(round(tx)), int(round(ty))
            if 0 <= ix < tw and 0 <= iy < th:
                keypoint_temps[name] = float(temps_map[iy, ix])
            else:
                keypoint_temps[name] = 0.0
        return keypoint_temps

    def extract_temperatures(
        self,
        track_results: List[TrackResult],
        thermal_frame: np.ndarray,
        homography_matrix: np.ndarray,
    ) -> List[TemperatureReading]:
        """
        Extract per-pig temperature readings from thermal frame.

        Args:
            track_results: Tracked pigs with RGB-space bboxes.
            thermal_frame: Aligned or registered thermal image.
            homography_matrix: 3x3 RGB->thermal homography.

        Returns:
            List of TemperatureReading per track_id.
        """
        readings: List[TemperatureReading] = []
        for track in track_results:
            thermal_bbox = self.map_bbox(track.bbox, homography_matrix)
            mean_temp, max_temp = self.extract_region_stats(
                thermal_frame, thermal_bbox
            )
            keypoint_temps = self.extract_keypoint_temperatures(
                track.bbox, thermal_frame, homography_matrix
            )
            readings.append(
                TemperatureReading(
                    track_id=track.track_id,
                    mean_temp=mean_temp,
                    max_temp=max_temp,
                    keypoint_temps=keypoint_temps,
                )
            )
        return readings
