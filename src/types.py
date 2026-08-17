"""Shared data types for PigNet pipeline modules."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Bounding box in COCO format: (x, y, width, height) in pixel coordinates.
BBox = Tuple[float, float, float, float]


@dataclass
class Detection:
    """Single-object detection result in COCO-style format."""

    bbox: BBox
    confidence: float
    category_id: int = 1  # default: pig


@dataclass
class TrackResult:
    """Tracked pig with persistent identity across frames."""

    track_id: int
    bbox: BBox
    confidence: float
    category_id: int = 1


@dataclass
class TemperatureReading:
    """Temperature statistics extracted from thermal image for one tracked pig."""

    track_id: int
    mean_temp: float
    max_temp: float
    keypoint_temps: Dict[str, float] = field(default_factory=dict)


@dataclass
class AnomalyResult:
    """Anomaly assessment for one pig."""

    track_id: int
    body_temp: float
    ambient_temp: float
    is_anomaly: bool
    score: float = 0.0
    reason: str = ""


@dataclass
class PipelineResult:
    """End-to-end inference result for one tracked pig."""

    track_id: int
    bbox: BBox
    confidence: float
    temperature: TemperatureReading
    is_anomaly: bool
    anomaly_score: float = 0.0
