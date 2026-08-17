"""End-to-end inference on image, video, or camera stream."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.config import load_config
from src.anomaly.detector import AnomalyDetector
from src.detection.detector import PigDetector
from src.pipeline.monitor import PigMonitorPipeline
from src.thermal_fusion.fusion import ThermalFusion
from src.tracking.byte_tracker import ByteTracker


def load_homography(path: str | None) -> np.ndarray:
    """Load homography from .npy or return identity."""
    if path and Path(path).exists():
        return np.load(path)
    return np.eye(3, dtype=np.float64)


def build_pipeline(config_path: str | None, mock: bool) -> PigMonitorPipeline:
    cfg = load_config(config_path)
    det_cfg = cfg.get("detection", {})
    track_cfg = cfg.get("tracking", {})
    thermal_cfg = cfg.get("thermal_fusion", {})
    anomaly_cfg = cfg.get("anomaly", {})

    homography = load_homography(thermal_cfg.get("homography_path"))

    if mock:
        return PigMonitorPipeline(mock=True, homography_matrix=homography)

    detector = PigDetector(
        model_path=det_cfg.get("model_path"),
        conf_threshold=det_cfg.get("conf_threshold", 0.25),
        iou_threshold=det_cfg.get("iou_threshold", 0.45),
        mock=False,
    )
    tracker = ByteTracker(
        high_thresh=track_cfg.get("high_thresh", 0.5),
        low_thresh=track_cfg.get("low_thresh", 0.1),
        match_thresh=track_cfg.get("match_thresh", 0.3),
        max_lost=track_cfg.get("max_lost", 30),
    )
    fusion = ThermalFusion(
        temp_min=thermal_cfg.get("temp_min", 20.0),
        temp_max=thermal_cfg.get("temp_max", 45.0),
    )
    anomaly = AnomalyDetector(
        ambient_temp=anomaly_cfg.get("ambient_temp", 25.0),
        absolute_threshold=anomaly_cfg.get("absolute_threshold", 40.0),
        delta_threshold=anomaly_cfg.get("delta_threshold", 12.0),
    )
    return PigMonitorPipeline(
        detector=detector,
        tracker=tracker,
        thermal_fusion=fusion,
        anomaly_detector=anomaly,
        homography_matrix=homography,
        mock=False,
    )


def run_on_image(
    pipeline: PigMonitorPipeline,
    rgb_path: str,
    thermal_path: str,
) -> list:
    rgb = cv2.imread(rgb_path)
    thermal = cv2.imread(thermal_path, cv2.IMREAD_UNCHANGED)
    if rgb is None or thermal is None:
        raise FileNotFoundError("Could not read rgb or thermal image")
    return pipeline.run(rgb, thermal)


def run_on_video(
    pipeline: PigMonitorPipeline,
    rgb_path: str,
    thermal_path: str,
) -> None:
    cap_rgb = cv2.VideoCapture(rgb_path)
    cap_thermal = cv2.VideoCapture(thermal_path)
    if not cap_rgb.isOpened() or not cap_thermal.isOpened():
        raise RuntimeError("Failed to open video streams")

    pipeline.reset_tracker()
    while True:
        ret_r, rgb = cap_rgb.read()
        ret_t, thermal = cap_thermal.read()
        if not ret_r or not ret_t:
            break
        results = pipeline.run(rgb, thermal)
        for r in results:
            tag = "ANOMALY" if r.is_anomaly else "OK"
            print(
                f"track={r.track_id} conf={r.confidence:.2f} "
                f"temp_max={r.temperature.max_temp:.1f} [{tag}]"
            )

    cap_rgb.release()
    cap_thermal.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="PigNet end-to-end inference")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--rgb", type=str, required=True, help="RGB image or video path")
    parser.add_argument("--thermal", type=str, required=True, help="Thermal image or video path")
    parser.add_argument("--video", action="store_true", help="Treat inputs as video files")
    parser.add_argument("--mock", action="store_true", help="Use mock detector (no weights)")
    args = parser.parse_args()

    pipeline = build_pipeline(args.config, mock=args.mock)

    if args.video:
        run_on_video(pipeline, args.rgb, args.thermal)
    else:
        results = run_on_image(pipeline, args.rgb, args.thermal)
        for r in results:
            print(
                {
                    "track_id": r.track_id,
                    "bbox": r.bbox,
                    "confidence": r.confidence,
                    "mean_temp": r.temperature.mean_temp,
                    "max_temp": r.temperature.max_temp,
                    "is_anomaly": r.is_anomaly,
                }
            )


if __name__ == "__main__":
    main()
