"""Training entry point for YOLOv8 pig detection."""

import argparse
from pathlib import Path

from src.config import load_config
from src.detection.detector import PigDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pig detection model (YOLOv8)")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data", type=str, required=True, help="YOLO data.yaml path")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model", type=str, default=None, help="Base weights .pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    det_cfg = cfg.get("detection", {})
    model_path = args.model or det_cfg.get("model_path") or "yolov8n.pt"

    detector = PigDetector(
        model_path=model_path,
        conf_threshold=det_cfg.get("conf_threshold", 0.25),
        iou_threshold=det_cfg.get("iou_threshold", 0.45),
        mock=False,
    )
    best = detector.train(
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
    print(f"Training complete. Best weights: {best}")


if __name__ == "__main__":
    main()
