"""YOLOv8-based pig detector with COCO-style output."""

from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from src.types import BBox, Detection

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[misc, assignment]


class PigDetector:
    """
    Pig detector using Ultralytics YOLOv8.

    Outputs detections in COCO format: bbox (x, y, w, h) + confidence.
    Supports fine-tuning from pretrained weights and mock mode for testing.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        mock: bool = False,
    ) -> None:
        """
        Args:
            model_path: Path to YOLO weights (.pt). Uses yolov8n.pt if None.
            conf_threshold: Minimum confidence for detections.
            iou_threshold: NMS IoU threshold.
            mock: If True, skip model loading and return synthetic detections.
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.mock = mock
        self._model: Optional[object] = None

        if not mock:
            if YOLO is None:
                raise ImportError("ultralytics is required. Install with: pip install ultralytics")
            weights = model_path or "yolov8n.pt"
            self._model = YOLO(weights)

    def detect(self, rgb_frame: np.ndarray) -> List[Detection]:
        """
        Run detection on an RGB frame.

        Args:
            rgb_frame: BGR or RGB image (H, W, 3), uint8.

        Returns:
            List of Detection objects with COCO bbox and confidence.
        """
        if self.mock:
            return self._mock_detect(rgb_frame)

        if self._model is None:
            raise RuntimeError("Model not loaded")

        results = self._model.predict(
            rgb_frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )
        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                x1, y1, x2, y2 = xyxy
                bbox: BBox = (float(x1), float(y1), float(x2 - x1), float(y2 - y1))
                detections.append(
                    Detection(bbox=bbox, confidence=conf, category_id=cls_id)
                )
        return detections

    def train(
        self,
        data_yaml: Union[str, Path],
        epochs: int = 50,
        imgsz: int = 640,
        batch: int = 16,
        project: str = "runs/detect",
        name: str = "pig_detect",
    ) -> str:
        """
        Fine-tune detector on a COCO-format dataset (via YOLO data yaml).

        Args:
            data_yaml: Path to dataset config (classes, train/val paths).
            epochs: Training epochs.
            imgsz: Input image size.
            batch: Batch size.
            project: Output project directory.
            name: Run name.

        Returns:
            Path to best weights file.
        """
        if self.mock or self._model is None:
            raise RuntimeError("Cannot train in mock mode or without a loaded model")

        train_result = self._model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            project=project,
            name=name,
        )
        best_weights = Path(project) / name / "weights" / "best.pt"
        if best_weights.exists():
            return str(best_weights)
        return str(train_result)

    def _mock_detect(self, rgb_frame: np.ndarray) -> List[Detection]:
        """Return a fixed synthetic detection for unit tests."""
        h, w = rgb_frame.shape[:2]
        cx, cy = w // 2, h // 2
        bw, bh = w // 4, h // 4
        x = float(cx - bw // 2)
        y = float(cy - bh // 2)
        return [
            Detection(
                bbox=(x, y, float(bw), float(bh)),
                confidence=0.9,
                category_id=1,
            )
        ]
