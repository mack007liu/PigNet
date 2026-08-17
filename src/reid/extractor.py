"""Placeholder Re-ID feature extractor for individual pig identification."""

from typing import List, Optional

import numpy as np

from src.types import BBox, TrackResult


class ReIDExtractor:
    """
    Extract appearance embeddings for tracked pigs.

    Placeholder implementation returns normalized random vectors.
    Replace with a trained Re-ID backbone (e.g. OSNet, TransReID) in production.
    """

    def __init__(self, embedding_dim: int = 128, mock: bool = True) -> None:
        """
        Args:
            embedding_dim: Size of feature vector per pig.
            mock: Use deterministic mock features (for tests).
        """
        self.embedding_dim = embedding_dim
        self.mock = mock

    def extract(
        self,
        rgb_frame: np.ndarray,
        tracks: List[TrackResult],
    ) -> dict[int, np.ndarray]:
        """
        Extract Re-ID embeddings for each tracked bbox in the RGB frame.

        Args:
            rgb_frame: RGB/BGR image (H, W, 3).
            tracks: Current track results with bboxes.

        Returns:
            Mapping track_id -> embedding vector (embedding_dim,).
        """
        embeddings: dict[int, np.ndarray] = {}
        for track in tracks:
            if self.mock:
                # Deterministic mock: hash track_id into a unit vector
                rng = np.random.RandomState(track.track_id)
                vec = rng.randn(self.embedding_dim).astype(np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec /= norm
                embeddings[track.track_id] = vec
            else:
                # TODO: crop bbox, run backbone, return embedding
                raise NotImplementedError("Real Re-ID model not yet implemented")
        return embeddings

    def crop_bbox(self, image: np.ndarray, bbox: BBox) -> np.ndarray:
        """Crop image region for a COCO bbox, clamped to image bounds."""
        h, w = image.shape[:2]
        x, y, bw, bh = bbox
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(w, int(x + bw))
        y2 = min(h, int(y + bh))
        if x2 <= x1 or y2 <= y1:
            return np.zeros((1, 1, 3), dtype=image.dtype)
        return image[y1:y2, x1:x2]
