"""RGB-thermal stereo calibration using checkerboard (homography estimation)."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def find_checkerboard_corners(
    image: np.ndarray,
    pattern_size: tuple[int, int],
) -> np.ndarray | None:
    """Detect checkerboard inner corners; returns (N, 1, 2) float32 or None."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners


def estimate_homography(
    rgb_corners: np.ndarray,
    thermal_corners: np.ndarray,
) -> np.ndarray:
    """Estimate homography mapping RGB points to thermal points."""
    h, _ = cv2.findHomography(rgb_corners, thermal_corners, cv2.RANSAC, 5.0)
    if h is None:
        raise RuntimeError("Homography estimation failed")
    return h


def calibrate_from_image_pairs(
    rgb_dir: Path,
    thermal_dir: Path,
    pattern_size: tuple[int, int],
    output_path: Path,
) -> np.ndarray:
    """
    Pair-wise checkerboard calibration from synchronized image folders.

    Uses filenames sorted lexicographically as pairs.
    """
    rgb_files = sorted(rgb_dir.glob("*.jpg")) + sorted(rgb_dir.glob("*.png"))
    thermal_files = sorted(thermal_dir.glob("*.jpg")) + sorted(thermal_dir.glob("*.png"))
    if not rgb_files or not thermal_files:
        raise FileNotFoundError("No calibration images found in rgb/thermal dirs")

    pair_count = min(len(rgb_files), len(thermal_files))
    all_rgb_pts: list[np.ndarray] = []
    all_thermal_pts: list[np.ndarray] = []

    for i in range(pair_count):
        rgb_img = cv2.imread(str(rgb_files[i]))
        thermal_img = cv2.imread(str(thermal_files[i]))
        if rgb_img is None or thermal_img is None:
            continue
        rgb_c = find_checkerboard_corners(rgb_img, pattern_size)
        thermal_c = find_checkerboard_corners(thermal_img, pattern_size)
        if rgb_c is None or thermal_c is None:
            continue
        all_rgb_pts.append(rgb_c.reshape(-1, 2))
        all_thermal_pts.append(thermal_c.reshape(-1, 2))

    if not all_rgb_pts:
        raise RuntimeError("No valid checkerboard pairs detected")

    rgb_pts = np.vstack(all_rgb_pts)
    thermal_pts = np.vstack(all_thermal_pts)
    homography = estimate_homography(rgb_pts, thermal_pts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, homography)
    meta = {
        "pattern_size": list(pattern_size),
        "num_corners": len(rgb_pts),
        "homography_path": str(output_path),
    }
    with open(output_path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return homography


def main() -> None:
    parser = argparse.ArgumentParser(description="RGB-thermal checkerboard calibration")
    parser.add_argument("--rgb-dir", type=str, default="data/calibration/rgb")
    parser.add_argument("--thermal-dir", type=str, default="data/calibration/thermal")
    parser.add_argument("--pattern-cols", type=int, default=9)
    parser.add_argument("--pattern-rows", type=int, default=6)
    parser.add_argument(
        "--output",
        type=str,
        default="data/calibration/homography.npy",
    )
    args = parser.parse_args()

    h = calibrate_from_image_pairs(
        Path(args.rgb_dir),
        Path(args.thermal_dir),
        (args.pattern_cols, args.pattern_rows),
        Path(args.output),
    )
    print(f"Homography saved to {args.output}")
    print(h)


if __name__ == "__main__":
    main()
