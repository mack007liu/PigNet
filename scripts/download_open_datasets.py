"""Download and organize open pig detection datasets (Roboflow / HuggingFace)."""

import argparse
import json
from pathlib import Path


def download_roboflow_dataset(
    workspace: str,
    project: str,
    version: int,
    api_key: str,
    output_dir: Path,
) -> Path:
    """
    Download a Roboflow dataset in YOLO/COCO format.

    Requires roboflow package and API key. Placeholder for scaffold.
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        raise ImportError(
            "Install roboflow for dataset download: pip install roboflow"
        )

    rf = Roboflow(api_key=api_key)
    dataset = rf.workspace(workspace).project(project).version(version).download(
        "yolov8", location=str(output_dir)
    )
    return Path(dataset.location)


def download_huggingface_dataset(
    dataset_id: str,
    output_dir: Path,
    split: str = "train",
) -> Path:
    """
    Download images from a HuggingFace dataset hub entry.

    Placeholder scaffold; customize for target pig dataset.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "Install datasets for HuggingFace download: pip install datasets"
        )

    ds = load_dataset(dataset_id, split=split)
    out = output_dir / "hf" / dataset_id.replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    meta = {"dataset_id": dataset_id, "split": split, "num_rows": len(ds)}
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download open pig detection datasets")
    parser.add_argument(
        "--source",
        choices=["roboflow", "huggingface"],
        default="huggingface",
    )
    parser.add_argument("--output", type=str, default="data/raw/rgb")
    parser.add_argument("--roboflow-workspace", type=str, default="")
    parser.add_argument("--roboflow-project", type=str, default="")
    parser.add_argument("--roboflow-version", type=int, default=1)
    parser.add_argument("--roboflow-api-key", type=str, default="")
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default="",
        help="HuggingFace dataset id, e.g. user/pig-detection",
    )
    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "roboflow":
        if not args.roboflow_api_key:
            print("Roboflow download requires --roboflow-api-key")
            return
        path = download_roboflow_dataset(
            args.roboflow_workspace,
            args.roboflow_project,
            args.roboflow_version,
            args.roboflow_api_key,
            output_dir,
        )
        print(f"Roboflow dataset saved to {path}")
    else:
        if not args.hf_dataset:
            print(
                "Provide --hf-dataset or edit script with a known pig detection dataset id."
            )
            print("Example: python scripts/download_open_datasets.py --hf-dataset user/pigs")
            return
        path = download_huggingface_dataset(args.hf_dataset, output_dir)
        print(f"HuggingFace manifest saved to {path}")


if __name__ == "__main__":
    main()
