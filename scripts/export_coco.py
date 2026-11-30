"""
Export an ADMA YOLO-format dataset to Roboflow-style COCO JSON for RF-DETR.

The source dataset is read through adma.evaluator.load_dataset. The original
dataset is never modified.
"""

import argparse
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from PIL import Image

from adma.evaluator import load_dataset

SPLITS = (("train", "train"), ("val", "valid"), ("test", "test"))
ANNOTATION_FILE = "_annotations.coco.json"


def _categories(class_names: dict[int, str]) -> list[dict]:
    """Build ordered COCO categories with standard one-based category IDs."""
    expected_ids = list(range(len(class_names)))
    if sorted(class_names) != expected_ids:
        raise ValueError(
            f"Expected contiguous data.yaml class IDs 0..N-1, got {sorted(class_names)}"
        )

    return [
        {
            "id": class_id + 1,
            "name": class_names[class_id],
            "supercategory": "none",
        }
        for class_id in expected_ids
    ]


def _export_split(dataset, split_dir: Path, split_name: str) -> dict:
    """Copy images and write one COCO annotation file for a loaded split."""
    split_dir.mkdir(parents=True, exist_ok=True)

    categories = _categories(dataset.class_names)
    ground_truth_by_image = defaultdict(list)

    for detection in dataset.ground_truth:
        ground_truth_by_image[detection.image_id].append(detection)

    images = []
    annotations = []
    image_ids = {}

    for coco_image_id, (image_id, image_path) in enumerate(sorted(dataset.images.items()), start=1):
        if not image_path.is_file():
            raise FileNotFoundError(f"Dataset image is missing: {image_path}")

        relative_image = PurePosixPath(f"{image_id}{image_path.suffix}")
        if relative_image.is_absolute() or ".." in relative_image.parts:
            raise ValueError(f"Unsafe image ID for COCO export: {image_id!r}")

        destination = split_dir.joinpath(*relative_image.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, destination)

        with Image.open(image_path) as opened:
            width, height = opened.size

        image_ids[image_id] = coco_image_id
        images.append(
            {
                "id": coco_image_id,
                "file_name": relative_image.as_posix(),
                "width": width,
                "height": height,
            }
        )

    annotation_id = 1

    for image_id in sorted(dataset.images):
        coco_image_id = image_ids[image_id]
        image_path = dataset.images[image_id]

        with Image.open(image_path) as opened:
            image_width, image_height = opened.size

        for detection in ground_truth_by_image.get(image_id, []):
            if detection.class_id not in dataset.class_names:
                raise ValueError(f"Unknown class ID {detection.class_id} in image {image_id}")

            x1, y1, x2, y2 = (float(value) for value in detection.bbox)

            if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
                raise ValueError(f"Non-finite bounding box in image {image_id}")

            bbox_x = x1 * image_width
            bbox_y = y1 * image_height
            bbox_width = (x2 - x1) * image_width
            bbox_height = (y2 - y1) * image_height

            if bbox_width <= 0 or bbox_height <= 0:
                raise ValueError(f"Invalid bounding box in image {image_id}: {detection.bbox}")

            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": coco_image_id,
                    "category_id": detection.class_id + 1,
                    "bbox": [bbox_x, bbox_y, bbox_width, bbox_height],
                    "area": bbox_width * bbox_height,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

    payload = {
        "info": {
            "description": f"ADMA combined_v1 {split_name} split",
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "categories": categories,
        "annotations": annotations,
    }

    annotation_path = split_dir / ANNOTATION_FILE
    annotation_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return {
        "split": split_name,
        "images": len(images),
        "annotations": len(annotations),
        "annotation_file": str(annotation_path),
    }


def export_coco_dataset(data_yaml: str | Path, output_dir: str | Path) -> dict:
    """Export train, validation and test splits to RF-DETR COCO layout."""
    output_dir = Path(output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Choose a new destination or remove the old export explicitly."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    expected_classes = None

    for source_split, output_split in SPLITS:
        dataset = load_dataset(data_yaml, source_split)

        if expected_classes is None:
            expected_classes = dataset.class_names
        elif dataset.class_names != expected_classes:
            raise ValueError(f"Class mapping changed in {source_split}: {dataset.class_names}")

        summaries[output_split] = _export_split(
            dataset,
            output_dir / output_split,
            source_split,
        )

    summary = {
        "source": str(Path(data_yaml).resolve()),
        "output": str(output_dir.resolve()),
        "class_names": expected_classes,
        "category_id_policy": "data.yaml class_id + 1; RF-DETR Roboflow loader remaps to 0-based",
        "splits": summaries,
    }

    summary_path = output_dir / "export_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export an ADMA YOLO dataset to RF-DETR COCO format."
    )
    parser.add_argument("--data", default="data/combined_v1/data.yaml")
    parser.add_argument("--out", default="data/combined_v1_coco")
    args = parser.parse_args()

    summary = export_coco_dataset(args.data, args.out)

    print("===== COCO EXPORT COMPLETE =====")
    for split, values in summary["splits"].items():
        print(f"{split:>5}: {values['images']} images, {values['annotations']} annotations")
    print(f"Output: {summary['output']}")


if __name__ == "__main__":
    main()
