"""Export Ultralytics detector predictions in ADMA evaluator JSON format."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from adma.evaluator import (  # noqa: E402
    DEFAULT_MAX_DET,
    UltralyticsPredictor,
    load_dataset,
)


def detection_to_record(image_id: str, box: dict) -> dict:
    """Convert an Ultralytics detection to the evaluator's JSON schema."""
    return {
        "image": image_id,
        "class": box["class"],
        "confidence": float(box["confidence"]),
        "bbox": [float(value) for value in box["bbox"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ADMA detector predictions.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--family", choices=["yolov8", "yolo11", "rtdetr"], required=True)
    parser.add_argument("--data", default="data/combined_v1/data.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=DEFAULT_MAX_DET)
    parser.add_argument("--device", default="0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1")
    if not 0.0 <= args.iou <= 1.0:
        parser.error("--iou must be between 0 and 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    weights = Path(args.weights).expanduser()
    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights}")

    output = Path(args.out)
    latency_output = output.with_suffix(".latency.json")

    if not args.overwrite:
        existing = [path for path in (output, latency_output) if path.exists()]
        if existing:
            raise FileExistsError(
                f"Output already exists: {existing}. Use --overwrite to replace it."
            )

    dataset = load_dataset(args.data, split=args.split)
    images = sorted(dataset.images.items())

    if args.limit is not None:
        images = images[: args.limit]
    if not images:
        raise RuntimeError(f"No images found in split {args.split!r}")

    predictor = UltralyticsPredictor(
        weights,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        max_det=args.max_det,
        device=args.device,
        family=args.family,
    )

    print(f"Model      : {weights}")
    print(f"Family     : {args.family}")
    print(f"Split      : {args.split}")
    print(f"Images     : {len(images)}")
    print(f"Confidence : {args.conf}")
    print(f"Max det    : {args.max_det}")
    print(f"Device     : {args.device}")

    # Untimed warm-up.
    predictor(images[0][1])

    records = []
    timings = []

    for index, (image_id, image_path) in enumerate(images, start=1):
        started = time.perf_counter()
        boxes = predictor(image_path)
        timings.append(time.perf_counter() - started)

        for box in boxes:
            records.append(detection_to_record(image_id, box))

        if index % 100 == 0 or index == len(images):
            print(f"  [{index}/{len(images)}]")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    mean_seconds = statistics.mean(timings)
    p95_seconds = (
        statistics.quantiles(timings, n=20)[-1]
        if len(timings) > 1
        else timings[0]
    )

    latency = {
        "model": str(weights.resolve()),
        "family": args.family,
        "split": args.split,
        "images": len(images),
        "confidence_threshold": args.conf,
        "nms_iou": args.iou,
        "imgsz": args.imgsz,
        "max_det": args.max_det,
        "device": args.device,
        "mean_ms": mean_seconds * 1000,
        "median_ms": statistics.median(timings) * 1000,
        "p95_ms": p95_seconds * 1000,
        "fps": 1.0 / mean_seconds if mean_seconds else None,
    }
    latency_output.write_text(json.dumps(latency, indent=2) + "\n", encoding="utf-8")

    print("\n===== EXPORT SUMMARY =====")
    print(f"Images       : {len(images)}")
    print(f"Predictions  : {len(records)}")
    print(f"Mean latency : {latency['mean_ms']:.2f} ms/image")
    print(f"Prediction   : {output}")
    print(f"Latency      : {latency_output}")


if __name__ == "__main__":
    main()
