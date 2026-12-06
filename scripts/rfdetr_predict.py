"""
ADMA -- RF-DETR prediction and latency evaluation.

Output JSON is compatible with:
    scripts/evaluator.py --pred-json

Prediction records use:
    {"image": image_id, "class": class_name,
     "confidence": score, "bbox": [x1, y1, x2, y2]}
"""

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from adma.evaluator import load_dataset


def normalize_class_names(raw_names) -> list[str]:
    """Normalize a checkpoint's class names to a zero-based ordered list."""
    if raw_names is None:
        raise ValueError("Checkpoint does not expose its fine-tuned class names")

    if isinstance(raw_names, dict):
        keys = sorted(raw_names, key=lambda value: int(value))
        if [int(key) for key in keys] != list(range(len(keys))):
            raise ValueError(f"Checkpoint class-name keys are not contiguous: {keys}")
        return [str(raw_names[key]) for key in keys]

    return [str(name) for name in raw_names]


def detections_to_records(
    image_id: str,
    detections,
    class_names: list[str],
) -> list[dict]:
    """Convert Supervision detections to ADMA JSON records.

    RF-DETR fine-tuned detection models use one extra no-object slot:
    class_id == len(class_names), named "__background__". Discard only
    this explicitly identified sentinel.
    """
    class_ids = detections.class_id
    scores = detections.confidence
    boxes = detections.xyxy
    detected_names = detections.data.get("class_name")

    if class_ids is None or scores is None:
        raise ValueError("RF-DETR detections must contain class_id and confidence")

    count = len(class_ids)

    if len(scores) != count or len(boxes) != count:
        raise ValueError("RF-DETR prediction arrays have inconsistent lengths")

    if count and (detected_names is None or len(detected_names) != count):
        raise ValueError("RF-DETR prediction is missing per-detection class_name")

    records = []

    for class_id_raw, score_raw, bbox_raw, name_raw in zip(
        class_ids,
        scores,
        boxes,
        detected_names if detected_names is not None else [],
        strict=True,
    ):
        class_id = int(class_id_raw)
        predicted_name = str(name_raw)

        # The extra detection logit is RF-DETR's explicit no-object sentinel.
        if class_id == len(class_names) and predicted_name == "__background__":
            continue

        if class_id < 0 or class_id >= len(class_names):
            raise ValueError(f"RF-DETR returned out-of-range class ID: {class_id}")

        expected_name = class_names[class_id]

        if predicted_name != expected_name:
            raise ValueError(
                "RF-DETR class-ID/name mismatch: "
                f"class_id={class_id}, returned={predicted_name!r}, "
                f"expected={expected_name!r}"
            )

        bbox = [float(value) for value in bbox_raw]
        if len(bbox) != 4 or not all(np.isfinite(bbox)):
            raise ValueError(f"Invalid RF-DETR xyxy bounding box: {bbox}")

        score = float(score_raw)
        if not np.isfinite(score):
            raise ValueError(f"Invalid RF-DETR confidence: {score}")

        records.append(
            {
                "image": image_id,
                "class": expected_name,
                "confidence": score,
                "bbox": bbox,
            }
        )

    return records


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def draw_check(
    image_path: Path,
    ground_truth: list,
    predictions: list[dict],
    output_path: Path,
    draw_conf: float,
) -> None:
    """Draw GT in green and RF-DETR predictions in red."""
    image = open_rgb(image_path)
    width, height = image.size
    draw = ImageDraw.Draw(image)

    for x1, y1, x2, y2 in ground_truth:
        draw.rectangle(
            [x1 * width, y1 * height, x2 * width, y2 * height],
            outline="lime",
            width=3,
        )

    for prediction in predictions:
        if prediction["confidence"] < draw_conf:
            continue

        x1, y1, x2, y2 = prediction["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text(
            (x1 + 3, y1 + 3),
            f"{prediction['class']} {prediction['confidence']:.2f}",
            fill="red",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def synchronize_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def latency_summary(samples_ms: list[float]) -> dict:
    if not samples_ms:
        raise ValueError("No latency samples were collected")

    mean_ms = statistics.mean(samples_ms)

    return {
        "images": len(samples_ms),
        "mean_ms": mean_ms,
        "median_ms": statistics.median(samples_ms),
        "p95_ms": float(np.percentile(samples_ms, 95)),
        "fps": 1000.0 / mean_ms if mean_ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict with a fine-tuned RF-DETR checkpoint.")
    parser.add_argument(
        "--data",
        default="data/combined_v1/data.yaml",
    )
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--checkpoint",
        default="models/rfdetr_base/checkpoint_best_total.pth",
    )
    parser.add_argument(
        "--out",
        default="runs/rfdetr_base/val_predictions.json",
    )
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--draw", type=int, default=10)
    parser.add_argument("--draw-conf", type=float, default=0.25)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    dataset = load_dataset(args.data, args.split)
    expected_names = [dataset.class_names[class_id] for class_id in sorted(dataset.class_names)]

    from rfdetr.detr import RFDETR

    native_model = RFDETR.from_checkpoint(str(checkpoint))
    checkpoint_names = normalize_class_names(getattr(native_model, "class_names", None))

    if checkpoint_names != expected_names:
        raise ValueError(
            "Checkpoint class names do not match data.yaml.\n"
            f"Checkpoint: {checkpoint_names}\n"
            f"Dataset:    {expected_names}"
        )

    print("===== RF-DETR CLASS MAPPING =====")
    for class_id, name in enumerate(checkpoint_names):
        print(f"{class_id}: {name}")

    predictor = native_model.inference(compile=False)

    gt_by_image = {}
    for gt in dataset.ground_truth:
        gt_by_image.setdefault(gt.image_id, []).append(gt.bbox)

    images = sorted(dataset.images.items())
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        images = images[: args.limit]

    if not images:
        raise ValueError(f"No images found in split {args.split!r}")

    print()
    print(f"Checkpoint : {checkpoint}")
    print(f"Split      : {args.split}")
    print(f"Images     : {len(images)}")
    print(f"Threshold  : {args.threshold}")
    print(f"Device     : {'CUDA' if torch.cuda.is_available() else 'CPU'}")

    # Untimed warm-up.
    warmup_image = open_rgb(images[0][1])
    predictor.predict(
        warmup_image,
        threshold=args.threshold,
        include_source_image=False,
    )
    synchronize_cuda()

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    draw_dir = output_path.parent / f"check_{output_path.stem}"
    records = []
    timings = []
    observed_classes = Counter()

    for index, (image_id, image_path) in enumerate(images, start=1):
        image = open_rgb(image_path)

        synchronize_cuda()
        started = time.perf_counter()

        detections = predictor.predict(
            image,
            threshold=args.threshold,
            include_source_image=False,
        )

        synchronize_cuda()
        timings.append((time.perf_counter() - started) * 1000)

        image_records = detections_to_records(
            image_id,
            detections,
            expected_names,
        )
        records.extend(image_records)

        for class_id, name in zip(
            detections.class_id if detections.class_id is not None else [],
            detections.data.get("class_name", []),
            strict=True,
        ):
            observed_classes[(int(class_id), str(name))] += 1

        if index <= args.draw:
            draw_check(
                image_path,
                gt_by_image.get(image_id, []),
                image_records,
                draw_dir / f"{index:02d}_{image_id.replace('/', '__')}.jpg",
                args.draw_conf,
            )

        if index % 100 == 0:
            print(f"  [{index}/{len(images)}]")

    output_path.write_text(
        json.dumps(records, indent=2) + "\n",
        encoding="utf-8",
    )

    latency = latency_summary(timings)
    latency.update(
        {
            "model": "RFDETRBase",
            "checkpoint": str(checkpoint),
            "split": args.split,
            "threshold": args.threshold,
            "class_names": expected_names,
            "warmup_images": 1,
        }
    )

    latency_path = output_path.with_suffix(".latency.json")
    latency_path.write_text(
        json.dumps(latency, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print("===== OBSERVED CLASS IDS AND NAMES =====")
    for (class_id, name), count in sorted(observed_classes.items()):
        print(f"{class_id}: {name:<24} {count}")

    print()
    print(f"Images       : {latency['images']}")
    print(f"Predictions  : {len(records)}")
    print(f"Mean latency : {latency['mean_ms']:.2f} ms")
    print(f"Median       : {latency['median_ms']:.2f} ms")
    print(f"P95          : {latency['p95_ms']:.2f} ms")
    print(f"FPS          : {latency['fps']:.2f}")
    print(f"JSON         : {output_path}")
    print(f"Latency      : {latency_path}")
    if args.draw:
        print(f"Visual checks: {draw_dir}")


if __name__ == "__main__":
    main()
