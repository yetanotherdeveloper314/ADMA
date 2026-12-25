"""Fit and evaluate confidence calibration using only the validation split."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.isotonic import IsotonicRegression

from adma.calibration import calibrate_score, estimate_count, load_calibration
from adma.evaluator import (
    RFDETRPredictor,
    UltralyticsPredictor,
    box_iou,
    image_size,
    load_dataset,
    load_json_predictions,
    match_detections,
    predict_with,
)


def _save_prediction_records(dataset, predictions, path: Path) -> int:
    """Save predictions in the pixel-coordinate JSON format used by the evaluator."""
    sizes = {}
    records = []

    for detection in predictions:
        if detection.image_id not in sizes:
            sizes[detection.image_id] = image_size(dataset.images[detection.image_id])

        width, height = sizes[detection.image_id]
        x1, y1, x2, y2 = detection.bbox

        records.append(
            {
                "image": detection.image_id,
                "class_id": int(detection.class_id),
                "confidence": float(detection.score),
                "bbox": [
                    float(x1 * width),
                    float(y1 * height),
                    float(x2 * width),
                    float(y2 * height),
                ],
            }
        )

    path.write_text(json.dumps(records, indent=2))
    return len(records)


def _label_predictions(predictions, ground_truth, match_iou: float) -> np.ndarray:
    """Assign TP/FP labels using the evaluator's confidence-ranked greedy matcher."""
    labels = np.zeros(len(predictions), dtype=bool)

    predictions_by_key = defaultdict(list)
    ground_truth_by_key = defaultdict(list)

    for index, detection in enumerate(predictions):
        predictions_by_key[(detection.image_id, detection.class_id)].append(index)

    for detection in ground_truth:
        ground_truth_by_key[(detection.image_id, detection.class_id)].append(detection)

    thresholds = np.asarray([match_iou], dtype=float)

    for key, indices in predictions_by_key.items():
        # Stable descending-confidence order, matching the evaluator's contract.
        indices.sort(key=lambda index: (-predictions[index].score, index))
        gt = ground_truth_by_key.get(key, [])

        if not gt:
            continue

        pred_boxes = np.asarray([predictions[index].bbox for index in indices])
        gt_boxes = np.asarray([detection.bbox for detection in gt])

        ious = box_iou(pred_boxes, gt_boxes)
        matched = match_detections(ious, thresholds)[:, 0]
        labels[indices] = matched

    return labels


def _fit_isotonic_curve(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Fit an isotonic regression curve and return its serializable thresholds."""
    if len(scores) == 0:
        raise ValueError("Cannot fit an isotonic curve without predictions.")

    estimator = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )
    estimator.fit(scores, labels.astype(float))

    return {
        "x_thresholds": estimator.X_thresholds_.astype(float).tolist(),
        "y_thresholds": estimator.y_thresholds_.astype(float).tolist(),
    }


def _ece_and_bins(
    scores: np.ndarray,
    labels: np.ndarray,
    bins: int,
) -> tuple[float | None, list[dict]]:
    """Compute equal-width expected calibration error and reliability-bin values."""
    if len(scores) == 0:
        return None, []

    assignments = np.minimum((scores * bins).astype(int), bins - 1)
    details = []
    ece = 0.0

    for bin_index in range(bins):
        selected = assignments == bin_index
        count = int(selected.sum())

        if count == 0:
            continue

        mean_confidence = float(scores[selected].mean())
        accuracy = float(labels[selected].mean())
        ece += (count / len(scores)) * abs(accuracy - mean_confidence)

        details.append(
            {
                "bin": bin_index,
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )

    return float(ece), details


def _evaluate_ece(
    predictions,
    labels: np.ndarray,
    class_names: dict[int, str],
    calibration: dict,
    bins: int,
) -> tuple[list[dict], np.ndarray, dict]:
    """Measure raw and calibrated ECE on the held-out predictions."""
    raw_scores = np.asarray([detection.score for detection in predictions], dtype=float)
    calibrated_scores = np.asarray(
        [
            calibrate_score(
                detection.score,
                class_names[detection.class_id],
                calibration,
            )
            for detection in predictions
        ],
        dtype=float,
    )

    rows = []

    for class_id, class_name in sorted(class_names.items()):
        selected = np.asarray(
            [detection.class_id == class_id for detection in predictions],
            dtype=bool,
        )
        class_labels = labels[selected].astype(float)

        raw_ece, _ = _ece_and_bins(raw_scores[selected], class_labels, bins)
        calibrated_ece, _ = _ece_and_bins(calibrated_scores[selected], class_labels, bins)

        rows.append(
            {
                "class": class_name,
                "predictions": int(selected.sum()),
                "true_positives": int(class_labels.sum()),
                "ece_before": raw_ece,
                "ece_after": calibrated_ece,
            }
        )

    raw_ece, raw_bins = _ece_and_bins(raw_scores, labels.astype(float), bins)
    calibrated_ece, calibrated_bins = _ece_and_bins(
        calibrated_scores,
        labels.astype(float),
        bins,
    )

    rows.append(
        {
            "class": "OVERALL",
            "predictions": len(predictions),
            "true_positives": int(labels.sum()),
            "ece_before": raw_ece,
            "ece_after": calibrated_ece,
        }
    )

    reliability = {
        "before": raw_bins,
        "after": calibrated_bins,
        "before_ece": raw_ece,
        "after_ece": calibrated_ece,
        "predictions": len(predictions),
    }

    return rows, calibrated_scores, reliability


def _save_reliability_chart(reliability: dict, path: Path, model_name: str) -> None:
    """Save overall held-out reliability diagrams before and after calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, title, key, ece_key in (
        (axes[0], "Before calibration", "before", "before_ece"),
        (axes[1], "After calibration", "after", "after_ece"),
    ):
        ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")

        points = reliability[key]
        if points:
            x = [point["mean_confidence"] for point in points]
            y = [point["accuracy"] for point in points]
            ece = reliability[ece_key]
            ax.plot(
                x,
                y,
                marker="o",
                label=f"Observed (ECE={ece:.4f})",
            )

        ax.set(
            title=title,
            xlabel="Mean predicted confidence",
            ylabel="Observed TP frequency",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(f"{model_name}: held-out reliability (10 bins)")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _evaluate_count_intervals(
    dataset,
    heldout_ids: set[str],
    predictions,
    calibration: dict,
    coverage: float,
) -> tuple[list[dict], dict]:
    """Estimate per-image/class counts and measure held-out interval coverage."""
    probabilities_by_key = defaultdict(list)
    ground_truth_counts = Counter(
        (detection.image_id, detection.class_id)
        for detection in dataset.ground_truth
        if detection.image_id in heldout_ids
    )

    for detection in predictions:
        class_name = dataset.class_names[detection.class_id]
        probability = calibrate_score(
            detection.score,
            class_name,
            calibration,
        )
        probabilities_by_key[(detection.image_id, detection.class_id)].append(probability)

    rows = []

    for image_id in sorted(heldout_ids):
        for class_id, class_name in sorted(dataset.class_names.items()):
            probabilities = probabilities_by_key[(image_id, class_id)]
            expected, (lower, upper) = estimate_count(probabilities, coverage)
            actual = ground_truth_counts[(image_id, class_id)]
            covered = lower <= actual <= upper

            rows.append(
                {
                    "image": image_id,
                    "class": class_name,
                    "num_predictions": len(probabilities),
                    "ground_truth_count": actual,
                    "expected_count": expected,
                    "lower_90": lower,
                    "upper_90": upper,
                    "covered": covered,
                }
            )

    covered_pairs = sum(row["covered"] for row in rows)
    per_class = {}

    for _, class_name in sorted(dataset.class_names.items()):
        class_rows = [row for row in rows if row["class"] == class_name]
        class_covered = sum(row["covered"] for row in class_rows)

        per_class[class_name] = {
            "image_class_pairs": len(class_rows),
            "covered": class_covered,
            "coverage": (class_covered / len(class_rows) if class_rows else None),
        }

    rows_by_image = defaultdict(list)
    for row in rows:
        rows_by_image[row["image"]].append(row["covered"])

    images_all_classes_covered = sum(
        bool(values) and all(values) for values in rows_by_image.values()
    )

    summary = {
        "nominal_coverage": coverage,
        "image_class_pairs": len(rows),
        "covered_image_class_pairs": covered_pairs,
        "image_class_pair_coverage": (covered_pairs / len(rows) if rows else None),
        "images": len(rows_by_image),
        "images_with_all_class_counts_covered": images_all_classes_covered,
        "all_class_image_coverage": (
            images_all_classes_covered / len(rows_by_image) if rows_by_image else None
        ),
        "per_class": per_class,
        "interval_method": "equal-tailed exact Poisson-binomial",
        "assumption": "independent Bernoulli outcomes for predicted boxes",
    }

    return rows, summary


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit and evaluate confidence calibration on validation data."
    )
    parser.add_argument("--weights", type=Path, default=Path("models/baseline_v1/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/combined_v1/data.yaml"))
    parser.add_argument("--model-name", default="baseline_v1")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/calibration/baseline_v1"),
    )
    parser.add_argument(
        "--family", choices=("yolov8", "yolo11", "rtdetr", "rfdetr"), default="yolov8"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.7, help="Detector NMS IoU threshold.")
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-class-boxes", type=int, default=50)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--coverage", type=float, default=0.90)
    args = parser.parse_args()

    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1")
    if not 0.0 < args.match_iou <= 1.0:
        parser.error("--match-iou must be greater than 0 and at most 1")
    if args.min_class_boxes < 1 or args.bins < 1:
        parser.error("--min-class-boxes and --bins must be positive")
    if not 0.0 < args.coverage < 1.0:
        parser.error("--coverage must be strictly between 0 and 1")

    weights_path = args.weights.resolve()
    if not weights_path.is_file():
        parser.error(f"Model weights not found: {weights_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Explicitly load only the validation split. The test split is never read.
    dataset = load_dataset(args.data, split="val")
    image_ids = sorted(dataset.images)

    if len(image_ids) < 2:
        raise ValueError("At least two validation images are required for a split.")

    print(f"Validation images: {len(image_ids)}")
    print(f"Ground-truth boxes: {len(dataset.ground_truth)}")
    print(f"Classes: {len(dataset.class_names)}")
    print(f"Running {args.model_name} at confidence {args.conf:.3f}...")

    predictor_class = RFDETRPredictor if args.family == "rfdetr" else UltralyticsPredictor
    predictor = predictor_class(
        weights=weights_path,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        max_det=args.max_det,
        device=args.device,
        family=args.family,
    )

    def show_progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"Predicted {done}/{total} validation images", flush=True)

    predictions, latency = predict_with(
        predictor,
        dataset,
        warmup=1,
        progress=show_progress,
    )

    prediction_path = args.output_dir / f"val_predictions_conf{args.conf:g}.json"
    saved_count = _save_prediction_records(dataset, predictions, prediction_path)

    # Reload through the evaluator's JSON reader to verify the stored format.
    predictions = load_json_predictions(prediction_path, dataset)
    if len(predictions) != saved_count:
        raise RuntimeError(
            f"Prediction JSON round-trip changed count: {saved_count} -> {len(predictions)}"
        )

    print(f"Saved and reloaded {len(predictions)} predictions: {prediction_path}")

    rng = np.random.default_rng(args.seed)
    permutation = rng.permutation(len(image_ids))
    fit_count = len(image_ids) // 2
    fit_ids = {image_ids[index] for index in permutation[:fit_count]}
    heldout_ids = {image_ids[index] for index in permutation[fit_count:]}

    (args.output_dir / "split.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "fit_images": sorted(fit_ids),
                "heldout_images": sorted(heldout_ids),
            },
            indent=2,
        )
    )

    fit_predictions = [d for d in predictions if d.image_id in fit_ids]
    heldout_predictions = [d for d in predictions if d.image_id in heldout_ids]

    fit_labels = _label_predictions(
        fit_predictions,
        dataset.ground_truth,
        args.match_iou,
    )
    if len(fit_predictions) == 0:
        raise RuntimeError("No fit-half predictions were produced at this confidence.")

    fit_scores = np.asarray([d.score for d in fit_predictions], dtype=float)
    shared_curve = _fit_isotonic_curve(fit_scores, fit_labels)

    per_class_curves = {}
    class_fit_counts = {}

    for class_id, class_name in sorted(dataset.class_names.items()):
        selected = np.asarray(
            [d.class_id == class_id for d in fit_predictions],
            dtype=bool,
        )
        count = int(selected.sum())
        class_fit_counts[class_name] = {
            "predictions": count,
            "true_positives": int(fit_labels[selected].sum()),
            "uses_per_class_curve": count >= args.min_class_boxes,
        }

        if count >= args.min_class_boxes:
            per_class_curves[class_name] = _fit_isotonic_curve(
                fit_scores[selected],
                fit_labels[selected],
            )

    calibration = {
        "schema_version": 1,
        "shared": shared_curve,
        "per_class": per_class_curves,
        "metadata": {
            "model": args.model_name,
            "weights": str(weights_path),
            "data_yaml": str(args.data),
            "split": "val",
            "seed": args.seed,
            "fit_images": len(fit_ids),
            "heldout_images": len(heldout_ids),
            "prediction_confidence_threshold": args.conf,
            "matching_iou_threshold": args.match_iou,
            "minimum_class_fit_predictions": args.min_class_boxes,
            "fit_predictions": len(fit_predictions),
            "fit_true_positives": int(fit_labels.sum()),
            "class_fit_counts": class_fit_counts,
        },
    }

    calibration_path = weights_path.parent / "calibration.json"
    calibration_path.write_text(json.dumps(calibration, indent=2))
    calibration = load_calibration(calibration_path)

    print(f"Saved calibration mapping: {calibration_path}")
    print(
        f"Fit images: {len(fit_ids)} | Held-out images: {len(heldout_ids)} "
        f"| Fit predictions: {len(fit_predictions)}"
    )

    heldout_labels = _label_predictions(
        heldout_predictions,
        dataset.ground_truth,
        args.match_iou,
    )

    ece_rows, _, reliability = _evaluate_ece(
        heldout_predictions,
        heldout_labels,
        dataset.class_names,
        calibration,
        args.bins,
    )

    ece_path = args.output_dir / "ece.csv"
    _write_csv(
        ece_path,
        ece_rows,
        ["class", "predictions", "true_positives", "ece_before", "ece_after"],
    )

    chart_path = args.output_dir / "reliability.png"
    _save_reliability_chart(reliability, chart_path, args.model_name)

    count_rows, count_summary = _evaluate_count_intervals(
        dataset,
        heldout_ids,
        heldout_predictions,
        calibration,
        args.coverage,
    )
    count_path = args.output_dir / "count_estimates.csv"
    _write_csv(
        count_path,
        count_rows,
        [
            "image",
            "class",
            "num_predictions",
            "ground_truth_count",
            "expected_count",
            "lower_90",
            "upper_90",
            "covered",
        ],
    )

    summary = {
        "model": args.model_name,
        "split": "val",
        "seed": args.seed,
        "settings": {
            "prediction_confidence_threshold": args.conf,
            "detector_nms_iou": args.iou,
            "matching_iou_threshold": args.match_iou,
            "image_size": args.imgsz,
            "max_detections_per_image": args.max_det,
            "ece_bins": args.bins,
            "minimum_class_fit_predictions": args.min_class_boxes,
        },
        "images": {
            "validation": len(image_ids),
            "fit": len(fit_ids),
            "heldout": len(heldout_ids),
        },
        "predictions": {
            "total": len(predictions),
            "fit": len(fit_predictions),
            "heldout": len(heldout_predictions),
        },
        "latency": asdict(latency) if latency else None,
        "ece_10_bins": ece_rows,
        "count_interval_coverage": count_summary,
        "artifacts": {
            "calibration": str(calibration_path),
            "predictions": str(prediction_path),
            "ece_csv": str(ece_path),
            "reliability_chart": str(chart_path),
            "count_estimates_csv": str(count_path),
        },
    }

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n===== HELD-OUT ECE (10 BINS) =====")
    print(f"{'Class':<24} {'Boxes':>8} {'ECE before':>12} {'ECE after':>12}")
    for row in ece_rows:
        before = "-" if row["ece_before"] is None else f"{row['ece_before']:.4f}"
        after = "-" if row["ece_after"] is None else f"{row['ece_after']:.4f}"
        print(f"{row['class']:<24} {row['predictions']:>8} {before:>12} {after:>12}")

    print("\n===== HELD-OUT COUNT INTERVAL COVERAGE =====")
    pair_coverage = count_summary["image_class_pair_coverage"]
    image_coverage = count_summary["all_class_image_coverage"]
    print(
        "Image/class pairs: "
        f"{count_summary['covered_image_class_pairs']}/"
        f"{count_summary['image_class_pairs']} "
        f"({pair_coverage:.1%})"
    )
    print(
        "Images with all class counts covered: "
        f"{count_summary['images_with_all_class_counts_covered']}/"
        f"{count_summary['images']} ({image_coverage:.1%})"
    )

    print("\n===== OUTPUTS =====")
    print(f"Calibration: {calibration_path}")
    print(f"Summary:     {summary_path}")
    print(f"ECE table:   {ece_path}")
    print(f"Reliability: {chart_path}")
    print(f"Count data:  {count_path}")


if __name__ == "__main__":
    main()
