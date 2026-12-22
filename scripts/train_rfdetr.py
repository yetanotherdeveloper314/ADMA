"""
ADMA -- Fine-tune Roboflow RF-DETR Base on combined_v1.

Training and checkpoint selection use the training and validation splits only.
The test split is not evaluated.
"""

import argparse
import csv
import importlib.metadata
import json
import shutil
import time
from pathlib import Path


def load_class_names(dataset_dir: Path) -> list[str]:
    """Read and validate the ordered COCO category mapping."""
    categories_by_split = {}

    for split in ("train", "valid", "test"):
        annotation_path = dataset_dir / split / "_annotations.coco.json"
        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)

        data = json.loads(annotation_path.read_text(encoding="utf-8"))
        categories = sorted(data["categories"], key=lambda item: item["id"])
        categories_by_split[split] = categories

    categories = categories_by_split["train"]
    expected_ids = list(range(1, len(categories) + 1))
    actual_ids = [category["id"] for category in categories]

    if actual_ids != expected_ids:
        raise ValueError(f"Expected COCO category IDs {expected_ids}, got {actual_ids}")

    names = [category["name"] for category in categories]

    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate category names: {names}")

    for split, split_categories in categories_by_split.items():
        if split_categories != categories:
            raise ValueError(f"COCO category mapping differs in {split} split")

    return names


def gpu_summary(torch) -> dict:
    """Record the CUDA device and memory available before training."""
    if not torch.cuda.is_available():
        raise RuntimeError("RF-DETR benchmark requires CUDA.")

    free_bytes, total_bytes = torch.cuda.mem_get_info()

    return {
        "name": torch.cuda.get_device_name(0),
        "total_memory_gib": round(total_bytes / 1024**3, 2),
        "free_memory_gib": round(free_bytes / 1024**3, 2),
        "cuda_version": torch.version.cuda,
    }


def actual_epochs(output_dir: Path) -> int | None:
    """Best-effort epoch count from RF-DETR's metrics CSV."""
    for metrics_path in output_dir.rglob("metrics.csv"):
        with metrics_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        epochs = []
        for row in rows:
            value = row.get("epoch")
            if value is not None:
                try:
                    epochs.append(int(float(value)) + 1)
                except ValueError:
                    continue

        if epochs:
            return max(epochs)

    return None


def nested_value(data, key: str):
    """Find a setting inside RF-DETR's nested training configuration."""
    if isinstance(data, dict):
        if key in data:
            return data[key]
        for value in data.values():
            found = nested_value(value, key)
            if found is not None:
                return found
    elif isinstance(data, list):
        for value in data:
            found = nested_value(value, key)
            if found is not None:
                return found
    return None


def train(args) -> Path:
    import torch
    from rfdetr import RFDETRBase

    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    model_dir = Path(args.model_dir).resolve()

    class_names = load_class_names(dataset_dir)

    for path in (output_dir, model_dir):
        if path.exists() and not path.is_dir():
            raise NotADirectoryError(path)
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {path}. "
                "Choose a new output directory rather than overwriting an experiment."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    model = RFDETRBase()
    gpu = gpu_summary(torch)

    print("=" * 65)
    print("  ADMA -- RF-DETR BASE TRAINING")
    print("=" * 65)
    print(f"  RF-DETR        : {importlib.metadata.version('rfdetr')}")
    print(f"  PyTorch        : {torch.__version__}")
    print(f"  GPU            : {gpu['name']}")
    print(f"  VRAM total     : {gpu['total_memory_gib']} GiB")
    print(f"  VRAM free      : {gpu['free_memory_gib']} GiB")
    print(f"  Dataset        : {dataset_dir}")
    print(f"  Classes        : {class_names}")
    print("  Dataset format : roboflow COCO")
    print(f"  Resolution     : {model.model_config.resolution}")
    print("  Epoch limit    : 100")
    print(f"  Batch size     : {args.batch_size}")
    print("  Effective batch target: 16")
    print("  Learning rate  : 0.0001")
    print("  Early stopping : patience 15")
    print("  Skip best      : 5 initial epochs")
    print("  Workers        : 8")
    print(f"  Seed           : {args.seed}")
    print("  Test evaluation: disabled")
    print("=" * 65)

    torch.cuda.synchronize()
    started = time.perf_counter()

    model.train(
        dataset_dir=str(dataset_dir),
        dataset_file="roboflow",
        class_names=class_names,
        output_dir=str(output_dir),
        epochs=100,
        batch_size=args.batch_size,
        auto_batch_target_effective=16,
        lr=1e-4,
        early_stopping=True,
        early_stopping_patience=15,
        skip_best_epochs=5,
        num_workers=8,
        seed=args.seed,
        tensorboard=False,
        wandb=False,
        mlflow=False,
        run_test=False,
        compute_test_loss=False,
    )

    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - started

    checkpoint = output_dir / "checkpoint_best_total.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"RF-DETR did not create checkpoint_best_total.pth. Inspect {output_dir}"
        )

    trained_names = getattr(model, "class_names", None)
    if trained_names is not None and list(trained_names) != class_names:
        raise RuntimeError(
            f"Trained model class names differ from COCO categories: {trained_names}"
        )

    saved_checkpoint = model_dir / checkpoint.name
    shutil.copy2(checkpoint, saved_checkpoint)

    training_config_path = output_dir / "training_config.json"
    resolved_config = None

    if training_config_path.is_file():
        resolved_config = json.loads(training_config_path.read_text(encoding="utf-8"))
        shutil.copy2(training_config_path, model_dir / "training_config.json")

    summary = {
        "model": "RFDETRBase",
        "rfdetr_version": importlib.metadata.version("rfdetr"),
        "pytorch_version": torch.__version__,
        "gpu": gpu,
        "dataset_dir": str(dataset_dir),
        "class_names": class_names,
        "checkpoint": str(saved_checkpoint),
        "epochs_requested": 100,
        "epochs_completed": actual_epochs(output_dir),
        "batch_size_requested": args.batch_size,
        "auto_batch_target_effective": 16,
        "resolved_batch_size": (
            nested_value(resolved_config, "batch_size") if resolved_config else None
        ),
        "resolved_grad_accum_steps": (
            nested_value(resolved_config, "grad_accum_steps") if resolved_config else None
        ),
        "learning_rate": 1e-4,
        "early_stopping": True,
        "early_stopping_patience": 15,
        "skip_best_epochs": 5,
        "num_workers": 8,
        "seed": args.seed,
        "dataset_file": "roboflow",
        "run_test": False,
        "training_seconds": round(training_seconds, 3),
        "training_minutes": round(training_seconds / 60, 2),
        "training_config": resolved_config,
    }

    summary_path = model_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 65)
    print("  RF-DETR TRAINING COMPLETE")
    print("=" * 65)
    print(f"  Training time : {training_seconds:.1f} seconds")
    print(f"  Training time : {training_seconds / 60:.2f} minutes")
    print(f"  Epochs        : {summary['epochs_completed']}")
    print(f"  Batch size    : {summary['resolved_batch_size']}")
    print(f"  Accumulation  : {summary['resolved_grad_accum_steps']}")
    print(f"  Checkpoint    : {saved_checkpoint}")
    print(f"  Summary       : {summary_path}")
    print("=" * 65)

    return saved_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune RF-DETR Base on ADMA combined_v1.")
    parser.add_argument(
        "--dataset-dir",
        default="data/combined_v1_coco_v2",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/rfdetr_base",
    )
    parser.add_argument(
        "--model-dir",
        default="models/rfdetr_base",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=17)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    train(args)


if __name__ == "__main__":
    main()
