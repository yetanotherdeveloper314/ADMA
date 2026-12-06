import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from scripts.export_coco import export_coco_dataset

CLASS_NAMES = [
    "drone",
    "military_aircraft",
    "military_helicopter",
    "military_truck",
    "missile",
    "missile_launcher",
    "tank",
    "warship",
]


def _make_image(
    root: Path,
    split: str,
    source: str,
    name: str,
    labels: str | None = None,
) -> None:
    relative = Path(source) / f"{name}.jpg"

    image_path = root / "images" / split / relative
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 80), color="white").save(image_path)

    if labels is not None:
        label_path = root / "labels" / split / relative.with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(labels, encoding="utf-8")


def test_export_coco_preserves_images_classes_and_pixel_boxes(tmp_path):
    dataset_root = tmp_path / "source"
    data_yaml = dataset_root / "data.yaml"

    _make_image(
        dataset_root,
        "train",
        "source_a",
        "train_image",
        "0 0.5 0.5 0.4 0.2\n7 0.25 0.25 0.1 0.1\n",
    )
    _make_image(dataset_root, "train", "source_b", "empty_image")
    _make_image(dataset_root, "val", "source_a", "val_image", "2 0.5 0.5 0.2 0.2\n")
    _make_image(dataset_root, "val", "source_b", "val_empty")
    _make_image(dataset_root, "test", "source_a", "test_image")
    _make_image(dataset_root, "test", "source_b", "test_empty")

    data_yaml.parent.mkdir(parents=True, exist_ok=True)
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": len(CLASS_NAMES),
                "names": CLASS_NAMES,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "coco_export"
    summary = export_coco_dataset(data_yaml, output_dir)

    train_json = json.loads((output_dir / "train" / "_annotations.coco.json").read_text())
    val_json = json.loads((output_dir / "valid" / "_annotations.coco.json").read_text())
    test_json = json.loads((output_dir / "test" / "_annotations.coco.json").read_text())

    assert len(train_json["images"]) == 2
    assert len(train_json["annotations"]) == 2
    assert len(val_json["images"]) == 2
    assert len(val_json["annotations"]) == 1
    assert len(test_json["images"]) == 2
    assert test_json["annotations"] == []

    assert [category["name"] for category in train_json["categories"]] == CLASS_NAMES
    assert [category["id"] for category in train_json["categories"]] == list(range(1, 9))

    first_annotation = train_json["annotations"][0]
    second_annotation = train_json["annotations"][1]

    assert first_annotation["category_id"] == 1
    assert first_annotation["bbox"] == pytest.approx([30, 32, 40, 16])
    assert first_annotation["area"] == pytest.approx(640)

    assert second_annotation["category_id"] == 8

    assert val_json["annotations"][0]["category_id"] == 3

    assert (output_dir / "train" / "source_a" / "train_image.jpg").is_file()
    assert (output_dir / "train" / "source_b" / "empty_image.jpg").is_file()
    assert (output_dir / "valid" / "source_a" / "val_image.jpg").is_file()
    assert (output_dir / "test" / "source_a" / "test_image.jpg").is_file()

    assert summary["splits"]["train"]["images"] == 2
    assert summary["splits"]["train"]["annotations"] == 2


def test_export_coco_refuses_nonempty_output_directory(tmp_path):
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    (output_dir / "keep.txt").write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError):
        export_coco_dataset(tmp_path / "missing.yaml", output_dir)

    assert (output_dir / "keep.txt").read_text() == "preserve"
