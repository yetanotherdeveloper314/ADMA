from types import SimpleNamespace

import pytest

from scripts.rfdetr_predict import detections_to_records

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


def test_detections_to_records_preserves_class_names_and_pixel_boxes():
    detections = SimpleNamespace(
        class_id=[6, 1],
        confidence=[0.91, 0.82],
        xyxy=[
            [10.0, 20.0, 110.0, 120.0],
            [5.0, 6.0, 55.0, 66.0],
        ],
        data={
            "class_name": ["tank", "military_aircraft"],
        },
    )

    records = detections_to_records(
        "source/image_001",
        detections,
        CLASS_NAMES,
    )

    assert records == [
        {
            "image": "source/image_001",
            "class": "tank",
            "confidence": pytest.approx(0.91),
            "bbox": [10.0, 20.0, 110.0, 120.0],
        },
        {
            "image": "source/image_001",
            "class": "military_aircraft",
            "confidence": pytest.approx(0.82),
            "bbox": [5.0, 6.0, 55.0, 66.0],
        },
    ]


def test_detections_to_records_rejects_class_id_name_mismatch():
    detections = SimpleNamespace(
        class_id=[6],
        confidence=[0.91],
        xyxy=[[10.0, 20.0, 110.0, 120.0]],
        data={"class_name": ["airplane"]},
    )

    with pytest.raises(ValueError, match="class-ID/name mismatch"):
        detections_to_records("image_001", detections, CLASS_NAMES)


def test_detections_to_records_rejects_out_of_range_class_id():
    detections = SimpleNamespace(
        class_id=[8],
        confidence=[0.91],
        xyxy=[[10.0, 20.0, 110.0, 120.0]],
        data={"class_name": ["unknown"]},
    )

    with pytest.raises(ValueError, match="out-of-range"):
        detections_to_records("image_001", detections, CLASS_NAMES)


def test_detections_to_records_accepts_empty_predictions():
    detections = SimpleNamespace(
        class_id=[],
        confidence=[],
        xyxy=[],
        data={"class_name": []},
    )

    assert detections_to_records("image_001", detections, CLASS_NAMES) == []


def test_detections_to_records_discards_only_explicit_background_slot():
    detections = SimpleNamespace(
        class_id=[6, 8],
        confidence=[0.91, 0.0069],
        xyxy=[
            [10.0, 20.0, 110.0, 120.0],
            [0.0, 0.0, 50.0, 50.0],
        ],
        data={
            "class_name": ["tank", "__background__"],
        },
    )

    records = detections_to_records(
        "source/image_001",
        detections,
        CLASS_NAMES,
    )

    assert len(records) == 1
    assert records[0]["class"] == "tank"
    assert records[0]["bbox"] == [10.0, 20.0, 110.0, 120.0]
