import pytest

from scripts.export_predictions import detection_to_record


def test_detection_to_record_uses_evaluator_json_schema():
    record = detection_to_record(
        "source/image_001",
        {
            "class": "tank",
            "confidence": 0.91,
            "bbox": [10, 20, 110, 120],
        },
    )

    assert record == {
        "image": "source/image_001",
        "class": "tank",
        "confidence": pytest.approx(0.91),
        "bbox": [10.0, 20.0, 110.0, 120.0],
    }
