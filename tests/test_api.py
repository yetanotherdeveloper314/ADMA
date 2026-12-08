"""Tests for the FastAPI backend using a fake detector."""

from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from adma.api.app import create_app


class FakeDetector:
    class_names = {0: "tank", 1: "military_truck"}

    def detect(self, image, confidence=None, device=None):
        assert confidence == 0.05

        return {
            "detections": [
                {
                    "class": "tank",
                    "confidence": 0.91,
                    "bbox": [10.0, 20.0, 80.0, 90.0],
                },
                {
                    "class": "military_truck",
                    "confidence": 0.04,
                    "bbox": [1.0, 2.0, 10.0, 20.0],
                },
            ],
            "annotated_image": image,
            "summary": "Detected 2 military assets.",
            "counts": {},
        }


def fake_detector_factory(model_path, confidence):
    assert model_path == "/fake/models/test_model/best.pt"
    assert confidence == 0.05
    return FakeDetector()


@pytest.fixture
def client():
    app = create_app(
        detector_factory=fake_detector_factory,
        model_discovery=lambda: {"test_model": Path("/fake/models/test_model/best.pt")},
        default_model="test_model",
    )

    with TestClient(app) as test_client:
        yield test_client


def make_image():
    image = Image.new("RGB", (100, 60), color="white")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_health(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "loaded_model": "test_model",
        "loaded_models": ["test_model"],
    }


def test_models(client):
    response = client.get("/api/models")

    assert response.status_code == 200
    result = response.json()

    assert result["default_model"] == "test_model"
    assert len(result["models"]) == 1
    assert result["models"][0]["name"] == "test_model"
    assert result["models"][0]["validation"] is None
    assert result["models"][0]["test"] is None
    assert result["models"][0]["license"] is None
    assert result["models"][0]["training_data"] is None


def test_detect_valid_image(client):
    response = client.post(
        "/api/detect",
        files={"image": ("test.png", make_image(), "image/png")},
    )

    assert response.status_code == 200
    result = response.json()

    assert result["model"] == "test_model"
    assert result["image_size"] == {"width": 100, "height": 60}
    assert len(result["detections"]) == 1
    assert result["detections"][0] == {
        "class": "tank",
        "confidence": 0.91,
        "calibrated_probability": None,
        "bbox": [10.0, 20.0, 80.0, 90.0],
    }
    assert result["counts"]["tank"]["count"] == 1
    assert result["counts"]["tank"]["expected_count"] is None
    assert result["counts"]["tank"]["range_90"] is None
    assert result["counts"]["military_truck"]["count"] == 0
    assert result["processing_time_ms"] >= 0


def test_detect_with_explicit_model(client):
    response = client.post(
        "/api/detect",
        data={"model_name": "test_model"},
        files={"image": ("test.png", make_image(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["model"] == "test_model"


def test_detect_rejects_wrong_content_type(client):
    response = client.post(
        "/api/detect",
        files={"image": ("document.pdf", b"not an image", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_file_type"


def test_detect_rejects_invalid_image(client):
    response = client.post(
        "/api/detect",
        files={"image": ("broken.png", b"not a real image", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_detect_rejects_unknown_model(client):
    response = client.post(
        "/api/detect",
        data={"model_name": "does_not_exist"},
        files={"image": ("test.png", make_image(), "image/png")},
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_detect_rejects_oversized_upload():
    app = create_app(
        detector_factory=fake_detector_factory,
        model_discovery=lambda: {"test_model": Path("/fake/models/test_model/best.pt")},
        default_model="test_model",
        max_upload_bytes=10,
    )

    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/detect",
            files={"image": ("test.png", make_image(), "image/png")},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "file_too_large"


def test_video_job_placeholders(client):
    response = client.post(
        "/api/jobs/video",
        files={"video": ("test.mp4", b"placeholder", "video/mp4")},
    )

    assert response.status_code == 501
    assert response.json()["error"]["code"] == "not_implemented"

    response = client.get("/api/jobs/example-job")
    assert response.status_code == 501

    response = client.get("/api/jobs/example-job/video")
    assert response.status_code == 501
