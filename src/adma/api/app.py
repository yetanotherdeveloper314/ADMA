"""FastAPI backend for ADMA image detection."""

import json
import logging
import math
import os
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from adma.api.schemas import (
    CountEstimate,
    Detection,
    DetectionResponse,
    ErrorResponse,
    HealthResponse,
    ImageSize,
    ModelInfo,
    ModelScores,
    ModelsResponse,
)
from adma.calibration import calibrate_score
from adma.config import RUNS_DIR
from adma.detector import MilitaryAssetDetector, discover_models

logger = logging.getLogger(__name__)

LOW_CONFIDENCE_CUTOFF = 0.05
MAX_UPLOAD_BYTES = int(os.getenv("ADMA_API_MAX_UPLOAD_BYTES", 20 * 1024 * 1024))
API_DEFAULT_MODEL = os.getenv("ADMA_API_DEFAULT_MODEL", "baseline_v1")
API_DEVICE = os.getenv("ADMA_API_DEVICE") or None
API_MODEL_NAMES = os.getenv("ADMA_API_MODEL_NAMES")
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF"}


@dataclass
class LoadedModel:
    """A detector and its associated runtime resources."""

    detector: Any
    weight_path: Path
    lock: threading.Lock
    calibration: dict[str, Any] | None


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message},
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _load_calibration(
    model_name: str,
    weight_path: Path,
) -> dict[str, Any] | None:
    """Load an optional per-class Platt calibration file.

    Supported format:
    {
        "method": "platt",
        "classes": {
            "tank": {"a": 1.2, "b": -0.3}
        }
    }
    """
    candidates = [
        weight_path.parent / "calibration.json",
        Path(RUNS_DIR) / "calibration" / f"{model_name}.json",
    ]

    for candidate in candidates:
        data = _read_json(candidate)
        if not data:
            continue

        if data.get("schema_version") == 1 and "shared" in data:
            return {"method": "isotonic", "data": data}
        if data.get("method") != "platt":
            continue

        classes = data.get("classes")
        if not isinstance(classes, dict):
            continue

        valid_classes = {}
        for name, params in classes.items():
            if not isinstance(params, dict):
                continue
            try:
                valid_classes[str(name)] = {
                    "a": float(params["a"]),
                    "b": float(params["b"]),
                }
            except (KeyError, TypeError, ValueError):
                continue

        if valid_classes:
            logger.info("Loaded calibration for %s from %s", model_name, candidate)
            return {"method": "platt", "classes": valid_classes}

    return None


def _calibrated_probability(
    confidence: float,
    class_name: str,
    calibration: dict[str, Any] | None,
) -> float | None:
    if not calibration:
        return None

    if calibration.get("method") == "isotonic":
        return calibrate_score(confidence, class_name, calibration["data"])

    params = calibration.get("classes", {}).get(class_name)
    if not params:
        return None

    probability = min(max(confidence, 1e-6), 1 - 1e-6)
    logit = math.log(probability / (1 - probability))
    score = params["a"] * logit + params["b"]
    score = min(max(score, -60), 60)
    return 1 / (1 + math.exp(-score))


def _poisson_binomial_interval(probabilities: list[float]) -> list[int]:
    """Return the inclusive 5th and 95th percentiles of a Poisson-binomial sum."""
    distribution = [1.0]

    for probability in probabilities:
        updated = [0.0] * (len(distribution) + 1)
        for index, mass in enumerate(distribution):
            updated[index] += mass * (1 - probability)
            updated[index + 1] += mass * probability
        distribution = updated

    def quantile(target: float) -> int:
        cumulative = 0.0
        for count, mass in enumerate(distribution):
            cumulative += mass
            if cumulative >= target:
                return count
        return len(distribution) - 1

    return [quantile(0.05), quantile(0.95)]


def _score_from_payload(payload: dict[str, Any] | None) -> ModelScores | None:
    if not payload:
        return None

    summary = payload.get("summary", payload)
    if not isinstance(summary, dict):
        return None

    scores = ModelScores(
        map50_95=summary.get("mAP50-95", summary.get("map50_95")),
        precision=summary.get("precision"),
        recall=summary.get("recall"),
        f1=summary.get("f1"),
    )
    if all(
        value is None for value in (scores.map50_95, scores.precision, scores.recall, scores.f1)
    ):
        return None
    return scores


def _model_info(name: str, runtime: LoadedModel) -> ModelInfo:
    metadata_candidates = [
        runtime.weight_path.parent / "metadata.json",
        runtime.weight_path.parent / "model_metadata.json",
        Path(RUNS_DIR) / "model_metadata" / f"{name}.json",
    ]

    metadata: dict[str, Any] = {}
    for candidate in metadata_candidates:
        metadata = _read_json(candidate) or {}
        if metadata:
            break

    validation = _score_from_payload(metadata.get("validation") or metadata.get("val"))
    test = _score_from_payload(metadata.get("test"))

    # Discover reports only when their metadata points to this exact checkpoint.
    eval_root = Path(RUNS_DIR) / "eval"

    if eval_root.exists():
        for report_path in eval_root.rglob("metrics.json"):
            report = _read_json(report_path)
            if not report:
                continue

            report_metadata = report.get("metadata", {})
            prediction_path = report_metadata.get("predictions")

            if not prediction_path:
                continue

            try:
                same_checkpoint = (
                    Path(prediction_path).expanduser().resolve() == runtime.weight_path.resolve()
                )
            except (OSError, RuntimeError):
                same_checkpoint = False

            if not same_checkpoint:
                continue

            split = report_metadata.get("split")
            if split == "val" and validation is None:
                validation = _score_from_payload(report)
            elif split == "test" and test is None:
                test = _score_from_payload(report)

    training_data = metadata.get("training_data")
    if isinstance(training_data, str):
        training_data = [training_data]
    if not isinstance(training_data, list) or not all(
        isinstance(item, str) for item in training_data
    ):
        training_data = None

    return ModelInfo(
        name=name,
        validation=validation,
        test=test,
        training_data=training_data,
        license=metadata.get("license"),
    )


def _class_names(detector: Any) -> list[str]:
    names = detector.class_names
    if isinstance(names, Mapping):
        return [str(value) for value in names.values()]
    return [str(value) for value in names]


def _make_detection_response(
    model_name: str,
    runtime: LoadedModel,
    result: dict[str, Any],
    width: int,
    height: int,
    processing_time_ms: float,
) -> DetectionResponse:
    by_class: dict[str, list[float | None]] = defaultdict(list)
    detections = []

    for item in result.get("detections", []):
        confidence = float(item["confidence"])
        if confidence < LOW_CONFIDENCE_CUTOFF:
            continue

        class_name = str(item["class"])
        calibrated = _calibrated_probability(
            confidence,
            class_name,
            runtime.calibration,
        )
        by_class[class_name].append(calibrated)

        detections.append(
            Detection(
                **{
                    "class": class_name,
                    "confidence": confidence,
                    "calibrated_probability": calibrated,
                    "bbox": [float(value) for value in item["bbox"]],
                }
            )
        )

    counts: dict[str, CountEstimate] = {}
    all_classes = set(_class_names(runtime.detector)) | set(by_class)

    for class_name in sorted(all_classes):
        probabilities = by_class.get(class_name, [])
        observed_count = len(probabilities)

        calibrated_class = bool(runtime.calibration) and (
            runtime.calibration.get("method") == "isotonic"
            or class_name in runtime.calibration.get("classes", {})
        )
        if calibrated_class:
            # A count estimate is available only if every returned box has a
            # calibrated probability for this class.
            if all(probability is not None for probability in probabilities):
                valid_probabilities = [float(p) for p in probabilities]
                expected_count = sum(valid_probabilities)
                interval = _poisson_binomial_interval(valid_probabilities)
            else:
                expected_count = None
                interval = None
        else:
            expected_count = None
            interval = None

        counts[class_name] = CountEstimate(
            count=observed_count,
            expected_count=expected_count,
            range_90=interval,
        )

    return DetectionResponse(
        model=model_name,
        image_size=ImageSize(width=width, height=height),
        detections=detections,
        counts=counts,
        processing_time_ms=round(processing_time_ms, 3),
    )


def _decode_image(contents: bytes, content_type: str | None) -> tuple[np.ndarray, int, int]:
    mime_type = (content_type or "").split(";", maxsplit=1)[0].strip().lower()
    if not mime_type.startswith("image/"):
        raise _error(400, "invalid_file_type", "Upload must have an image content type.")

    try:
        with Image.open(BytesIO(contents)) as opened:
            if opened.format not in ALLOWED_IMAGE_FORMATS:
                raise _error(400, "invalid_image", "Unsupported image format.")
            opened.seek(0)
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        ValueError,
    ) as exc:
        raise _error(400, "invalid_image", "Uploaded file is not a valid image.") from exc

    width, height = rgb.size
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    return bgr, width, height


def create_app(
    *,
    detector_factory: Callable[..., Any] = MilitaryAssetDetector,
    model_discovery: Callable[[], Mapping[str, Path]] = discover_models,
    default_model: str | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Create an app; injected factories make API tests independent of model weights."""
    configured_default = default_model or API_DEFAULT_MODEL
    origins = cors_origins
    if origins is None:
        origins = [
            value.strip()
            for value in os.getenv(
                "ADMA_API_CORS_ORIGINS",
                "http://localhost:5173",
            ).split(",")
            if value.strip()
        ]

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        registry: dict[str, LoadedModel] = {}

        discovered = dict(model_discovery())

        if API_MODEL_NAMES:
            requested_names = {name.strip() for name in API_MODEL_NAMES.split(",") if name.strip()}
            missing_names = requested_names - discovered.keys()
            if missing_names:
                logger.warning("Requested models were not found: %s", sorted(missing_names))
            discovered = {
                name: path for name, path in discovered.items() if name in requested_names
            }

        for name, weight_path in sorted(discovered.items()):
            try:
                detector = detector_factory(
                    str(weight_path),
                    confidence=LOW_CONFIDENCE_CUTOFF,
                )
                registry[name] = LoadedModel(
                    detector=detector,
                    weight_path=Path(weight_path),
                    lock=threading.Lock(),
                    calibration=_load_calibration(name, Path(weight_path)),
                )
                logger.info("Loaded detector %s from %s", name, weight_path)
            except Exception:
                logger.exception("Could not load model %s", name)

        if configured_default in registry:
            selected_default = configured_default
        elif registry:
            selected_default = sorted(registry)[0]
            logger.warning(
                "Configured default model %r is unavailable; using %r",
                configured_default,
                selected_default,
            )
        else:
            selected_default = None
            logger.warning("No trained model weights were discovered.")

        application.state.model_registry = registry
        application.state.default_model = selected_default
        yield
        registry.clear()

    application = FastAPI(
        title="ADMA Detection API",
        description="JSON API for Autonomous Detection of Military Assets.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(HTTPException)
    async def http_error_handler(_request: Request, exc: HTTPException):
        detail = exc.detail
        if not isinstance(detail, dict) or "code" not in detail:
            detail = {"code": "http_error", "message": str(detail)}
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": detail},
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, _exc: RequestValidationError):
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "code": "invalid_request",
                    "message": "Request is missing or contains invalid fields.",
                }
            },
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(_request: Request, exc: Exception):
        logger.exception("Unhandled API error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected server error occurred.",
                }
            },
        )

    @application.get("/api/health", response_model=HealthResponse)
    async def health(request: Request):
        registry = request.app.state.model_registry
        return HealthResponse(
            status="ok",
            loaded_model=request.app.state.default_model,
            loaded_models=sorted(registry),
        )

    @application.get("/api/models", response_model=ModelsResponse)
    async def models(request: Request):
        registry = request.app.state.model_registry
        return ModelsResponse(
            default_model=request.app.state.default_model,
            models=[_model_info(name, runtime) for name, runtime in sorted(registry.items())],
        )

    @application.post(
        "/api/detect",
        response_model=DetectionResponse,
        responses={
            400: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )
    async def detect_image(
        request: Request,
        image: UploadFile = File(..., description="Image to analyse."),
        model_name: str | None = Form(default=None),
    ):
        started = time.perf_counter()

        contents = await image.read(max_upload_bytes + 1)
        if not contents:
            raise _error(400, "empty_upload", "Uploaded image is empty.")
        if len(contents) > max_upload_bytes:
            raise _error(400, "file_too_large", "Image exceeds the 20 MB upload limit.")

        image_bgr, width, height = _decode_image(contents, image.content_type)

        selected_model = (model_name or request.app.state.default_model or "").strip()
        runtime = request.app.state.model_registry.get(selected_model)
        if runtime is None:
            raise _error(404, "model_not_found", f"Model '{selected_model}' is not available.")

        try:

            def run_detection():
                with runtime.lock:
                    return runtime.detector.detect(
                        image_bgr,
                        confidence=LOW_CONFIDENCE_CUTOFF,
                        device=API_DEVICE,
                    )

            result = await run_in_threadpool(run_detection)
        except Exception as exc:
            logger.exception("Detection failed for model %s", selected_model)
            raise _error(500, "detection_failed", "Image detection failed.") from exc

        elapsed_ms = (time.perf_counter() - started) * 1000
        return _make_detection_response(
            model_name=selected_model,
            runtime=runtime,
            result=result,
            width=width,
            height=height,
            processing_time_ms=elapsed_ms,
        )

    @application.post(
        "/api/jobs/video",
        responses={501: {"model": ErrorResponse}},
    )
    async def create_video_job(
        video: UploadFile = File(..., description="Video file to process."),
        model_name: str | None = Form(default=None),
    ):
        del video, model_name
        raise _error(501, "not_implemented", "Video processing is not implemented yet.")

    @application.get(
        "/api/jobs/{job_id}",
        responses={501: {"model": ErrorResponse}},
    )
    async def get_video_job(job_id: str):
        del job_id
        raise _error(501, "not_implemented", "Video jobs are not implemented yet.")

    @application.get(
        "/api/jobs/{job_id}/video",
        responses={501: {"model": ErrorResponse}},
    )
    async def get_video_result(job_id: str):
        del job_id
        raise _error(501, "not_implemented", "Processed video retrieval is not implemented yet.")

    # Keep unknown API paths as JSON 404s instead of letting the SPA fallback
    # return index.html for an invalid /api/... request.
    @application.get("/api/{api_path:path}", include_in_schema=False)
    async def api_not_found(api_path: str):
        del api_path
        raise _error(404, "not_found", "API endpoint not found.")

    # In production, serve the Vite build from the same origin as the API.
    frontend_dist = Path(__file__).resolve().parents[3] / "web" / "dist"
    if frontend_dist.is_dir():
        application.mount(
            "/",
            StaticFiles(directory=frontend_dist, html=True),
            name="frontend",
        )

    return application


app = create_app()
