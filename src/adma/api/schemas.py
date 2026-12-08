"""Pydantic schemas for the ADMA detection API."""

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: str = "ok"
    loaded_model: str | None
    loaded_models: list[str]


class ModelScores(BaseModel):
    map50_95: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None


class ModelInfo(BaseModel):
    name: str
    validation: ModelScores | None = None
    test: ModelScores | None = None
    training_data: str | list[str] | None = None
    license: str | None = None


class ModelsResponse(BaseModel):
    default_model: str | None
    models: list[ModelInfo]


class ImageSize(BaseModel):
    width: int
    height: int


class Detection(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    class_name: str = Field(alias="class")
    confidence: float
    calibrated_probability: float | None = None
    bbox: list[float] = Field(min_length=4, max_length=4)


class CountEstimate(BaseModel):
    count: int
    expected_count: float | None = None
    range_90: list[int] | None = Field(default=None, min_length=2, max_length=2)


class DetectionResponse(BaseModel):
    model: str
    image_size: ImageSize
    detections: list[Detection]
    counts: dict[str, CountEstimate]
    processing_time_ms: float
