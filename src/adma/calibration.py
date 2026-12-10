"""Confidence calibration and Poisson-binomial count estimates."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


def _validate_curve(curve: Mapping, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return an isotonic curve's x/y thresholds."""
    try:
        x = np.asarray(curve["x_thresholds"], dtype=float)
        y = np.asarray(curve["y_thresholds"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid calibration curve: {name}") from exc

    if (
        x.ndim != 1
        or y.ndim != 1
        or len(x) == 0
        or len(x) != len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(np.diff(x) < 0)
        or np.any(np.diff(y) < -1e-12)
        or np.any((x < 0) | (x > 1))
        or np.any((y < 0) | (y > 1))
    ):
        raise ValueError(f"Invalid calibration thresholds: {name}")

    return x, y


def load_calibration(path: str | Path) -> dict:
    """Load and validate a calibration JSON file."""
    data = json.loads(Path(path).read_text())

    if data.get("schema_version") != 1:
        raise ValueError("Unsupported calibration schema_version")

    _validate_curve(data.get("shared", {}), "shared")

    per_class = data.get("per_class", {})
    if not isinstance(per_class, dict):
        raise ValueError("Calibration per_class must be an object")

    for class_name, curve in per_class.items():
        _validate_curve(curve, str(class_name))

    return data


def calibrate_score(
    score: float,
    class_name: str,
    calibration: Mapping,
) -> float:
    """Map a raw detector confidence to an isotonic-calibrated probability."""
    score = float(score)
    if not np.isfinite(score):
        raise ValueError("Confidence score must be finite")

    per_class = calibration.get("per_class", {})
    curve = per_class.get(class_name) or calibration["shared"]
    x, y = _validate_curve(curve, class_name)

    probability = np.interp(np.clip(score, 0.0, 1.0), x, y)
    return float(np.clip(probability, 0.0, 1.0))


def poisson_binomial_interval(
    probabilities: Sequence[float],
    coverage: float = 0.90,
) -> tuple[int, int]:
    """
    Return an equal-tailed discrete interval for a Poisson-binomial count.

    Each probability represents an independent Bernoulli detection.
    The interval is computed exactly by dynamic programming.
    """
    if not 0 < coverage < 1:
        raise ValueError("coverage must be strictly between 0 and 1")

    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("probabilities must be a finite one-dimensional sequence")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("probabilities must be between 0 and 1")

    if len(values) == 0:
        return 0, 0

    # pmf[k] is the probability of exactly k successful detections.
    pmf = np.array([1.0])
    for probability in values:
        updated = np.zeros(len(pmf) + 1)
        updated[:-1] += pmf * (1.0 - probability)
        updated[1:] += pmf * probability
        pmf = updated

    pmf /= pmf.sum()
    cdf = np.cumsum(pmf)
    tail = (1.0 - coverage) / 2.0

    lower = int(np.searchsorted(cdf, tail, side="left"))
    upper = int(np.searchsorted(cdf, 1.0 - tail, side="left"))

    return lower, min(upper, len(values))


def estimate_count(
    probabilities: Sequence[float],
    coverage: float = 0.90,
) -> tuple[float, tuple[int, int]]:
    """Return expected count and its Poisson-binomial prediction interval."""
    values = np.asarray(probabilities, dtype=float)
    interval = poisson_binomial_interval(values, coverage)
    return float(values.sum()), interval
