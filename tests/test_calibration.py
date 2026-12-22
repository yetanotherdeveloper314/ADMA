"""Tests for confidence calibration and count intervals."""

import json

import pytest

from adma.calibration import (
    calibrate_score,
    estimate_count,
    load_calibration,
    poisson_binomial_interval,
)


def calibration_data():
    return {
        "schema_version": 1,
        "shared": {
            "x_thresholds": [0.0, 1.0],
            "y_thresholds": [0.2, 0.8],
        },
        "per_class": {
            "tank": {
                "x_thresholds": [0.0, 0.5, 1.0],
                "y_thresholds": [0.1, 0.4, 0.9],
            }
        },
    }


def test_load_calibration(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(calibration_data()))

    calibration = load_calibration(path)
    assert calibration["schema_version"] == 1


def test_calibrate_score_uses_per_class_curve():
    result = calibrate_score(0.5, "tank", calibration_data())
    assert result == pytest.approx(0.4)


def test_calibrate_score_uses_shared_fallback():
    result = calibrate_score(0.5, "drone", calibration_data())
    assert result == pytest.approx(0.5)


def test_calibrate_score_clips_to_curve_endpoints():
    assert calibrate_score(1.5, "tank", calibration_data()) == pytest.approx(0.9)
    assert calibrate_score(-0.5, "tank", calibration_data()) == pytest.approx(0.1)


def test_calibrate_score_rejects_nonfinite_score():
    with pytest.raises(ValueError, match="finite"):
        calibrate_score(float("nan"), "tank", calibration_data())


def test_load_calibration_rejects_invalid_curve(tmp_path):
    data = calibration_data()
    data["shared"]["y_thresholds"] = [0.8, 0.2]
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="thresholds"):
        load_calibration(path)


def test_poisson_binomial_interval_for_empty_predictions():
    assert poisson_binomial_interval([]) == (0, 0)


def test_poisson_binomial_interval_for_certain_detections():
    assert poisson_binomial_interval([1.0, 1.0, 0.0]) == (2, 2)


def test_poisson_binomial_interval_for_two_half_probability_boxes():
    assert poisson_binomial_interval([0.5, 0.5]) == (0, 2)


def test_poisson_binomial_interval_validates_inputs():
    with pytest.raises(ValueError, match="between 0 and 1"):
        poisson_binomial_interval([0.5, 1.1])

    with pytest.raises(ValueError, match="coverage"):
        poisson_binomial_interval([0.5], coverage=1.0)


def test_estimate_count():
    expected, interval = estimate_count([0.8, 0.5, 0.2])

    assert expected == pytest.approx(1.5)
    assert interval == poisson_binomial_interval([0.8, 0.5, 0.2])
