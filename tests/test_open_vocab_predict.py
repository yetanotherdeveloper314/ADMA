"""Unit tests for the open-vocabulary detector helpers (no models are loaded)."""

import unittest

from scripts.open_vocab_predict import (
    build_grounding_dino_class_prompt,
    build_grounding_dino_prompt,
    build_prompts,
    grounding_dino_prompt_token_indices,
    grounding_dino_scores_to_boxes,
    grounding_dino_to_boxes,
    latency_stats,
    owlv2_predictor,
    owlv2_to_boxes,
)

CLASSES = ["military_truck", "tank"]


class PromptTests(unittest.TestCase):
    def test_defaults_to_class_names_with_spaces(self) -> None:
        self.assertEqual(build_prompts(CLASSES), ["military truck", "tank"])

    def test_overrides_replace_only_named_classes(self) -> None:
        prompts = build_prompts(CLASSES, {"military_truck": "army truck"})
        self.assertEqual(prompts, ["army truck", "tank"])

    def test_unknown_class_in_overrides_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            build_prompts(CLASSES, {"submarine": "submarine"})


class Owlv2ConversionTests(unittest.TestCase):
    def test_maps_prompt_labels_back_to_class_names(self) -> None:
        raw = [
            {
                "score": 0.42,
                "label": "army truck",
                "box": {"xmin": 1, "ymin": 2, "xmax": 30, "ymax": 40},
            }
        ]
        boxes = owlv2_to_boxes(raw, ["army truck", "tank"], CLASSES)
        self.assertEqual(
            boxes, [{"class": "military_truck", "confidence": 0.42, "bbox": [1, 2, 30, 40]}]
        )


class GroundingDinoPromptTests(unittest.TestCase):
    def test_builds_lowercase_period_separated_prompt(self) -> None:
        self.assertEqual(
            build_grounding_dino_prompt(["DRONE", "military aircraft.", "tank"]),
            "drone. military aircraft. tank.",
        )

    def test_rejects_empty_prompts(self) -> None:
        with self.assertRaises(ValueError):
            build_grounding_dino_prompt([])


class GroundingDinoIndependentPromptTests(unittest.TestCase):
    def test_adds_article_to_class_prompt(self) -> None:
        self.assertEqual(
            build_grounding_dino_class_prompt("military aircraft"),
            "a military aircraft",
        )

    def test_does_not_duplicate_existing_article(self) -> None:
        self.assertEqual(build_grounding_dino_class_prompt("a tank"), "a tank")
        self.assertEqual(build_grounding_dino_class_prompt("an aircraft"), "an aircraft")

    def test_rejects_empty_class_prompt(self) -> None:
        with self.assertRaises(ValueError):
            build_grounding_dino_class_prompt("  ")

    def test_token_indices_exclude_leading_article(self) -> None:
        class FakeTokenizer:
            def __call__(self, prompt, return_offsets_mapping):
                return {
                    "input_ids": [101, 11, 22, 102],
                    "offset_mapping": [(0, 0), (0, 1), (2, 6), (0, 0)],
                }

        input_ids, indices = grounding_dino_prompt_token_indices(FakeTokenizer(), "a tank")
        self.assertEqual(input_ids, [101, 11, 22, 102])
        self.assertEqual(indices, [2])


class GroundingDinoScoreConversionTests(unittest.TestCase):
    def test_converts_normalized_center_boxes_to_pixel_xyxy(self) -> None:
        predictions = grounding_dino_scores_to_boxes(
            [0.42, 0.0005],
            [[0.5, 0.5, 0.5, 0.25], [0.5, 0.5, 0.1, 0.1]],
            "tank",
            (640, 480),
        )

        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["class"], "tank")
        self.assertAlmostEqual(predictions[0]["confidence"], 0.42)

        for actual, expected in zip(predictions[0]["bbox"], [160.0, 180.0, 480.0, 300.0]):
            self.assertAlmostEqual(actual, expected)

    def test_clamps_boxes_to_image_boundaries(self) -> None:
        predictions = grounding_dino_scores_to_boxes(
            [0.5],
            [[0.01, 0.99, 0.2, 0.2]],
            "tank",
            (640, 480),
        )

        for actual, expected in zip(predictions[0]["bbox"], [0.0, 427.2, 70.4, 480.0]):
            self.assertAlmostEqual(actual, expected)


class GroundingDinoConversionTests(unittest.TestCase):
    def test_maps_text_labels_to_dataset_classes(self) -> None:
        prompts = ["army truck", "battle tank"]
        class_names = ["military_truck", "tank"]
        raw = {
            "text_labels": ["army truck.", "battle tank", "unknown object"],
            "scores": [0.91, 0.82, 0.50],
            "boxes": [
                [1, 2, 30, 40],
                [5, 6, 70, 80],
                [0, 0, 10, 10],
            ],
        }

        self.assertEqual(
            grounding_dino_to_boxes(raw, prompts, class_names),
            [
                {
                    "class": "military_truck",
                    "confidence": 0.91,
                    "bbox": [1.0, 2.0, 30.0, 40.0],
                },
                {
                    "class": "tank",
                    "confidence": 0.82,
                    "bbox": [5.0, 6.0, 70.0, 80.0],
                },
            ],
        )

    def test_accepts_labels_field_fallback(self) -> None:
        raw = {
            "labels": ["tank"],
            "scores": [0.9],
            "boxes": [[1, 2, 30, 40]],
        }
        boxes = grounding_dino_to_boxes(raw, ["military truck", "tank"], CLASSES)
        self.assertEqual(boxes[0]["class"], "tank")


class LatencyTests(unittest.TestCase):
    def test_reports_mean_median_and_p95(self) -> None:
        stats = latency_stats([float(v) for v in range(1, 101)])
        self.assertEqual(stats["images"], 100)
        self.assertAlmostEqual(stats["mean_ms"], 50.5)
        self.assertAlmostEqual(stats["median_ms"], 50.5)
        self.assertGreater(stats["p95_ms"], 94)


class Owlv2DeviceTests(unittest.TestCase):
    def test_numeric_cli_device_is_converted_for_transformers(self) -> None:
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        called = {}

        def fake_pipeline(task, model, device):
            called.update(task=task, model=model, device=device)
            return object()

        fake_transformers = SimpleNamespace(pipeline=fake_pipeline)
        with patch.dict(sys.modules, {"transformers": fake_transformers}):
            owlv2_predictor("test-model", [], [], 0)

        self.assertEqual(
            called,
            {"task": "zero-shot-object-detection", "model": "test-model", "device": "cuda:0"},
        )


if __name__ == "__main__":
    unittest.main()
