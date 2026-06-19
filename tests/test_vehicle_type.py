from __future__ import annotations

import numpy as np

from teknofest_cv.vehicle_type import VehicleTypeClassifier, coarse_vehicle_type, normalize_vehicle_class


def test_normalize_vehicle_class_aliases_motorcycle() -> None:
    assert normalize_vehicle_class("motorbike") == "motorcycle"
    assert normalize_vehicle_class("bike") == "motorcycle"
    assert normalize_vehicle_class("Motorcycle") == "motorcycle"


def test_coarse_vehicle_type_fallback_for_motorcycle() -> None:
    result = coarse_vehicle_type("motorcycle", 0.91)
    assert result.vehicle_type == "motorcycle"
    assert result.display_label == "Motorcycle"
    assert result.raw_label == "Motorcycle"
    assert result.confidence == 0.91
    assert result.model_name == "yolo-coco"


def test_coarse_vehicle_type_fallback_for_existing_car_path() -> None:
    result = coarse_vehicle_type("car", 0.77)
    assert result.vehicle_type == "car"
    assert result.display_label == "Car"
    assert result.raw_label == "Car"
    assert result.model_name == "yolo-coco"


def test_classifier_uses_only_detector_class_even_if_model_config_exists() -> None:
    classifier = VehicleTypeClassifier(
        {
            "enabled": True,
            "model_id": "some-disabled-body-style-model",
            "classify_classes": ["car"],
        }
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    car_result = classifier.classify(frame, [0, 0, 30, 30], "car", 0.77)
    motorcycle_result = classifier.classify(frame, [0, 0, 30, 30], "motorcycle", 0.88)

    assert car_result.vehicle_type == "car"
    assert car_result.raw_label == "Car"
    assert car_result.model_name == "yolo-coco"
    assert motorcycle_result.vehicle_type == "motorcycle"
    assert motorcycle_result.raw_label == "Motorcycle"
    assert motorcycle_result.model_name == "yolo-coco"
