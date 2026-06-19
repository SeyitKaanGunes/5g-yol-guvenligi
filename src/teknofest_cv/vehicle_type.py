from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


VEHICLE_TYPE_LABELS = {
    "motorcycle": "Motorcycle",
    "bus": "Bus",
    "truck": "Truck",
    "car": "Car",
}

COARSE_TYPE_FALLBACK = {
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "car": "car",
}


@dataclass(slots=True)
class VehicleTypeResult:
    vehicle_type: str | None
    confidence: float | None
    raw_label: str | None
    model_name: str | None

    @property
    def display_label(self) -> str | None:
        if self.vehicle_type is None:
            return None
        return VEHICLE_TYPE_LABELS.get(self.vehicle_type, self.vehicle_type.replace("_", " ").title())


def normalize_vehicle_class(class_name: str | None) -> str | None:
    if not class_name:
        return None
    normalized = class_name.strip().lower().replace(" ", "_")
    aliases = {
        "motorbike": "motorcycle",
        "motorcycle": "motorcycle",
        "bike": "motorcycle",
        "car": "car",
        "bus": "bus",
        "truck": "truck",
        "lorry": "truck",
    }
    return aliases.get(normalized, normalized)


def coarse_vehicle_type(class_name: str | None, confidence: float | None = None) -> VehicleTypeResult:
    normalized = normalize_vehicle_class(class_name)
    vehicle_type = COARSE_TYPE_FALLBACK.get(normalized or "")
    return VehicleTypeResult(
        vehicle_type=vehicle_type,
        confidence=confidence,
        raw_label=_safe_type_label(vehicle_type),
        model_name="yolo-coco" if vehicle_type is not None else None,
    )


def _safe_type_label(vehicle_type: str | None) -> str | None:
    if vehicle_type is None:
        return None
    return VEHICLE_TYPE_LABELS.get(vehicle_type, vehicle_type.replace("_", " ").title())


class VehicleTypeClassifier:
    """Resolve detector classes into competition-safe vehicle type labels.

    This class intentionally does not load a second model. The default project
    keeps the existing vehicle detector for cars and adds the COCO motorcycle
    class; no make, model or body-style classifier is used here.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    def classify(
        self,
        frame: np.ndarray,
        bbox: list[float] | None,
        coarse_class: str | None,
        coarse_confidence: float | None,
    ) -> VehicleTypeResult:
        del frame, bbox
        return coarse_vehicle_type(coarse_class, coarse_confidence)
