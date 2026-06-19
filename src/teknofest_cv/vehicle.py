from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass(slots=True)
class VehicleDetection:
    track_id: int | None
    bbox: list[float]
    confidence: float
    class_id: int | None
    class_name: str | None
    centroid: list[float]
    bottom_center: list[float]
    bbox_area: float


class VehicleTracker:
    def __init__(self, config: dict):
        self.model_name = config.get("model_name", "yolo11s.pt")
        self.model = YOLO(self.model_name)
        self.confidence = float(config.get("confidence", 0.2))
        self.classes = list(config.get("classes", [2, 5, 7]))
        self.min_area_ratio = float(config.get("min_area_ratio", 0.02))
        self.primary_min_area_ratio = float(config.get("primary_min_area_ratio", self.min_area_ratio))
        self.inference_imgsz = int(config.get("inference_imgsz", 1280))
        self._fallback_track_id = 1

    def reset(self) -> None:
        # Ultralytics keeps tracker state on the predictor when persist=True.
        # Clearing it between clips prevents cross-video identity bleed.
        self.model.predictor = None

    def detect(self, frame: np.ndarray) -> VehicleDetection | None:
        return self.select_primary(self.detect_all(frame))

    def select_primary(self, detections: list[VehicleDetection]) -> VehicleDetection | None:
        if not detections:
            return None
        primary_candidates = [
            detection
            for detection in detections
            if detection.bbox_area >= self.primary_min_area_ratio
        ]
        candidates = primary_candidates or detections
        return max(candidates, key=lambda detection: detection.bbox_area)

    def detect_all(self, frame: np.ndarray) -> list[VehicleDetection]:
        result_list = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            classes=self.classes,
            imgsz=self.inference_imgsz,
            verbose=False,
        )
        if not result_list:
            return []

        result = result_list[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        frame_area = frame.shape[0] * frame.shape[1]
        detections: list[VehicleDetection] = []
        for idx in range(len(boxes)):
            xyxy = boxes.xyxy[idx].cpu().numpy().tolist()
            conf = float(boxes.conf[idx].cpu().item())
            class_id = int(boxes.cls[idx].cpu().item()) if boxes.cls is not None else None
            class_name = None
            if class_id is not None:
                class_name = str(result.names.get(class_id, class_id)).lower()
            area = max(0.0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
            if area / frame_area < self.min_area_ratio:
                continue
            centroid = [(xyxy[0] + xyxy[2]) / 2.0, (xyxy[1] + xyxy[3]) / 2.0]
            bottom_center = [(xyxy[0] + xyxy[2]) / 2.0, xyxy[3]]
            track_id = self._fallback_track_id
            if boxes.id is not None:
                track_id = int(boxes.id[idx].cpu().item())
            candidate = VehicleDetection(
                track_id=track_id,
                bbox=xyxy,
                confidence=conf,
                class_id=class_id,
                class_name=class_name,
                centroid=centroid,
                bottom_center=bottom_center,
                bbox_area=area / frame_area,
            )
            detections.append(candidate)
        return sorted(detections, key=lambda detection: detection.bbox_area, reverse=True)


def resize_preserving_aspect(frame: np.ndarray, target_height: int) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    scale = target_height / float(h)
    resized = cv2.resize(frame, (int(round(w * scale)), target_height), interpolation=cv2.INTER_AREA)
    return resized, scale


def denormalize_polygon(points: list[list[float]], width: int, height: int) -> np.ndarray:
    return np.array([[int(x * width), int(y * height)] for x, y in points], dtype=np.int32)


def point_in_polygon(point: list[float], polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0


def compute_approach_state(detection: VehicleDetection | None, config: dict, polygon: np.ndarray) -> str | None:
    if detection is None:
        return None

    area = detection.bbox_area
    if area >= float(config.get("critical_area_ratio", 0.14)):
        return "critical"
    if area >= float(config.get("near_area_ratio", 0.08)):
        return "near"
    if not point_in_polygon(detection.bottom_center, polygon):
        return "far"
    return "far"
