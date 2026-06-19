from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class PlateDetection:
    bbox: list[float] | None
    crop: np.ndarray | None
    confidence: float | None


class PlateDetector:
    def __init__(self, config: dict):
        self.min_aspect_ratio = float(config.get("min_aspect_ratio", 2.2))
        self.max_aspect_ratio = float(config.get("max_aspect_ratio", 6.8))
        self.min_width_ratio = float(config.get("min_width_ratio", 0.10))
        self.max_width_ratio = float(config.get("max_width_ratio", 0.65))
        self.min_height_ratio = float(config.get("min_height_ratio", 0.03))
        self.max_height_ratio = float(config.get("max_height_ratio", 0.30))
        self.centrality_weight = float(config.get("centrality_weight", 0.30))

    def extract_roi(self, frame: np.ndarray, vehicle_bbox: list[float]) -> np.ndarray:
        x1, y1, x2, y2 = [int(v) for v in vehicle_bbox]
        vehicle = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
        if vehicle.size == 0:
            return vehicle
        h, w = vehicle.shape[:2]
        y_start = int(h * 0.58)
        y_end = int(h * 0.98)
        x_start = int(w * 0.08)
        x_end = int(w * 0.72)
        return vehicle[y_start:y_end, x_start:x_end]

    def fallback(self, frame: np.ndarray, vehicle_bbox: list[float]) -> PlateDetection:
        x1, y1, x2, y2 = [int(v) for v in vehicle_bbox]
        vehicle = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
        if vehicle.size == 0:
            return PlateDetection(bbox=None, crop=None, confidence=None)
        h, w = vehicle.shape[:2]
        fx1, fy1 = int(w * 0.14), int(h * 0.73)
        fx2, fy2 = int(w * 0.60), int(h * 0.98)
        crop = vehicle[fy1:fy2, fx1:fx2]
        return PlateDetection(
            bbox=[x1 + fx1, y1 + fy1, x1 + fx2, y1 + fy2],
            crop=crop,
            confidence=0.18,
        )

    def locate(self, frame: np.ndarray, vehicle_bbox: list[float]) -> PlateDetection:
        roi = self.extract_roi(frame, vehicle_bbox)
        if roi.size == 0:
            return PlateDetection(bbox=None, crop=None, confidence=None)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray, 9, 50, 50)
        _, thresh = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = 255 - thresh
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        roi_h, roi_w = roi.shape[:2]
        best_score = -1.0
        best_bbox: list[float] | None = None

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if h == 0:
                continue
            aspect = w / float(h)
            wr = w / float(roi_w)
            hr = h / float(roi_h)
            if not (self.min_aspect_ratio <= aspect <= self.max_aspect_ratio):
                continue
            if not (self.min_width_ratio <= wr <= self.max_width_ratio):
                continue
            if not (self.min_height_ratio <= hr <= self.max_height_ratio):
                continue
            center_penalty = abs(((x + w / 2.0) / roi_w) - 0.5)
            brightness = float(np.mean(gray[y:y + h, x:x + w])) / 255.0
            score = (0.55 * brightness) + (0.45 * min(aspect / 4.0, 1.0)) - (self.centrality_weight * center_penalty)
            if score > best_score:
                best_score = score
                best_bbox = [x, y, x + w, y + h]

        if best_bbox is None:
            return self.fallback(frame, vehicle_bbox)

        bx1, by1, bx2, by2 = [int(v) for v in best_bbox]
        crop = roi[by1:by2, bx1:bx2]
        x1, y1, x2, y2 = [int(v) for v in vehicle_bbox]
        vh, vw = y2 - y1, x2 - x1
        global_x1 = x1 + int(vw * 0.12) + bx1
        global_y1 = y1 + int(vh * 0.42) + by1
        global_x2 = x1 + int(vw * 0.12) + bx2
        global_y2 = y1 + int(vh * 0.42) + by2
        return PlateDetection(
            bbox=[global_x1, global_y1, global_x2, global_y2],
            crop=crop,
            confidence=max(0.0, min(1.0, best_score)),
        )
