from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class CabinSignals:
    face_bbox: list[float] | None
    face_conf: float | None
    head_pose_yaw_pitch_roll: list[float | None]
    eye_open_proxy: float | None
    mouth_open_proxy: float | None
    face_visibility_score: float | None
    phone_prob: float | None
    cigarette_prob: float | None
    fatigue_score: float | None
    distraction_score: float | None


class CabinAnalyzer:
    def __init__(self, config: dict):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.smoothing_window_frames = int(config.get("smoothing_window_frames", 10))
        self.fatigue_window_frames = int(config.get("fatigue_window_frames", 10))
        self.phone_history: deque[float] = deque(maxlen=self.smoothing_window_frames)
        self.smoking_history: deque[float] = deque(maxlen=self.smoothing_window_frames)
        self.fatigue_history: deque[float] = deque(maxlen=self.fatigue_window_frames)

    def reset(self) -> None:
        self.phone_history.clear()
        self.smoking_history.clear()
        self.fatigue_history.clear()

    def _detect_face(self, image: np.ndarray) -> tuple[list[float] | None, float | None]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detections = self.face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(48, 48))
        if len(detections) == 0:
            h, w = image.shape[:2]
            fallback = [w * 0.64, h * 0.16, w * 0.93, h * 0.60]
            return [float(v) for v in fallback], 0.45
        x, y, w, h = max(detections, key=lambda item: item[2] * item[3])
        confidence = min(1.0, (w * h) / max(image.shape[0] * image.shape[1] * 0.12, 1.0))
        return [float(x), float(y), float(x + w), float(y + h)], float(confidence)

    def _clip_region(self, image: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
        h, w = image.shape[:2]
        xa, ya, xb, yb = int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))
        return image[ya:yb, xa:xb]

    def _compute_smoking_score(self, face_crop: np.ndarray) -> float:
        if face_crop.size == 0:
            return 0.0
        h, w = face_crop.shape[:2]
        mouth_region = self._clip_region(face_crop, w * 0.45, h * 0.50, w * 1.00, h * 0.82)
        if mouth_region.size == 0:
            return 0.0
        gray = cv2.cvtColor(mouth_region, cv2.COLOR_BGR2GRAY)
        bright_mask = cv2.inRange(gray, 170, 255)
        edges = cv2.Canny(gray, 50, 130)
        combined = cv2.bitwise_and(bright_mask, edges)
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_score = 0.0
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            if ch == 0:
                continue
            area = cw * ch
            aspect = cw / float(ch)
            if not (6 <= area <= 180 and 2.0 <= aspect <= 14.0):
                continue
            brightness = float(np.mean(gray[y:y + ch, x:x + cw])) / 255.0
            score = min(1.0, brightness * 0.7 + min(aspect / 8.0, 1.0) * 0.3)
            best_score = max(best_score, score)
        return best_score

    def _compute_phone_score(self, face_crop: np.ndarray) -> float:
        if face_crop.size == 0:
            return 0.0
        h, w = face_crop.shape[:2]
        regions = [
            self._clip_region(face_crop, 0, h * 0.16, w * 0.25, h * 0.80),
            self._clip_region(face_crop, w * 0.75, h * 0.16, w, h * 0.80),
        ]

        def region_score(region: np.ndarray) -> float:
            if region.size == 0:
                return 0.0
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            dark_mask = cv2.inRange(gray, 0, 70)
            dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=1)
            contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best = 0.0
            region_area = region.shape[0] * region.shape[1]
            texture_score = min(cv2.Laplacian(gray, cv2.CV_64F).var() / 90.0, 1.0)
            for contour in contours:
                x, y, cw, ch = cv2.boundingRect(contour)
                area_ratio = (cw * ch) / max(region_area, 1)
                aspect = cw / max(ch, 1)
                if not (0.02 <= area_ratio <= 0.22 and 0.35 <= aspect <= 1.9):
                    continue
                darkness = 1.0 - float(np.mean(gray[y:y + ch, x:x + cw])) / 255.0
                score = min(1.0, darkness * 0.7 + min(area_ratio / 0.10, 1.0) * 0.3)
                if x <= 0 or y <= 0 or x + cw >= region.shape[1] - 1 or y + ch >= region.shape[0] - 1:
                    score *= 0.85
                best = max(best, score)
            return max(best, texture_score * 0.75)

        scores = [region_score(region) for region in regions]
        top = max(scores)
        other = min(scores)
        if top - other < 0.22:
            return 0.0
        return top

    def _eye_proxy(self, face_crop: np.ndarray) -> float:
        h, w = face_crop.shape[:2]
        eye_band = self._clip_region(face_crop, w * 0.18, h * 0.20, w * 0.82, h * 0.48)
        if eye_band.size == 0:
            return 0.0
        gray = cv2.cvtColor(eye_band, cv2.COLOR_BGR2GRAY)
        gradient = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return float(min(np.mean(np.abs(gradient)) / 40.0, 1.0))

    def _mouth_proxy(self, face_crop: np.ndarray) -> float:
        h, w = face_crop.shape[:2]
        mouth_band = self._clip_region(face_crop, w * 0.28, h * 0.52, w * 0.72, h * 0.82)
        if mouth_band.size == 0:
            return 0.0
        gray = cv2.cvtColor(mouth_band, cv2.COLOR_BGR2GRAY)
        gradient = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return float(min(np.mean(np.abs(gradient)) / 55.0, 1.0))

    def analyze(self, cabin_crop: np.ndarray | None) -> CabinSignals:
        empty = CabinSignals(
            face_bbox=None,
            face_conf=None,
            head_pose_yaw_pitch_roll=[None, None, None],
            eye_open_proxy=None,
            mouth_open_proxy=None,
            face_visibility_score=None,
            phone_prob=None,
            cigarette_prob=None,
            fatigue_score=None,
            distraction_score=None,
        )
        if cabin_crop is None or cabin_crop.size == 0:
            return empty

        face_bbox, face_conf = self._detect_face(cabin_crop)
        if face_bbox is None or face_conf is None:
            return empty

        x1, y1, x2, y2 = [int(v) for v in face_bbox]
        face_crop = cabin_crop[y1:y2, x1:x2]
        if face_crop.size == 0:
            return empty

        cabin_h, cabin_w = cabin_crop.shape[:2]
        face_center_x = ((x1 + x2) / 2.0) / max(cabin_w, 1)
        face_center_y = ((y1 + y2) / 2.0) / max(cabin_h, 1)
        yaw = (face_center_x - 0.5) * 70.0
        pitch = (face_center_y - 0.42) * 45.0
        roll = 0.0

        eye_open_proxy = self._eye_proxy(face_crop)
        mouth_open_proxy = self._mouth_proxy(face_crop)
        phone_raw = self._compute_phone_score(face_crop)
        cigarette_raw = self._compute_smoking_score(face_crop)
        if cigarette_raw >= 0.12 and phone_raw <= cigarette_raw * 1.25:
            phone_raw *= 0.25
        visibility = min(1.0, face_conf * ((x2 - x1) * (y2 - y1)) / max(cabin_h * cabin_w * 0.08, 1.0))
        distraction_raw = min(1.0, abs(yaw) / 35.0 * 0.65 + phone_raw * 0.35)
        fatigue_raw = min(1.0, max(0.0, (0.38 - eye_open_proxy) / 0.38) * 0.7 + max(0.0, mouth_open_proxy - 0.35) * 0.3)

        self.phone_history.append(phone_raw)
        self.smoking_history.append(cigarette_raw)
        self.fatigue_history.append(fatigue_raw)

        phone_prob = float(np.mean(self.phone_history))
        cigarette_prob = float(np.mean(self.smoking_history))
        fatigue_score = float(np.mean(self.fatigue_history))
        distraction_score = float(max(distraction_raw, phone_prob))

        return CabinSignals(
            face_bbox=face_bbox,
            face_conf=round(face_conf, 4),
            head_pose_yaw_pitch_roll=[round(float(yaw), 3), round(float(pitch), 3), round(float(roll), 3)],
            eye_open_proxy=round(float(eye_open_proxy), 4),
            mouth_open_proxy=round(float(mouth_open_proxy), 4),
            face_visibility_score=round(float(visibility), 4),
            phone_prob=round(float(phone_prob), 4),
            cigarette_prob=round(float(cigarette_prob), 4),
            fatigue_score=round(float(fatigue_score), 4),
            distraction_score=round(float(distraction_score), 4),
        )
