from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import atan2, degrees

import numpy as np


@dataclass(slots=True)
class SpeedEstimate:
    speed_kmh: float | None
    confidence: float | None


class SpeedEstimator:
    def __init__(self, config: dict, fps: float):
        self.meters_per_pixel_y = float(config.get("meters_per_pixel_y", 0.032))
        self.min_delta_pixels = float(config.get("min_delta_pixels", 2.0))
        self.window = deque(maxlen=int(config.get("smoothing_window_frames", 6)))
        self.lookback_frames = int(config.get("lookback_frames", 4))
        self.reference_bbox_height_px = float(config.get("reference_bbox_height_px", 850.0))
        self.perspective_power = float(config.get("perspective_power", 2.2))
        self.min_perspective_scale = float(config.get("min_perspective_scale", 0.32))
        self.max_perspective_scale = float(config.get("max_perspective_scale", 1.0))
        self.min_reliable_bbox_height_px = float(config.get("min_reliable_bbox_height_px", 520.0))
        self.jitter_floor_ratio = float(config.get("jitter_floor_ratio", 0.005))
        self.max_speed_kmh = float(config.get("max_speed_kmh", 60.0))
        self.history: deque[tuple[int, float, float]] = deque(maxlen=self.lookback_frames + 1)
        self.fps = fps

    def _perspective_scale(self, bbox_height: float) -> float:
        if bbox_height <= 0.0:
            return 1.0
        scale = (self.reference_bbox_height_px / bbox_height) ** self.perspective_power
        return float(np.clip(scale, self.min_perspective_scale, self.max_perspective_scale))

    def update(self, frame_index: int, bottom_center: list[float] | None, bbox: list[float] | None) -> SpeedEstimate:
        if bottom_center is None or bbox is None:
            return SpeedEstimate(speed_kmh=None, confidence=None)

        bbox_height = max(float(bbox[3] - bbox[1]), 1.0)
        self.history.append((frame_index, float(bottom_center[1]), bbox_height))
        if len(self.history) < 2:
            return SpeedEstimate(speed_kmh=0.0, confidence=0.0)

        deltas: list[float] = []
        heights: list[float] = []
        history_list = list(self.history)
        for idx in range(1, len(history_list)):
            prev_index, prev_y, _ = history_list[idx - 1]
            curr_index, curr_y, curr_height = history_list[idx]
            frame_delta = max(curr_index - prev_index, 1)
            pixel_delta = abs(curr_y - prev_y) / frame_delta
            jitter_floor = max(self.min_delta_pixels, curr_height * self.jitter_floor_ratio)
            deltas.append(max(0.0, pixel_delta - jitter_floor))
            heights.append(curr_height)

        median_delta = float(np.median(deltas)) if deltas else 0.0
        median_height = float(np.median(heights)) if heights else bbox_height
        meters_per_pixel = self.meters_per_pixel_y * self._perspective_scale(median_height)
        speed_kmh = median_delta * self.fps * meters_per_pixel * 3.6
        speed_kmh = min(speed_kmh, self.max_speed_kmh)

        self.window.append(speed_kmh)
        smoothed = float(np.mean(self.window))
        track_maturity = min(1.0, (len(history_list) - 1) / max(self.lookback_frames, 1))
        size_conf = min(1.0, median_height / max(self.min_reliable_bbox_height_px, 1.0))
        motion_conf = min(1.0, median_delta / max(self.min_delta_pixels * 4.0, 1.0))
        confidence = track_maturity * (0.55 * size_conf + 0.45 * motion_conf)
        return SpeedEstimate(speed_kmh=round(smoothed, 3), confidence=round(confidence, 3))


@dataclass(slots=True)
class TrajectoryEstimate:
    score: float | None
    anomaly: bool


class TrajectoryAnalyzer:
    def __init__(self, config: dict, frame_width: int, frame_height: int):
        start = config.get("centerline", {}).get("start", [0.5, 0.0])
        end = config.get("centerline", {}).get("end", [0.5, 1.0])
        self.start = np.array([start[0] * frame_width, start[1] * frame_height], dtype=np.float32)
        self.end = np.array([end[0] * frame_width, end[1] * frame_height], dtype=np.float32)
        self.threshold = float(config.get("anomaly_threshold", 0.58))
        self.window = deque(maxlen=int(config.get("smoothness_window_frames", 8)))
        self.previous_point: np.ndarray | None = None
        self.previous_angle: float | None = None
        self.track_points: list[np.ndarray] = []

    def _distance_to_centerline(self, point: np.ndarray) -> float:
        line = self.end - self.start
        denom = np.linalg.norm(line)
        if denom == 0:
            return 0.0
        return float(abs(np.cross(line, point - self.start)) / denom)

    def update(self, point: list[float] | None, frame_width: int) -> TrajectoryEstimate:
        if point is None:
            return TrajectoryEstimate(score=None, anomaly=False)

        pt = np.array(point, dtype=np.float32)
        self.track_points.append(pt)
        lateral = self._distance_to_centerline(pt) / max(frame_width, 1)
        heading_drift = 0.0
        jerk = 0.0

        if self.previous_point is not None:
            delta = pt - self.previous_point
            angle = degrees(atan2(delta[1], delta[0] + 1e-6))
            if self.previous_angle is not None:
                heading_drift = min(abs(angle - self.previous_angle) / 90.0, 1.0)
                jerk = min(np.linalg.norm(delta) / 80.0, 1.0)
            self.previous_angle = angle
        self.previous_point = pt

        score = min(1.0, lateral * 2.4 + heading_drift * 0.4 + jerk * 0.2)
        self.window.append(score)
        smoothed = float(np.mean(self.window))
        return TrajectoryEstimate(score=round(smoothed, 4), anomaly=smoothed >= self.threshold)
