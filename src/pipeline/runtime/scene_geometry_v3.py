"""Benchmark-only multi-cue scene geometry bootstrap for speed/trajectory v3."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from pipeline.runtime.components import RoadGeometryResult
from pipeline.runtime.scene_geometry import (
    SceneLine,
    _fit_line,
    _line_distance,
    _line_intersection,
    _line_scalar,
    _merge_close_centers,
)
from pipeline.runtime.scene_geometry_v2 import _detect_zebra_centers_v2, _estimate_vanishing_points
from pipeline.runtime.tracker import Track, TrackManager
from pipeline.schemas import BoundingBox


_STRIPE_CENTER_SPACING_M = 1.0
_LANE_WIDTH_M = 3.5


@dataclass(slots=True)
class AxisCue:
    name: str
    angle_deg: float
    weight: float
    confidence: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "angle_deg": round(float(self.angle_deg), 3),
            "weight": round(float(self.weight), 4),
            "confidence": round(float(self.confidence), 4),
        }


@dataclass(slots=True)
class ScaleCue:
    name: str
    projection_scale: float
    strength: str
    confidence: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "projection_scale": round(float(self.projection_scale), 4),
            "strength": self.strength,
            "confidence": round(float(self.confidence), 4),
        }


@dataclass(slots=True)
class SceneCalibrationV3:
    ready: bool
    confidence: float
    reason: str
    sampled_frames: int
    track_point_count: int
    stripe_count: int
    motion_axis: SceneLine | None = None
    selected_vp: tuple[float, float] | None = None
    vp_candidates: list[tuple[float, float]] = field(default_factory=list)
    stripe_centers: list[tuple[float, float]] = field(default_factory=list)
    stripe_direction: tuple[float, float] | None = None
    stripe_threshold: int | None = None
    projection_scale: float | None = None
    strong_projection_scale: float | None = None
    weak_projection_scale: float | None = None
    speed_scale_ready: bool = False
    speed_suppressed_reason: str | None = None
    scale_source: str | None = None
    reference_t: float | None = None
    vanishing_t: float | None = None
    track_lateral_min_m: float | None = None
    track_lateral_max_m: float | None = None
    track_longitudinal_min_m: float | None = None
    track_longitudinal_max_m: float | None = None
    motion_fit_residual_px: float | None = None
    stripe_fit_residual_px: float | None = None
    vp_line_distance_px: float | None = None
    lane_width_px: float | None = None
    frame_shape: tuple[int, int] | None = None
    axis_cues: list[AxisCue] = field(default_factory=list)
    scale_cues: list[ScaleCue] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "ready": self.ready,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "sampled_frames": int(self.sampled_frames),
            "track_point_count": int(self.track_point_count),
            "stripe_count": int(self.stripe_count),
            "selected_vp": (
                None
                if self.selected_vp is None
                else {"x": round(float(self.selected_vp[0]), 2), "y": round(float(self.selected_vp[1]), 2)}
            ),
            "vp_candidates": [
                {"x": round(float(point[0]), 2), "y": round(float(point[1]), 2)}
                for point in self.vp_candidates
            ],
            "stripe_centers": [
                {"x": round(float(point[0]), 2), "y": round(float(point[1]), 2)}
                for point in self.stripe_centers
            ],
            "stripe_direction": (
                None
                if self.stripe_direction is None
                else {"x": round(float(self.stripe_direction[0]), 4), "y": round(float(self.stripe_direction[1]), 4)}
            ),
            "stripe_threshold": self.stripe_threshold,
            "projection_scale": None if self.projection_scale is None else round(float(self.projection_scale), 4),
            "strong_projection_scale": None if self.strong_projection_scale is None else round(float(self.strong_projection_scale), 4),
            "weak_projection_scale": None if self.weak_projection_scale is None else round(float(self.weak_projection_scale), 4),
            "speed_scale_ready": bool(self.speed_scale_ready),
            "speed_suppressed_reason": self.speed_suppressed_reason,
            "scale_source": self.scale_source,
            "track_lateral_min_m": None if self.track_lateral_min_m is None else round(float(self.track_lateral_min_m), 4),
            "track_lateral_max_m": None if self.track_lateral_max_m is None else round(float(self.track_lateral_max_m), 4),
            "track_longitudinal_min_m": None if self.track_longitudinal_min_m is None else round(float(self.track_longitudinal_min_m), 4),
            "track_longitudinal_max_m": None if self.track_longitudinal_max_m is None else round(float(self.track_longitudinal_max_m), 4),
            "motion_fit_residual_px": None if self.motion_fit_residual_px is None else round(float(self.motion_fit_residual_px), 3),
            "stripe_fit_residual_px": None if self.stripe_fit_residual_px is None else round(float(self.stripe_fit_residual_px), 3),
            "vp_line_distance_px": None if self.vp_line_distance_px is None else round(float(self.vp_line_distance_px), 3),
            "lane_width_px": None if self.lane_width_px is None else round(float(self.lane_width_px), 3),
            "axis_cues": [cue.to_dict() for cue in self.axis_cues],
            "scale_cues": [cue.to_dict() for cue in self.scale_cues],
        }

    def cue_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for cue in self.axis_cues:
            rows.append(
                {
                    "kind": "axis",
                    "name": cue.name,
                    "angle_deg": cue.angle_deg,
                    "weight": cue.weight,
                    "confidence": cue.confidence,
                }
            )
        for cue in self.scale_cues:
            rows.append(
                {
                    "kind": "scale",
                    "name": cue.name,
                    "projection_scale": cue.projection_scale,
                    "strength": cue.strength,
                    "confidence": cue.confidence,
                }
            )
        return rows

    def project_ground_point(self, image_point: tuple[float, float]) -> tuple[float, float] | None:
        if (
            self.motion_axis is None
            or self.projection_scale is None
            or self.reference_t is None
            or self.vanishing_t is None
        ):
            return None
        point = np.array(image_point, dtype=np.float32)
        axis_point = np.array(self.motion_axis.point, dtype=np.float32)
        axis_dir = np.array(self.motion_axis.direction, dtype=np.float32)
        t_value = float(np.dot(point - axis_point, axis_dir))
        if t_value <= self.vanishing_t + 4.0:
            return None
        reference_depth = 1.0 / max(1e-6, float(self.reference_t - self.vanishing_t))
        depth = 1.0 / max(1e-6, float(t_value - self.vanishing_t))
        longitudinal_m = float(self.projection_scale * (reference_depth - depth))
        local_meters_per_pixel = float(
            self.projection_scale / max(1e-6, float(t_value - self.vanishing_t) ** 2)
        )
        perpendicular_dir = np.array((-axis_dir[1], axis_dir[0]), dtype=np.float32)
        lateral_px = float(np.dot(point - axis_point, perpendicular_dir))
        lateral_m = float(lateral_px * local_meters_per_pixel)
        return (lateral_m, longitudinal_m)

    def point_on_axis_for_longitudinal(self, longitudinal_m: float) -> tuple[float, float] | None:
        if (
            self.motion_axis is None
            or self.projection_scale is None
            or self.reference_t is None
            or self.vanishing_t is None
        ):
            return None
        reference_depth = 1.0 / max(1e-6, float(self.reference_t - self.vanishing_t))
        depth = reference_depth - (float(longitudinal_m) / self.projection_scale)
        if depth <= 1e-6:
            return None
        t_value = self.vanishing_t + (1.0 / depth)
        axis_point = np.array(self.motion_axis.point, dtype=np.float32)
        axis_dir = np.array(self.motion_axis.direction, dtype=np.float32)
        point = axis_point + (t_value * axis_dir)
        return (float(point[0]), float(point[1]))

    def project_world_point(self, lateral_m: float, longitudinal_m: float) -> tuple[float, float] | None:
        if (
            self.motion_axis is None
            or self.projection_scale is None
            or self.reference_t is None
            or self.vanishing_t is None
        ):
            return None
        reference_depth = 1.0 / max(1e-6, float(self.reference_t - self.vanishing_t))
        depth = reference_depth - (float(longitudinal_m) / float(self.projection_scale))
        if depth <= 1e-6:
            return None
        t_value = self.vanishing_t + (1.0 / depth)
        local_meters_per_pixel = float(
            self.projection_scale / max(1e-6, float(t_value - self.vanishing_t) ** 2)
        )
        lateral_px = float(lateral_m) / max(1e-6, local_meters_per_pixel)
        axis_point = np.array(self.motion_axis.point, dtype=np.float32)
        axis_dir = np.array(self.motion_axis.direction, dtype=np.float32)
        perpendicular_dir = np.array((-axis_dir[1], axis_dir[0]), dtype=np.float32)
        point = axis_point + (t_value * axis_dir) + (lateral_px * perpendicular_dir)
        return (float(point[0]), float(point[1]))


def _angle_deg_from_direction(direction: tuple[float, float]) -> float:
    angle = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    return float(angle % 180.0)


def _direction_from_angle_deg(angle_deg: float) -> tuple[float, float]:
    radians = math.radians(float(angle_deg))
    return (float(math.cos(radians)), float(math.sin(radians)))


def _angular_error_deg(lhs: float, rhs: float) -> float:
    delta = abs(float(lhs) - float(rhs)) % 180.0
    return float(min(delta, 180.0 - delta))


def _weighted_orientation_mean_deg(angles_deg: list[float], weights: list[float]) -> float:
    vector_x = 0.0
    vector_y = 0.0
    for angle_deg, weight in zip(angles_deg, weights, strict=False):
        radians = math.radians(float(angle_deg) * 2.0)
        vector_x += float(weight) * math.cos(radians)
        vector_y += float(weight) * math.sin(radians)
    if abs(vector_x) + abs(vector_y) <= 1e-8:
        return float(angles_deg[0])
    angle = 0.5 * math.degrees(math.atan2(vector_y, vector_x))
    return float(angle % 180.0)


def _robust_fuse_axis_cues(cues: list[AxisCue], disagreement_threshold_deg: float) -> tuple[float, list[AxisCue], float]:
    working_cues = [AxisCue(cue.name, cue.angle_deg, cue.weight, cue.confidence) for cue in cues]
    initial_angle = _weighted_orientation_mean_deg(
        [cue.angle_deg for cue in working_cues],
        [cue.weight for cue in working_cues],
    )
    for cue in working_cues:
        delta = _angular_error_deg(cue.angle_deg, initial_angle)
        if delta > disagreement_threshold_deg:
            cue.weight *= float(disagreement_threshold_deg / max(disagreement_threshold_deg, delta))
    fused_angle = _weighted_orientation_mean_deg(
        [cue.angle_deg for cue in working_cues],
        [cue.weight for cue in working_cues],
    )
    total_weight = max(1e-6, sum(cue.weight for cue in working_cues))
    weighted_error = 0.0
    for cue in working_cues:
        weighted_error += cue.weight * _angular_error_deg(cue.angle_deg, fused_angle)
    agreement_confidence = max(0.0, 1.0 - ((weighted_error / total_weight) / max(1.0, disagreement_threshold_deg)))
    return fused_angle, working_cues, float(agreement_confidence)


def _build_line_from_angle(anchor_point: tuple[float, float], angle_deg: float) -> SceneLine:
    return SceneLine(point=anchor_point, direction=_direction_from_angle_deg(angle_deg))


def _fit_axis_from_points(points: list[tuple[float, float]]) -> tuple[SceneLine | None, float]:
    if len(points) < 2:
        return None, float("inf")
    line = _fit_line(points)
    if line is None:
        return None, float("inf")
    residual = float(np.median([_line_distance(point, line) for point in points]))
    return line, residual


def _row_bounds(mask: np.ndarray, *, row_step: int = 8, y_min_ratio: float = 0.40) -> list[tuple[int, int, int]]:
    height, width = mask.shape[:2]
    y_min = int(height * y_min_ratio)
    bounds: list[tuple[int, int, int]] = []
    for row_index in range(y_min, height, row_step):
        xs = np.flatnonzero(mask[row_index] > 0)
        if xs.size < 4:
            continue
        left = int(xs.min())
        right = int(xs.max())
        if right - left < max(12, int(width * 0.04)):
            continue
        bounds.append((left, right, row_index))
    return bounds


def _extract_lane_axis(mask: np.ndarray) -> tuple[SceneLine | None, float, tuple[float, float] | None, float | None, int]:
    points = np.argwhere(mask > 0)
    if points.shape[0] < 30:
        return None, float("inf"), None, None, 0
    bounds = _row_bounds(mask, row_step=8, y_min_ratio=0.45)
    anchor_point = None
    lane_width_px = None
    if bounds:
        center_points = [((left + right) / 2.0, float(row_index)) for left, right, row_index in bounds]
        line, residual = _fit_axis_from_points(center_points)
        anchor_point = center_points[-1]
        width_samples = [float(right - left) for left, right, _row_index in bounds]
        wide_samples = [sample for sample in width_samples if sample >= max(40.0, float(mask.shape[1]) * 0.12)]
        if wide_samples:
            lane_width_px = float(np.median(wide_samples))
        if line is not None:
            return line, residual, anchor_point, lane_width_px, int(points.shape[0])
    xy_points = [(float(point[1]), float(point[0])) for point in points]
    line, residual = _fit_axis_from_points(xy_points)
    return line, residual, anchor_point, lane_width_px, int(points.shape[0])


def _extract_road_edge_axis(mask: np.ndarray) -> tuple[SceneLine | None, float, tuple[float, float] | None, int]:
    bounds = _row_bounds(mask, row_step=8, y_min_ratio=0.35)
    if len(bounds) < 5:
        return None, float("inf"), None, 0
    center_points = [((left + right) / 2.0, float(row_index)) for left, right, row_index in bounds[-max(24, len(bounds) // 2) :]]
    line, residual = _fit_axis_from_points(center_points)
    anchor_point = center_points[-1] if center_points else None
    return line, residual, anchor_point, len(center_points)


def _component_principal_direction(mask: np.ndarray) -> tuple[float, float] | None:
    points = cv2.findNonZero(mask)
    if points is None or len(points) < 8:
        return None
    coords = points.reshape(-1, 2).astype(np.float32)
    mean = np.mean(coords, axis=0)
    centered = coords - mean
    covariance = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major_direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    direction = np.asarray([major_direction[0], major_direction[1]], dtype=np.float32)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-6:
        return None
    direction = direction / norm
    if float(direction[0]) < 0.0:
        direction = -direction
    return (float(direction[0]), float(direction[1]))


def _aggregate_directions(directions: list[tuple[float, float]]) -> tuple[float, float] | None:
    if not directions:
        return None
    accumulator = np.zeros(2, dtype=np.float32)
    reference = np.asarray(directions[0], dtype=np.float32)
    for direction in directions:
        vector = np.asarray(direction, dtype=np.float32)
        if float(np.dot(vector, reference)) < 0.0:
            vector = -vector
        accumulator += vector
    norm = float(np.linalg.norm(accumulator))
    if norm <= 1e-6:
        return None
    accumulator = accumulator / norm
    if float(accumulator[0]) < 0.0:
        accumulator = -accumulator
    return (float(accumulator[0]), float(accumulator[1]))


def _detect_cross_markings_v3(
    background_gray: np.ndarray,
    drivable_mask: np.ndarray | None,
) -> tuple[list[tuple[float, float]], tuple[float, float] | None, int | None, float | None]:
    height, width = background_gray.shape[:2]
    y_min = int(height * 0.30)
    y_max = height
    if drivable_mask is not None and np.any(drivable_mask > 0):
        xs = np.flatnonzero(np.max(drivable_mask, axis=0) > 0)
        if xs.size > 0:
            x_min = max(0, int(xs.min()) - 30)
            x_max = min(width, int(xs.max()) + 30)
        else:
            x_min = int(width * 0.45)
            x_max = width
    else:
        x_min = int(width * 0.45)
        x_max = width
    roi = background_gray[y_min:y_max, x_min:x_max]
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    best_centers: list[tuple[float, float]] = []
    best_direction: tuple[float, float] | None = None
    best_threshold: int | None = None
    best_residual: float | None = None
    best_score = -1.0
    for threshold in (120, 110, 100, 90, 80, 70):
        _, binary = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)),
        )
        component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
        candidate_entries: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for component_index in range(1, component_count):
            left, top, box_width, box_height, area = stats[component_index]
            if area < 100 or box_width < 20 or box_height < 4:
                continue
            aspect_ratio = box_width / max(1.0, float(box_height))
            if aspect_ratio < 2.0:
                continue
            center_x, center_y = centroids[component_index]
            global_center_x = float(x_min + center_x)
            global_center_y = float(y_min + center_y)
            if global_center_y < (height * 0.45):
                continue
            if drivable_mask is not None and drivable_mask.shape[:2] == background_gray.shape[:2]:
                sample_x = min(width - 1, max(0, int(round(global_center_x))))
                sample_y = min(height - 1, max(0, int(round(global_center_y))))
                if drivable_mask[sample_y, sample_x] == 0:
                    continue
            component_mask = np.where(
                (binary[top : top + box_height, left : left + box_width] > 0)
                & (labels[top : top + box_height, left : left + box_width] == component_index),
                255,
                0,
            ).astype(np.uint8)
            direction = _component_principal_direction(component_mask)
            if direction is None:
                continue
            candidate_entries.append(((global_center_x, global_center_y), direction))
        candidate_centers = _merge_close_centers([entry[0] for entry in candidate_entries])
        if len(candidate_centers) < 2:
            continue
        stripe_line = _fit_line(candidate_centers)
        if stripe_line is None:
            continue
        inlier_entries = [entry for entry in candidate_entries if _line_distance(entry[0], stripe_line) <= 55.0]
        inliers = _merge_close_centers([entry[0] for entry in inlier_entries])
        if len(inliers) < 2:
            continue
        stripe_line = _fit_line(inliers)
        if stripe_line is None:
            continue
        residual = float(np.median([_line_distance(center, stripe_line) for center in inliers]))
        if residual > 45.0:
            continue
        stripe_direction = _aggregate_directions([entry[1] for entry in inlier_entries])
        if stripe_direction is None:
            continue
        median_y = float(np.median([center[1] for center in inliers]))
        coverage_score = min(1.0, len(inliers) / 6.0)
        lower_scene_score = min(1.0, median_y / float(height))
        residual_score = max(0.0, 1.0 - (residual / 45.0))
        threshold_score = max(0.0, min(1.0, (threshold - 70) / 50.0))
        score = (0.40 * coverage_score) + (0.25 * lower_scene_score) + (0.20 * residual_score) + (0.15 * threshold_score)
        if score > best_score:
            best_score = score
            best_centers = inliers
            best_direction = stripe_direction
            best_threshold = threshold
            best_residual = residual
    return best_centers, best_direction, best_threshold, best_residual


def _choose_vp_axis(
    vp_candidates: list[tuple[float, float]],
    *,
    anchor_point: tuple[float, float],
    comparison_cues: list[AxisCue],
) -> tuple[SceneLine | None, tuple[float, float] | None, float | None]:
    if not vp_candidates:
        return None, None, None
    comparison_weight = max(1e-6, sum(cue.weight for cue in comparison_cues))
    best_line = None
    best_vp = None
    best_error = float("inf")
    for candidate in vp_candidates:
        direction = (float(candidate[0] - anchor_point[0]), float(candidate[1] - anchor_point[1]))
        norm = math.hypot(direction[0], direction[1])
        if norm <= 1e-6:
            continue
        angle_deg = _angle_deg_from_direction((direction[0] / norm, direction[1] / norm))
        weighted_error = 0.0
        for cue in comparison_cues:
            weighted_error += cue.weight * _angular_error_deg(angle_deg, cue.angle_deg)
        error = weighted_error / comparison_weight
        if error < best_error:
            best_error = error
            best_vp = candidate
            best_line = SceneLine(point=anchor_point, direction=(direction[0] / norm, direction[1] / norm))
    return best_line, best_vp, (None if best_vp is None else float(best_error))


def _projection_scale_from_stripes(
    selected_vp: tuple[float, float],
    motion_axis: SceneLine,
    stripe_centers: list[tuple[float, float]],
) -> tuple[float | None, float | None]:
    vanishing_t = _line_scalar(selected_vp, motion_axis)
    stripe_scalars = sorted(
        scalar
        for scalar in (_line_scalar(center, motion_axis) for center in stripe_centers)
        if scalar > vanishing_t + 4.0
    )
    if len(stripe_scalars) < 2:
        return None, vanishing_t
    inverse_depth_deltas: list[float] = []
    for first_scalar, second_scalar in zip(stripe_scalars[:-1], stripe_scalars[1:], strict=False):
        first_depth = 1.0 / max(1e-6, float(first_scalar - vanishing_t))
        second_depth = 1.0 / max(1e-6, float(second_scalar - vanishing_t))
        delta = first_depth - second_depth
        if delta > 1e-8:
            inverse_depth_deltas.append(delta)
    if not inverse_depth_deltas:
        return None, vanishing_t
    projection_scale = float(_STRIPE_CENTER_SPACING_M / float(np.median(np.asarray(inverse_depth_deltas, dtype=np.float64))))
    if not 1000.0 <= projection_scale <= 200000.0:
        return None, vanishing_t
    return projection_scale, vanishing_t


def _weak_projection_scale_from_lane_width(
    *,
    lane_bounds: list[tuple[int, int, int]],
    motion_axis: SceneLine,
    selected_vp: tuple[float, float],
) -> float | None:
    vanishing_t = _line_scalar(selected_vp, motion_axis)
    scale_samples: list[float] = []
    for left, right, row_index in lane_bounds:
        width_px = float(right - left)
        if width_px < 40.0:
            continue
        center_point = ((left + right) / 2.0, float(row_index))
        t_value = _line_scalar(center_point, motion_axis)
        if t_value <= vanishing_t + 4.0:
            continue
        local_meters_per_pixel = _LANE_WIDTH_M / width_px
        projection_scale = local_meters_per_pixel * float(t_value - vanishing_t) ** 2
        if 1000.0 <= projection_scale <= 200000.0:
            scale_samples.append(projection_scale)
    if len(scale_samples) < 3:
        return None
    return float(np.median(np.asarray(scale_samples, dtype=np.float64)))


def _project_vp_to_axis(vp_candidate: tuple[float, float], motion_axis: SceneLine) -> tuple[float, float]:
    axis_point = np.asarray(motion_axis.point, dtype=np.float32)
    axis_dir = np.asarray(motion_axis.direction, dtype=np.float32)
    scalar = float(np.dot(np.asarray(vp_candidate, dtype=np.float32) - axis_point, axis_dir))
    projected = axis_point + (scalar * axis_dir)
    return (float(projected[0]), float(projected[1]))


def _calibration_confidence_v3(
    *,
    agreement_confidence: float,
    axis_cues: list[AxisCue],
    motion_residual: float,
    stripe_count: int,
    speed_scale_ready: bool,
) -> float:
    cue_count_conf = min(1.0, len(axis_cues) / 4.0)
    motion_conf = max(0.0, 1.0 - (motion_residual / 140.0))
    stripe_conf = min(1.0, stripe_count / 3.0)
    scale_conf = 1.0 if speed_scale_ready else 0.55
    return float(
        max(
            0.0,
            min(
                1.0,
                (0.32 * agreement_confidence)
                + (0.24 * cue_count_conf)
                + (0.18 * motion_conf)
                + (0.14 * stripe_conf)
                + (0.12 * scale_conf),
            ),
        )
    )


class SceneGeometryBootstrapV3:
    def __init__(
        self,
        *,
        calibration_bootstrap_frames: int,
        lane_vote_threshold_ratio: float = 0.12,
        drivable_vote_threshold_ratio: float = 0.30,
        cue_weights: dict[str, float],
        disagreement_threshold_deg: float,
        min_calibration_confidence: float,
        scale_agreement_ratio: float,
    ) -> None:
        self.calibration_bootstrap_frames = max(1, int(calibration_bootstrap_frames))
        self.lane_vote_threshold_ratio = float(lane_vote_threshold_ratio)
        self.drivable_vote_threshold_ratio = float(drivable_vote_threshold_ratio)
        self.cue_weights = cue_weights
        self.disagreement_threshold_deg = float(disagreement_threshold_deg)
        self.min_calibration_confidence = float(min_calibration_confidence)
        self.scale_agreement_ratio = float(scale_agreement_ratio)
        self.sampled_frames = 0
        self.track_points: list[tuple[float, float]] = []
        self.background_gray: np.ndarray | None = None
        self.frame_shape: tuple[int, int] | None = None
        self.lane_votes: np.ndarray | None = None
        self.drivable_votes: np.ndarray | None = None

    def add_sample(self, frame: np.ndarray, visible_tracks: list[Track], road_geometry: RoadGeometryResult) -> None:
        if self.sampled_frames >= self.calibration_bootstrap_frames:
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        self.frame_shape = (height, width)
        if self.lane_votes is None:
            self.lane_votes = np.zeros((height, width), dtype=np.uint16)
            self.drivable_votes = np.zeros((height, width), dtype=np.uint16)
        vehicle_mask = np.zeros_like(gray, dtype=np.uint8)
        for track in visible_tracks:
            cv2.rectangle(vehicle_mask, (track.bbox.x_min, track.bbox.y_min), (track.bbox.x_max, track.bbox.y_max), 255, -1)
            self.track_points.append(((track.bbox.x_min + track.bbox.x_max) / 2.0, float(track.bbox.y_max)))
        candidate = np.where(vehicle_mask == 0, gray, 0)
        if self.background_gray is None:
            self.background_gray = candidate
        else:
            self.background_gray = np.maximum(self.background_gray, candidate)
        self.lane_votes += road_geometry.lane_mask.astype(np.uint16)
        self.drivable_votes += road_geometry.drivable_mask.astype(np.uint16)
        self.sampled_frames += 1

    def finalize(self) -> SceneCalibrationV3:
        if self.frame_shape is None or self.background_gray is None or self.lane_votes is None or self.drivable_votes is None:
            return SceneCalibrationV3(
                ready=False,
                confidence=0.0,
                reason="no_bootstrap_frames",
                sampled_frames=self.sampled_frames,
                track_point_count=0,
                stripe_count=0,
            )
        lane_vote_threshold = max(1, int(round(self.sampled_frames * self.lane_vote_threshold_ratio)))
        drivable_vote_threshold = max(1, int(round(self.sampled_frames * self.drivable_vote_threshold_ratio)))
        stable_lane_mask = (self.lane_votes >= lane_vote_threshold).astype(np.uint8)
        stable_drivable_mask = (self.drivable_votes >= drivable_vote_threshold).astype(np.uint8)

        track_axis, motion_residual = _fit_axis_from_points(self.track_points)
        lane_axis, lane_residual, lane_anchor, lane_width_px, lane_point_count = _extract_lane_axis(stable_lane_mask)
        road_edge_axis, road_edge_residual, road_anchor, road_edge_point_count = _extract_road_edge_axis(stable_drivable_mask)

        ok, vp_candidates, _vp_reason = _estimate_vanishing_points(self.background_gray)
        if not ok:
            vp_candidates = []
        stripe_centers, stripe_direction, stripe_threshold, stripe_residual = _detect_cross_markings_v3(
            self.background_gray,
            stable_drivable_mask if np.any(stable_drivable_mask > 0) else None,
        )
        scale_stripe_centers, _scale_stripe_direction, scale_stripe_threshold, scale_stripe_residual = _detect_zebra_centers_v2(
            self.background_gray
        )
        anchor_point = road_anchor or lane_anchor or (self.track_points[-1] if self.track_points else None)
        if anchor_point is None:
            return SceneCalibrationV3(
                ready=False,
                confidence=0.0,
                reason="no_anchor_point",
                sampled_frames=self.sampled_frames,
                track_point_count=len(self.track_points),
                stripe_count=len(stripe_centers),
                vp_candidates=vp_candidates,
                stripe_centers=stripe_centers,
                stripe_direction=stripe_direction,
                stripe_threshold=stripe_threshold,
                lane_width_px=lane_width_px,
                motion_fit_residual_px=motion_residual,
                stripe_fit_residual_px=stripe_residual,
                frame_shape=self.frame_shape,
            )

        axis_cues: list[AxisCue] = []
        if track_axis is not None:
            track_conf = max(0.0, 1.0 - (motion_residual / 140.0))
            axis_cues.append(
                AxisCue(
                    name="track_axis",
                    angle_deg=_angle_deg_from_direction(track_axis.direction),
                    weight=float(self.cue_weights.get("track_axis", 0.15)) * track_conf,
                    confidence=track_conf,
                )
            )
        if lane_axis is not None:
            lane_conf = min(1.0, lane_point_count / 2500.0) * max(0.0, 1.0 - (lane_residual / 180.0))
            axis_cues.append(
                AxisCue(
                    name="lane_axis",
                    angle_deg=_angle_deg_from_direction(lane_axis.direction),
                    weight=float(self.cue_weights.get("lane_axis", 0.35)) * lane_conf,
                    confidence=lane_conf,
                )
            )
        if road_edge_axis is not None:
            edge_conf = min(1.0, road_edge_point_count / 30.0) * max(0.0, 1.0 - (road_edge_residual / 220.0))
            axis_cues.append(
                AxisCue(
                    name="road_edge_axis",
                    angle_deg=_angle_deg_from_direction(road_edge_axis.direction),
                    weight=float(self.cue_weights.get("road_edge_axis", 0.25)) * edge_conf,
                    confidence=edge_conf,
                )
            )
        comparison_cues = [cue for cue in axis_cues if cue.weight > 1e-4]
        vp_axis, raw_selected_vp, vp_error = _choose_vp_axis(
            vp_candidates,
            anchor_point=anchor_point,
            comparison_cues=comparison_cues or [AxisCue("fallback_track", 90.0, 1.0, 1.0)],
        )
        if vp_axis is not None and raw_selected_vp is not None:
            vp_conf = max(0.0, 1.0 - (float(vp_error or 0.0) / 45.0))
            axis_cues.append(
                AxisCue(
                    name="vp_axis",
                    angle_deg=_angle_deg_from_direction(vp_axis.direction),
                    weight=float(self.cue_weights.get("vp_axis", 0.15)) * vp_conf,
                    confidence=vp_conf,
                )
            )
        if stripe_direction is not None:
            cross_marking_angle = _angle_deg_from_direction(stripe_direction)
            tangent_angle = (cross_marking_angle + 90.0) % 180.0
            if comparison_cues:
                weighted_reference = _weighted_orientation_mean_deg(
                    [cue.angle_deg for cue in comparison_cues],
                    [cue.weight for cue in comparison_cues],
                )
                alternate_tangent = (cross_marking_angle - 90.0) % 180.0
                if _angular_error_deg(alternate_tangent, weighted_reference) < _angular_error_deg(tangent_angle, weighted_reference):
                    tangent_angle = alternate_tangent
            stripe_conf = min(1.0, len(stripe_centers) / 3.0) * max(0.0, 1.0 - ((stripe_residual or 0.0) / 45.0))
            axis_cues.append(
                AxisCue(
                    name="cross_marking_axis",
                    angle_deg=tangent_angle,
                    weight=float(self.cue_weights.get("cross_marking_axis", 0.10)) * stripe_conf,
                    confidence=stripe_conf,
                )
            )

        strong_axis_cues = [cue for cue in axis_cues if cue.weight > 1e-4]
        if len(strong_axis_cues) < 2:
            return SceneCalibrationV3(
                ready=False,
                confidence=0.0,
                reason="insufficient_axis_cues",
                sampled_frames=self.sampled_frames,
                track_point_count=len(self.track_points),
                stripe_count=len(stripe_centers),
                selected_vp=raw_selected_vp,
                vp_candidates=vp_candidates,
                stripe_centers=stripe_centers,
                stripe_direction=stripe_direction,
                stripe_threshold=stripe_threshold,
                lane_width_px=lane_width_px,
                motion_fit_residual_px=motion_residual,
                stripe_fit_residual_px=stripe_residual,
                frame_shape=self.frame_shape,
                axis_cues=axis_cues,
            )

        fused_angle_deg, fused_cues, agreement_confidence = _robust_fuse_axis_cues(strong_axis_cues, self.disagreement_threshold_deg)
        fused_axis = _build_line_from_angle(anchor_point, fused_angle_deg)
        if raw_selected_vp is not None:
            selected_vp = _project_vp_to_axis(raw_selected_vp, fused_axis)
            vp_line_distance_px = float(np.linalg.norm(np.asarray(raw_selected_vp) - np.asarray(selected_vp)))
        else:
            stripe_line = _fit_line(stripe_centers) if len(stripe_centers) >= 2 else None
            selected_vp = _line_intersection(fused_axis, stripe_line) if stripe_line is not None else None
            vp_line_distance_px = None
        if selected_vp is None:
            return SceneCalibrationV3(
                ready=False,
                confidence=0.0,
                reason="selected_vp_missing",
                sampled_frames=self.sampled_frames,
                track_point_count=len(self.track_points),
                stripe_count=len(stripe_centers),
                motion_axis=fused_axis,
                vp_candidates=vp_candidates,
                stripe_centers=stripe_centers,
                stripe_direction=stripe_direction,
                stripe_threshold=stripe_threshold,
                lane_width_px=lane_width_px,
                motion_fit_residual_px=motion_residual,
                stripe_fit_residual_px=stripe_residual,
                vp_line_distance_px=vp_line_distance_px,
                frame_shape=self.frame_shape,
                axis_cues=fused_cues,
            )

        strong_projection_scale = None
        vanishing_t = None
        scale_cues: list[ScaleCue] = []
        scale_centers_for_metric = scale_stripe_centers if len(scale_stripe_centers) >= 2 else stripe_centers
        scale_residual_for_metric = scale_stripe_residual if len(scale_stripe_centers) >= 2 else stripe_residual
        scale_threshold_for_metric = scale_stripe_threshold if len(scale_stripe_centers) >= 2 else stripe_threshold
        if len(scale_centers_for_metric) >= 2:
            strong_projection_scale, vanishing_t = _projection_scale_from_stripes(selected_vp, fused_axis, scale_centers_for_metric)
            if strong_projection_scale is not None:
                strong_scale_conf = min(1.0, len(scale_centers_for_metric) / 4.0) * max(0.0, 1.0 - (((scale_residual_for_metric or 0.0)) / 45.0))
                scale_cues.append(
                    ScaleCue(
                        name="cross_marking_scale",
                        projection_scale=strong_projection_scale,
                        strength="strong",
                        confidence=strong_scale_conf,
                    )
                )
        if strong_projection_scale is None and track_axis is not None and len(scale_centers_for_metric) >= 2:
            stripe_line = _fit_line(scale_centers_for_metric)
            classical_vp = _line_intersection(track_axis, stripe_line) if stripe_line is not None else None
            if classical_vp is not None:
                fallback_projection_scale, fallback_vanishing_t = _projection_scale_from_stripes(
                    classical_vp,
                    track_axis,
                    scale_centers_for_metric,
                )
                if fallback_projection_scale is not None:
                    strong_projection_scale = fallback_projection_scale
                    vanishing_t = fallback_vanishing_t
                    scale_cues.append(
                        ScaleCue(
                            name="track_cross_marking_scale",
                            projection_scale=fallback_projection_scale,
                            strength="strong",
                            confidence=0.55,
                        )
                    )

        lane_bounds = _row_bounds(stable_lane_mask, row_step=8, y_min_ratio=0.45)
        weak_projection_scale = _weak_projection_scale_from_lane_width(
            lane_bounds=lane_bounds,
            motion_axis=fused_axis,
            selected_vp=selected_vp,
        )
        if weak_projection_scale is not None:
            weak_scale_conf = min(1.0, len(lane_bounds) / 15.0) * 0.55
            scale_cues.append(
                ScaleCue(
                    name="lane_width_scale",
                    projection_scale=weak_projection_scale,
                    strength="weak",
                    confidence=weak_scale_conf,
                )
            )

        projection_scale = strong_projection_scale or weak_projection_scale
        speed_scale_ready = False
        speed_suppressed_reason = None
        scale_source = None
        strong_scale_name = next((cue.name for cue in scale_cues if cue.strength == "strong"), None)
        if strong_projection_scale is not None:
            if weak_projection_scale is None:
                projection_scale = strong_projection_scale
                speed_scale_ready = True
                scale_source = strong_scale_name or "cross_marking_scale"
            else:
                ratio_delta = abs(strong_projection_scale - weak_projection_scale) / max(strong_projection_scale, weak_projection_scale)
                if ratio_delta <= self.scale_agreement_ratio:
                    projection_scale = float((0.70 * strong_projection_scale) + (0.30 * weak_projection_scale))
                    speed_scale_ready = True
                    scale_source = f"{strong_scale_name or 'cross_marking_scale'}+lane_width_scale"
                else:
                    projection_scale = strong_projection_scale
                    speed_scale_ready = True
                    scale_source = strong_scale_name or "cross_marking_scale"
        elif weak_projection_scale is not None:
            projection_scale = weak_projection_scale
            speed_suppressed_reason = "low_scale_confidence"
            scale_source = "lane_width_scale"
        else:
            speed_suppressed_reason = "no_scale_cue"

        reference_t = min(_line_scalar(center, fused_axis) for center in scale_centers_for_metric) if scale_centers_for_metric else _line_scalar(anchor_point, fused_axis)
        calibration = SceneCalibrationV3(
            ready=False,
            confidence=0.0,
            reason="pending",
            sampled_frames=self.sampled_frames,
            track_point_count=len(self.track_points),
            stripe_count=len(stripe_centers),
            motion_axis=fused_axis,
            selected_vp=selected_vp,
            vp_candidates=vp_candidates,
            stripe_centers=stripe_centers,
            stripe_direction=stripe_direction,
            stripe_threshold=scale_threshold_for_metric,
            projection_scale=projection_scale,
            strong_projection_scale=strong_projection_scale,
            weak_projection_scale=weak_projection_scale,
            speed_scale_ready=speed_scale_ready,
            speed_suppressed_reason=speed_suppressed_reason,
            scale_source=scale_source,
            reference_t=reference_t,
            vanishing_t=vanishing_t if vanishing_t is not None else _line_scalar(selected_vp, fused_axis),
            lane_width_px=lane_width_px,
            motion_fit_residual_px=motion_residual,
            stripe_fit_residual_px=scale_residual_for_metric,
            vp_line_distance_px=vp_line_distance_px,
            frame_shape=self.frame_shape,
            axis_cues=fused_cues,
            scale_cues=scale_cues,
        )
        if projection_scale is None:
            calibration.reason = "projection_scale_failed"
            return calibration

        track_world_longitudinals: list[float] = []
        track_world_laterals: list[float] = []
        for point in self.track_points:
            world_point = calibration.project_ground_point(point)
            if world_point is not None:
                track_world_laterals.append(world_point[0])
                track_world_longitudinals.append(world_point[1])
        if len(track_world_longitudinals) < 2:
            calibration.reason = "track_projection_failed"
            return calibration
        calibration.track_lateral_min_m = float(min(track_world_laterals))
        calibration.track_lateral_max_m = float(max(track_world_laterals))
        calibration.track_longitudinal_min_m = float(min(track_world_longitudinals))
        calibration.track_longitudinal_max_m = float(max(track_world_longitudinals))
        calibration.confidence = _calibration_confidence_v3(
            agreement_confidence=agreement_confidence,
            axis_cues=fused_cues,
            motion_residual=motion_residual,
            stripe_count=len(stripe_centers),
            speed_scale_ready=speed_scale_ready,
        )
        calibration.ready = calibration.confidence >= self.min_calibration_confidence
        calibration.reason = "ok" if calibration.ready else "low_calibration_confidence"
        return calibration


def bootstrap_scene_calibration_v3(
    *,
    input_path,
    vehicle_detector,
    road_geometry_model,
    tracker_config: dict[str, object],
    sample_every_n_frames: int,
    calibration_bootstrap_frames: int,
    low_quality_width: int,
    low_quality_height: int,
    cue_weights: dict[str, float],
    disagreement_threshold_deg: float,
    min_calibration_confidence: float,
    scale_agreement_ratio: float,
) -> SceneCalibrationV3:
    tracker = TrackManager(
        track_high_thresh=float(tracker_config["track_high_thresh"]),
        track_low_thresh=float(tracker_config["track_low_thresh"]),
        new_track_thresh=float(tracker_config["new_track_thresh"]),
        match_thresh=float(tracker_config["match_thresh"]),
        track_buffer=int(tracker_config["track_buffer"]),
        max_candidates_per_frame=int(tracker_config["max_candidates_per_frame"]),
        min_vehicle_area_ratio=float(tracker_config["min_vehicle_area_ratio"]),
        motion_window_frames=int(tracker_config["motion_window_frames"]),
        activation_displacement_px=float(tracker_config["activation_displacement_px"]),
        activation_velocity_px=float(tracker_config["activation_velocity_px"]),
        stationary_displacement_px=float(tracker_config["stationary_displacement_px"]),
        warmup_hits=int(tracker_config["warmup_hits"]),
        lost_ttl_frames=int(tracker_config["lost_ttl_frames"]),
        active_hold_stationary_frames=int(tracker_config["active_hold_stationary_frames"]),
        weights=tracker_config.get("weights"),
    )
    bootstrap = SceneGeometryBootstrapV3(
        calibration_bootstrap_frames=calibration_bootstrap_frames,
        cue_weights=cue_weights,
        disagreement_threshold_deg=disagreement_threshold_deg,
        min_calibration_confidence=min_calibration_confidence,
        scale_agreement_ratio=scale_agreement_ratio,
    )
    capture = cv2.VideoCapture(str(input_path))
    frame_index = 0
    while bootstrap.sampled_frames < calibration_bootstrap_frames:
        success, source_frame = capture.read()
        if not success:
            break
        frame_index += 1
        if frame_index % max(1, int(sample_every_n_frames)) != 0:
            continue
        road_geometry = road_geometry_model.predict_frame(source_frame)
        low_frame = cv2.resize(source_frame, (int(low_quality_width), int(low_quality_height)))
        detections = vehicle_detector.predict(low_frame)
        selection = tracker.update(detections, low_frame.shape)
        source_tracks: list[Track] = []
        scale_x = source_frame.shape[1] / float(low_frame.shape[1])
        scale_y = source_frame.shape[0] / float(low_frame.shape[0])
        preferred_tracks = selection.active_tracks if selection.active_tracks else selection.visible_tracks
        for track in preferred_tracks:
            scaled_bbox = BoundingBox(
                x_min=max(0, int(track.bbox.x_min * scale_x)),
                y_min=max(0, int(track.bbox.y_min * scale_y)),
                x_max=min(int(source_frame.shape[1]), int(track.bbox.x_max * scale_x)),
                y_max=min(int(source_frame.shape[0]), int(track.bbox.y_max * scale_y)),
            )
            source_tracks.append(
                Track(
                    track_id=track.track_id,
                    bbox=scaled_bbox,
                    center_x=(scaled_bbox.x_min + scaled_bbox.x_max) / 2.0,
                    center_y=(scaled_bbox.y_min + scaled_bbox.y_max) / 2.0,
                    age=track.age,
                    miss_count=track.miss_count,
                    vehicle_conf=track.vehicle_conf,
                    area_ratio=track.area_ratio,
                    total_displacement_px=track.total_displacement_px,
                    motion_score=track.motion_score,
                    stationary_frames=track.stationary_frames,
                    velocity_px=track.velocity_px,
                    state=track.state,
                    updated_in_frame=track.updated_in_frame,
                )
            )
        bootstrap.add_sample(source_frame, source_tracks, road_geometry)
    capture.release()
    return bootstrap.finalize()
