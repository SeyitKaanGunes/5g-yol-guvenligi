"""Benchmark-only scene geometry v4 with decoupled scene-axis and speed-axis."""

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
from pipeline.runtime.scene_geometry_v3 import (
    _aggregate_directions,
    _component_principal_direction,
    _direction_from_angle_deg,
    _extract_lane_axis,
    _extract_road_edge_axis,
    _fit_axis_from_points,
    _projection_scale_from_stripes,
    _row_bounds,
)
from pipeline.runtime.tracker import Track, TrackManager
from pipeline.schemas import BoundingBox


_STRIPE_CENTER_SPACING_M = 1.0


@dataclass(slots=True)
class StaticCue:
    name: str
    angle_deg: float
    confidence: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "angle_deg": round(float(self.angle_deg), 3),
            "confidence": round(float(self.confidence), 4),
        }


@dataclass(slots=True)
class CrossLine:
    gate_id: int
    center: tuple[float, float]
    direction: tuple[float, float]
    line_segment: tuple[tuple[int, int], tuple[int, int]]

    def to_dict(self) -> dict[str, object]:
        return {
            "gate_id": int(self.gate_id),
            "center": {"x": round(float(self.center[0]), 2), "y": round(float(self.center[1]), 2)},
            "direction": {"x": round(float(self.direction[0]), 4), "y": round(float(self.direction[1]), 4)},
            "line_segment": {
                "start": {"x": int(self.line_segment[0][0]), "y": int(self.line_segment[0][1])},
                "end": {"x": int(self.line_segment[1][0]), "y": int(self.line_segment[1][1])},
            },
        }


@dataclass(slots=True)
class SceneCalibrationV4:
    ready: bool
    confidence: float
    reason: str
    sampled_frames: int
    track_point_count: int
    stripe_count: int
    scene_axis: SceneLine | None = None
    speed_axis: SceneLine | None = None
    scene_axis_source: str | None = None
    selected_vp_scene: tuple[float, float] | None = None
    selected_vp_speed: tuple[float, float] | None = None
    stripe_centers: list[tuple[float, float]] = field(default_factory=list)
    stripe_direction: tuple[float, float] | None = None
    stripe_threshold: int | None = None
    stripe_fit_residual_px: float | None = None
    projection_scale: float | None = None
    speed_scale_ready: bool = False
    speed_suppressed_reason: str | None = None
    reference_t: float | None = None
    vanishing_t: float | None = None
    track_longitudinal_min_m: float | None = None
    track_longitudinal_max_m: float | None = None
    motion_fit_residual_px: float | None = None
    static_cues: list[StaticCue] = field(default_factory=list)
    cross_lines: list[CrossLine] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "ready": self.ready,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "sampled_frames": int(self.sampled_frames),
            "track_point_count": int(self.track_point_count),
            "stripe_count": int(self.stripe_count),
            "scene_axis_source": self.scene_axis_source,
            "selected_vp_scene": (
                None
                if self.selected_vp_scene is None
                else {"x": round(float(self.selected_vp_scene[0]), 2), "y": round(float(self.selected_vp_scene[1]), 2)}
            ),
            "selected_vp_speed": (
                None
                if self.selected_vp_speed is None
                else {"x": round(float(self.selected_vp_speed[0]), 2), "y": round(float(self.selected_vp_speed[1]), 2)}
            ),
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
            "stripe_fit_residual_px": None if self.stripe_fit_residual_px is None else round(float(self.stripe_fit_residual_px), 3),
            "projection_scale": None if self.projection_scale is None else round(float(self.projection_scale), 4),
            "speed_scale_ready": bool(self.speed_scale_ready),
            "speed_suppressed_reason": self.speed_suppressed_reason,
            "track_longitudinal_min_m": None if self.track_longitudinal_min_m is None else round(float(self.track_longitudinal_min_m), 4),
            "track_longitudinal_max_m": None if self.track_longitudinal_max_m is None else round(float(self.track_longitudinal_max_m), 4),
            "motion_fit_residual_px": None if self.motion_fit_residual_px is None else round(float(self.motion_fit_residual_px), 3),
            "static_cues": [cue.to_dict() for cue in self.static_cues],
            "cross_lines": [line.to_dict() for line in self.cross_lines],
        }

    def project_ground_point(self, image_point: tuple[float, float]) -> tuple[float, float] | None:
        if (
            self.speed_axis is None
            or self.projection_scale is None
            or self.reference_t is None
            or self.vanishing_t is None
        ):
            return None
        point = np.asarray(image_point, dtype=np.float32)
        axis_point = np.asarray(self.speed_axis.point, dtype=np.float32)
        axis_dir = np.asarray(self.speed_axis.direction, dtype=np.float32)
        t_value = float(np.dot(point - axis_point, axis_dir))
        if t_value <= self.vanishing_t + 4.0:
            return None
        reference_depth = 1.0 / max(1e-6, float(self.reference_t - self.vanishing_t))
        depth = 1.0 / max(1e-6, float(t_value - self.vanishing_t))
        longitudinal_m = float(self.projection_scale * (reference_depth - depth))
        local_meters_per_pixel = float(
            self.projection_scale / max(1e-6, float(t_value - self.vanishing_t) ** 2)
        )
        perpendicular_dir = np.asarray((-axis_dir[1], axis_dir[0]), dtype=np.float32)
        lateral_px = float(np.dot(point - axis_point, perpendicular_dir))
        lateral_m = float(lateral_px * local_meters_per_pixel)
        return (lateral_m, longitudinal_m)

    def project_world_point(self, lateral_m: float, longitudinal_m: float) -> tuple[float, float] | None:
        if (
            self.speed_axis is None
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
        axis_point = np.asarray(self.speed_axis.point, dtype=np.float32)
        axis_dir = np.asarray(self.speed_axis.direction, dtype=np.float32)
        perpendicular_dir = np.asarray((-axis_dir[1], axis_dir[0]), dtype=np.float32)
        point = axis_point + (t_value * axis_dir) + (lateral_px * perpendicular_dir)
        return (float(point[0]), float(point[1]))


def _angle_deg_from_direction(direction: tuple[float, float]) -> float:
    return float(math.degrees(math.atan2(float(direction[1]), float(direction[0]))) % 180.0)


def _angular_error_deg(lhs: float, rhs: float) -> float:
    delta = abs(float(lhs) - float(rhs)) % 180.0
    return float(min(delta, 180.0 - delta))


def _weighted_orientation_mean_deg(cues: list[StaticCue]) -> float:
    vx = 0.0
    vy = 0.0
    for cue in cues:
        radians = math.radians(float(cue.angle_deg) * 2.0)
        vx += cue.confidence * math.cos(radians)
        vy += cue.confidence * math.sin(radians)
    if abs(vx) + abs(vy) <= 1e-8:
        return float(cues[0].angle_deg)
    return float((0.5 * math.degrees(math.atan2(vy, vx))) % 180.0)


def _choose_scene_axis(cues: list[StaticCue], *, support_threshold_deg: float = 15.0) -> tuple[float | None, list[StaticCue], str | None]:
    primary = [cue for cue in cues if cue.name in {"cross_marking_axis", "lane_axis", "vp_axis"}]
    if not primary:
        return None, [], None
    best_cluster: list[StaticCue] = []
    best_weight = -1.0
    for cue in primary:
        cluster = [candidate for candidate in primary if _angular_error_deg(candidate.angle_deg, cue.angle_deg) <= support_threshold_deg]
        cluster_weight = sum(candidate.confidence for candidate in cluster)
        if cluster_weight > best_weight:
            best_cluster = cluster
            best_weight = cluster_weight
    if len(best_cluster) < 2:
        return None, [], None
    cue_names = {cue.name for cue in best_cluster}
    if "lane_axis" not in cue_names:
        return None, [], None
    scene_angle = _weighted_orientation_mean_deg(best_cluster)
    source = "+".join(cue.name for cue in best_cluster)
    return scene_angle, best_cluster, source


def _choose_vp_candidate(vp_candidates: list[tuple[float, float]], anchor_point: tuple[float, float], scene_angle_deg: float) -> tuple[float, float] | None:
    best_candidate = None
    best_error = float("inf")
    for candidate in vp_candidates:
        direction = (float(candidate[0] - anchor_point[0]), float(candidate[1] - anchor_point[1]))
        if math.hypot(direction[0], direction[1]) <= 1e-6:
            continue
        angle_deg = _angle_deg_from_direction(direction)
        error = _angular_error_deg(angle_deg, scene_angle_deg)
        if error < best_error:
            best_error = error
            best_candidate = candidate
    return best_candidate


def _build_cross_lines(
    centers: list[tuple[float, float]],
    direction: tuple[float, float],
    *,
    span_px: float = 3400.0,
) -> list[CrossLine]:
    direction_vec = np.asarray(direction, dtype=np.float32)
    norm = float(np.linalg.norm(direction_vec))
    if norm <= 1e-6:
        return []
    direction_vec = direction_vec / norm
    half = direction_vec * float(span_px / 2.0)
    result: list[CrossLine] = []
    for index, center in enumerate(centers):
        center_vec = np.asarray(center, dtype=np.float32)
        start = center_vec - half
        end = center_vec + half
        result.append(
            CrossLine(
                gate_id=index,
                center=center,
                direction=(float(direction_vec[0]), float(direction_vec[1])),
                line_segment=(
                    (int(round(start[0])), int(round(start[1]))),
                    (int(round(end[0])), int(round(end[1]))),
                ),
            )
        )
    return result


def _build_uniform_cross_lines_from_calibration(
    calibration: SceneCalibrationV4,
    *,
    spacing_m: float = _STRIPE_CENTER_SPACING_M,
    lateral_span_m: float = 6.0,
) -> list[CrossLine]:
    if (
        calibration.speed_axis is None
        or calibration.projection_scale is None
        or calibration.reference_t is None
        or calibration.vanishing_t is None
    ):
        return []
    observed_longitudinals: list[float] = []
    for center in calibration.stripe_centers:
        world = calibration.project_ground_point(center)
        if world is not None:
            observed_longitudinals.append(float(world[1]))
    if len(observed_longitudinals) < 2:
        if calibration.stripe_direction is None:
            return []
        return _build_cross_lines(calibration.stripe_centers, calibration.stripe_direction)
    start_longitudinal = float(min(observed_longitudinals))
    end_longitudinal = float(max(observed_longitudinals))
    first_gate = math.floor(start_longitudinal / spacing_m) * spacing_m
    last_gate = math.ceil(end_longitudinal / spacing_m) * spacing_m
    result: list[CrossLine] = []
    gate_index = 0
    current = first_gate
    while current <= (last_gate + 1e-6):
        center = calibration.project_world_point(0.0, current)
        start = calibration.project_world_point(-lateral_span_m, current)
        end = calibration.project_world_point(lateral_span_m, current)
        if center is not None and start is not None and end is not None:
            direction_vec = np.asarray((end[0] - start[0], end[1] - start[1]), dtype=np.float32)
            norm = float(np.linalg.norm(direction_vec))
            if norm > 1e-6:
                direction_vec = direction_vec / norm
                result.append(
                    CrossLine(
                        gate_id=gate_index,
                        center=(float(center[0]), float(center[1])),
                        direction=(float(direction_vec[0]), float(direction_vec[1])),
                        line_segment=(
                            (int(round(start[0])), int(round(start[1]))),
                            (int(round(end[0])), int(round(end[1]))),
                        ),
                    )
                )
                gate_index += 1
        current += spacing_m
    if len(result) >= 2:
        return result
    if calibration.stripe_direction is None:
        return result
    return _build_cross_lines(calibration.stripe_centers, calibration.stripe_direction)


class SceneGeometryBootstrapV4:
    def __init__(self, *, calibration_bootstrap_frames: int) -> None:
        self.calibration_bootstrap_frames = max(1, int(calibration_bootstrap_frames))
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
        self.background_gray = candidate if self.background_gray is None else np.maximum(self.background_gray, candidate)
        self.lane_votes += road_geometry.lane_mask.astype(np.uint16)
        self.drivable_votes += road_geometry.drivable_mask.astype(np.uint16)
        self.sampled_frames += 1

    def finalize(self, *, min_calibration_confidence: float) -> SceneCalibrationV4:
        if self.frame_shape is None or self.background_gray is None or self.lane_votes is None or self.drivable_votes is None:
            return SceneCalibrationV4(False, 0.0, "no_bootstrap_frames", self.sampled_frames, 0, 0)
        lane_mask = (self.lane_votes >= max(1, int(round(self.sampled_frames * 0.12)))).astype(np.uint8)
        drivable_mask = (self.drivable_votes >= max(1, int(round(self.sampled_frames * 0.30)))).astype(np.uint8)

        track_axis, motion_residual = _fit_axis_from_points(self.track_points)
        lane_axis, lane_residual, lane_anchor, _lane_width_px, lane_point_count = _extract_lane_axis(lane_mask)
        road_edge_axis, road_edge_residual, road_anchor, _road_edge_point_count = _extract_road_edge_axis(drivable_mask)
        vp_ok, vp_candidates, _ = _estimate_vanishing_points(self.background_gray)
        if not vp_ok:
            vp_candidates = []

        stripe_centers, stripe_direction, stripe_threshold, stripe_residual = _detect_zebra_centers_v2(self.background_gray)
        anchor_point = road_anchor or lane_anchor or (self.track_points[-1] if self.track_points else None)
        if anchor_point is None or track_axis is None or len(stripe_centers) < 2 or stripe_direction is None:
            return SceneCalibrationV4(
                ready=False,
                confidence=0.0,
                reason="insufficient_landmarks",
                sampled_frames=self.sampled_frames,
                track_point_count=len(self.track_points),
                stripe_count=len(stripe_centers),
                stripe_centers=stripe_centers,
                stripe_direction=stripe_direction,
                stripe_threshold=stripe_threshold,
                motion_fit_residual_px=motion_residual,
                stripe_fit_residual_px=stripe_residual,
            )

        static_cues: list[StaticCue] = []
        cross_marking_angle = _angle_deg_from_direction(stripe_direction)
        cross_tangent = (cross_marking_angle + 90.0) % 180.0
        static_cues.append(StaticCue("cross_marking_axis", cross_tangent, min(1.0, len(stripe_centers) / 4.0)))
        if lane_axis is not None:
            static_cues.append(StaticCue("lane_axis", _angle_deg_from_direction(lane_axis.direction), min(1.0, lane_point_count / 2500.0) * max(0.0, 1.0 - (lane_residual / 220.0))))
        if vp_candidates:
            best_vp = _choose_vp_candidate(vp_candidates, anchor_point, cross_tangent)
            if best_vp is not None:
                vp_angle = _angle_deg_from_direction((best_vp[0] - anchor_point[0], best_vp[1] - anchor_point[1]))
                static_cues.append(StaticCue("vp_axis", vp_angle, 0.55))
            else:
                best_vp = None
        else:
            best_vp = None
        if road_edge_axis is not None:
            static_cues.append(StaticCue("road_edge_axis", _angle_deg_from_direction(road_edge_axis.direction), max(0.0, 1.0 - (road_edge_residual / 260.0))))

        scene_angle, chosen_cues, source = _choose_scene_axis(static_cues)
        scene_axis = None if scene_angle is None else SceneLine(point=anchor_point, direction=_direction_from_angle_deg(scene_angle))
        selected_vp_scene = _choose_vp_candidate(vp_candidates, anchor_point, scene_angle) if (vp_candidates and scene_angle is not None) else None

        stripe_line = _fit_line(stripe_centers)
        selected_vp_speed = _line_intersection(track_axis, stripe_line) if stripe_line is not None else None
        if selected_vp_speed is None:
            return SceneCalibrationV4(
                ready=False,
                confidence=0.0,
                reason="speed_vp_missing",
                sampled_frames=self.sampled_frames,
                track_point_count=len(self.track_points),
                stripe_count=len(stripe_centers),
                scene_axis=scene_axis,
                speed_axis=track_axis,
                scene_axis_source=source,
                selected_vp_scene=selected_vp_scene,
                stripe_centers=stripe_centers,
                stripe_direction=stripe_direction,
                stripe_threshold=stripe_threshold,
                motion_fit_residual_px=motion_residual,
                stripe_fit_residual_px=stripe_residual,
                static_cues=static_cues,
            )

        projection_scale, vanishing_t = _projection_scale_from_stripes(selected_vp_speed, track_axis, stripe_centers)
        if projection_scale is None or vanishing_t is None:
            return SceneCalibrationV4(
                ready=False,
                confidence=0.0,
                reason="projection_scale_failed",
                sampled_frames=self.sampled_frames,
                track_point_count=len(self.track_points),
                stripe_count=len(stripe_centers),
                scene_axis=scene_axis,
                speed_axis=track_axis,
                scene_axis_source=source,
                selected_vp_scene=selected_vp_scene,
                selected_vp_speed=selected_vp_speed,
                stripe_centers=stripe_centers,
                stripe_direction=stripe_direction,
                stripe_threshold=stripe_threshold,
                motion_fit_residual_px=motion_residual,
                stripe_fit_residual_px=stripe_residual,
                static_cues=static_cues,
            )

        reference_t = min(_line_scalar(center, track_axis) for center in stripe_centers)
        calibration = SceneCalibrationV4(
            ready=False,
            confidence=0.0,
            reason="pending",
            sampled_frames=self.sampled_frames,
            track_point_count=len(self.track_points),
            stripe_count=len(stripe_centers),
            scene_axis=scene_axis,
            speed_axis=track_axis,
            scene_axis_source=source,
            selected_vp_scene=selected_vp_scene,
            selected_vp_speed=selected_vp_speed,
            stripe_centers=stripe_centers,
            stripe_direction=stripe_direction,
            stripe_threshold=stripe_threshold,
            stripe_fit_residual_px=stripe_residual,
            projection_scale=projection_scale,
            speed_scale_ready=True,
            reference_t=reference_t,
            vanishing_t=vanishing_t,
            motion_fit_residual_px=motion_residual,
            static_cues=static_cues,
            cross_lines=[],
        )
        calibration.cross_lines = _build_uniform_cross_lines_from_calibration(calibration)
        longitudinals: list[float] = []
        for point in self.track_points:
            world = calibration.project_ground_point(point)
            if world is not None:
                longitudinals.append(world[1])
        if len(longitudinals) < 2:
            calibration.reason = "track_projection_failed"
            return calibration
        calibration.track_longitudinal_min_m = float(min(longitudinals))
        calibration.track_longitudinal_max_m = float(max(longitudinals))
        stripe_count_conf = min(1.0, 0.60 + max(0.0, len(stripe_centers) - 2) * 0.15)
        stripe_fit_conf = max(0.0, 1.0 - (float(stripe_residual or 999.0) / 60.0))
        motion_fit_conf = max(0.0, 1.0 - (float(motion_residual or 999.0) / 180.0))
        speed_conf = min(1.0, (0.45 * stripe_count_conf) + (0.35 * stripe_fit_conf) + (0.20 * motion_fit_conf))
        calibration.confidence = float(speed_conf if scene_axis is None else min(1.0, max(speed_conf, sum(cue.confidence for cue in chosen_cues) / max(1.0, len(chosen_cues)))))
        calibration.ready = calibration.confidence >= float(min_calibration_confidence) and len(calibration.cross_lines) >= 2
        if calibration.ready:
            calibration.reason = "ok" if scene_axis is not None else "speed_only_no_scene_axis"
        else:
            calibration.reason = "insufficient_cross_lines" if len(calibration.cross_lines) < 2 else "low_geometry_confidence"
        return calibration


def bootstrap_scene_calibration_v4(
    *,
    input_path,
    vehicle_detector,
    road_geometry_model,
    tracker_config: dict[str, object],
    sample_every_n_frames: int,
    calibration_bootstrap_frames: int,
    low_quality_width: int,
    low_quality_height: int,
    min_calibration_confidence: float,
) -> SceneCalibrationV4:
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
    bootstrap = SceneGeometryBootstrapV4(calibration_bootstrap_frames=calibration_bootstrap_frames)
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
    return bootstrap.finalize(min_calibration_confidence=min_calibration_confidence)
