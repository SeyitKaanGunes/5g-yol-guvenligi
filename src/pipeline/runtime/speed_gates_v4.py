"""Benchmark-only speed and trajectory metrics for v4."""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field

from pipeline.runtime.scene_geometry_v4 import CrossLine, SceneCalibrationV4


@dataclass(slots=True)
class TrajectoryMetricsV4:
    valid: bool
    calibration_confidence: float
    image_point: tuple[int, int]
    image_trail: list[tuple[int, int]]
    world_point_m: tuple[float, float] | None
    heading_deg: float | None
    gate_id: int | None
    suppressed_reason: str | None = None


@dataclass(slots=True)
class SpeedMetricsV4:
    valid: bool
    calibration_confidence: float
    speed_kmh: float | None
    gate_id: int | None
    suppressed_reason: str | None = None


@dataclass(slots=True)
class TrackGateStateV4:
    image_history: deque[tuple[int, tuple[float, float]]] = field(default_factory=deque)
    world_history: deque[tuple[int, tuple[float, float]]] = field(default_factory=deque)
    recent_speeds_kmh: deque[float] = field(default_factory=deque)
    gate_crossing_times_ms: dict[int, float] = field(default_factory=dict)
    last_gate_id: int | None = None
    smoothed_speed_kmh: float | None = None
    heading_deg: float | None = None
    last_speed_update_ms: int | None = None


def build_track_gate_state_v4(*, trajectory_history_frames: int, speed_window_frames: int) -> TrackGateStateV4:
    return TrackGateStateV4(
        image_history=deque(maxlen=max(2, int(trajectory_history_frames))),
        world_history=deque(maxlen=max(2, int(trajectory_history_frames))),
        recent_speeds_kmh=deque(maxlen=max(1, int(speed_window_frames))),
    )


def clear_track_gate_state_v4(state: TrackGateStateV4) -> None:
    state.image_history.clear()
    state.world_history.clear()
    state.recent_speeds_kmh.clear()
    state.gate_crossing_times_ms.clear()
    state.last_gate_id = None
    state.smoothed_speed_kmh = None
    state.heading_deg = None
    state.last_speed_update_ms = None


def _wrap_heading_delta_deg(current: float, previous: float) -> float:
    delta = current - previous
    while delta > 180.0:
        delta -= 360.0
    while delta < -180.0:
        delta += 360.0
    return delta


def _point_line_side(point: tuple[float, float], line: CrossLine) -> float:
    (x1, y1), (x2, y2) = line.line_segment
    return ((point[0] - x1) * (y2 - y1)) - ((point[1] - y1) * (x2 - x1))


def _crossing_time_ms(
    previous_point: tuple[float, float],
    current_point: tuple[float, float],
    previous_timestamp_ms: int,
    current_timestamp_ms: int,
    line: CrossLine,
) -> float | None:
    previous_side = _point_line_side(previous_point, line)
    current_side = _point_line_side(current_point, line)
    if previous_side == current_side:
        return None
    if previous_side == 0.0 or current_side == 0.0 or ((previous_side < 0.0) != (current_side < 0.0)):
        denominator = previous_side - current_side
        ratio = 0.5 if abs(denominator) <= 1e-6 else float(previous_side / denominator)
        ratio = max(0.0, min(1.0, ratio))
        return float(previous_timestamp_ms + (ratio * (current_timestamp_ms - previous_timestamp_ms)))
    return None


def update_track_metrics_v4(
    state: TrackGateStateV4,
    *,
    calibration: SceneCalibrationV4,
    cross_lines: list[CrossLine],
    image_point: tuple[float, float],
    timestamp_ms: int,
    speed_ema_alpha: float,
    max_longitudinal_accel_kmh_per_s: float,
) -> tuple[TrajectoryMetricsV4, SpeedMetricsV4]:
    image_point_int = (int(round(image_point[0])), int(round(image_point[1])))
    if not calibration.ready or calibration.speed_axis is None:
        clear_track_gate_state_v4(state)
        reason = "low_calibration"
        return (
            TrajectoryMetricsV4(False, float(calibration.confidence), image_point_int, [], None, None, None, reason),
            SpeedMetricsV4(False, float(calibration.confidence), None, None, reason),
        )
    if len(cross_lines) < 2:
        clear_track_gate_state_v4(state)
        reason = "insufficient_cross_lines"
        return (
            TrajectoryMetricsV4(False, float(calibration.confidence), image_point_int, [], None, None, None, reason),
            SpeedMetricsV4(False, float(calibration.confidence), None, None, reason),
        )
    world_point = calibration.project_ground_point(image_point)
    if world_point is None:
        clear_track_gate_state_v4(state)
        reason = "projection_failed"
        return (
            TrajectoryMetricsV4(False, float(calibration.confidence), image_point_int, [], None, None, None, reason),
            SpeedMetricsV4(False, float(calibration.confidence), None, None, reason),
        )

    state.image_history.append((timestamp_ms, image_point))
    state.world_history.append((timestamp_ms, world_point))
    image_trail = [(int(round(point[0])), int(round(point[1]))) for _, point in state.image_history]
    heading_deg = state.heading_deg
    if len(state.world_history) >= 2:
        previous_timestamp_ms, previous_world = state.world_history[-2]
        delta_x = float(world_point[0] - previous_world[0])
        delta_y = float(world_point[1] - previous_world[1])
        if abs(delta_x) + abs(delta_y) > 1e-6:
            heading_deg = float(math.degrees(math.atan2(delta_x, delta_y)))
            state.heading_deg = heading_deg

    current_gate_id = state.last_gate_id
    new_speed_observation = False
    if len(state.image_history) >= 2:
        previous_timestamp_ms, previous_point = state.image_history[-2]
        for line in cross_lines:
            crossing_timestamp_ms = _crossing_time_ms(previous_point, image_point, previous_timestamp_ms, timestamp_ms, line)
            if crossing_timestamp_ms is None:
                continue
            last_crossing_time = state.gate_crossing_times_ms.get(line.gate_id)
            if last_crossing_time is not None and abs(crossing_timestamp_ms - last_crossing_time) < 250.0:
                continue
            state.gate_crossing_times_ms[line.gate_id] = crossing_timestamp_ms
            current_gate_id = line.gate_id
            previous_gate_id = max([gate_id for gate_id in state.gate_crossing_times_ms if gate_id < line.gate_id], default=-1)
            if previous_gate_id >= 0:
                gate_distance_m = float(line.gate_id - previous_gate_id) * 1.0
                gate_dt_s = max(1e-3, (crossing_timestamp_ms - state.gate_crossing_times_ms[previous_gate_id]) / 1000.0)
                raw_speed_kmh = max(0.0, float(gate_distance_m / gate_dt_s) * 3.6)
                state.recent_speeds_kmh.append(raw_speed_kmh)
                new_speed_observation = True
            state.last_gate_id = line.gate_id

    speed_valid = bool(calibration.speed_scale_ready)
    suppressed_reason = None if speed_valid else (calibration.speed_suppressed_reason or "low_scale_confidence")
    if speed_valid and state.recent_speeds_kmh and new_speed_observation:
        median_speed_kmh = float(statistics.median(state.recent_speeds_kmh))
        smoothed_speed_kmh = median_speed_kmh if state.smoothed_speed_kmh is None else (
            (float(speed_ema_alpha) * median_speed_kmh) + ((1.0 - float(speed_ema_alpha)) * state.smoothed_speed_kmh)
        )
        if state.last_speed_update_ms is not None and state.smoothed_speed_kmh is not None:
            max_delta_speed = float(max_longitudinal_accel_kmh_per_s) * max(1e-3, (timestamp_ms - state.last_speed_update_ms) / 1000.0)
            smoothed_speed_kmh = max(0.0, min(smoothed_speed_kmh, state.smoothed_speed_kmh + max_delta_speed))
        if state.heading_deg is not None and heading_deg is not None and state.smoothed_speed_kmh is not None and len(state.world_history) >= 2:
            heading_delta = abs(_wrap_heading_delta_deg(heading_deg, state.heading_deg))
            if heading_delta > 25.0:
                smoothed_speed_kmh = min(smoothed_speed_kmh, (state.smoothed_speed_kmh or smoothed_speed_kmh) + 6.0)
        state.smoothed_speed_kmh = smoothed_speed_kmh
        state.last_speed_update_ms = timestamp_ms
    elif not speed_valid:
        state.smoothed_speed_kmh = None

    return (
        TrajectoryMetricsV4(
            valid=True,
            calibration_confidence=float(calibration.confidence),
            image_point=image_point_int,
            image_trail=image_trail,
            world_point_m=(float(world_point[0]), float(world_point[1])),
            heading_deg=heading_deg,
            gate_id=current_gate_id,
            suppressed_reason=None,
        ),
        SpeedMetricsV4(
            valid=speed_valid and state.smoothed_speed_kmh is not None,
            calibration_confidence=float(calibration.confidence),
            speed_kmh=state.smoothed_speed_kmh if speed_valid else None,
            gate_id=current_gate_id,
            suppressed_reason=suppressed_reason,
        ),
    )
