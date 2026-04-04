"""Benchmark-only gate-based trajectory and speed estimation for v3."""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field

from pipeline.runtime.scene_geometry_v3 import SceneCalibrationV3


@dataclass(slots=True)
class SpeedGateV3:
    gate_id: int
    longitudinal_m: float
    image_point: tuple[float, float]


@dataclass(slots=True)
class TrajectoryMetricsV3:
    valid: bool
    calibration_confidence: float
    image_point: tuple[int, int]
    image_trail: list[tuple[int, int]]
    world_point_m: tuple[float, float] | None
    heading_deg: float | None
    gate_id: int | None
    suppressed_reason: str | None = None


@dataclass(slots=True)
class SpeedMetricsV3:
    valid: bool
    calibration_confidence: float
    speed_kmh: float | None
    gate_id: int | None
    suppressed_reason: str | None = None


@dataclass(slots=True)
class TrackGateStateV3:
    image_history: deque[tuple[int, tuple[float, float]]] = field(default_factory=deque)
    world_history: deque[tuple[int, tuple[float, float]]] = field(default_factory=deque)
    recent_speeds_kmh: deque[float] = field(default_factory=deque)
    gate_crossing_times_ms: dict[int, float] = field(default_factory=dict)
    last_gate_id: int | None = None
    smoothed_speed_kmh: float | None = None
    heading_deg: float | None = None
    last_speed_update_ms: int | None = None


def build_track_gate_state_v3(*, trajectory_history_frames: int, speed_window_frames: int) -> TrackGateStateV3:
    return TrackGateStateV3(
        image_history=deque(maxlen=max(2, int(trajectory_history_frames))),
        world_history=deque(maxlen=max(2, int(trajectory_history_frames))),
        recent_speeds_kmh=deque(maxlen=max(1, int(speed_window_frames))),
    )


def clear_track_gate_state_v3(state: TrackGateStateV3) -> None:
    state.image_history.clear()
    state.world_history.clear()
    state.recent_speeds_kmh.clear()
    state.gate_crossing_times_ms.clear()
    state.last_gate_id = None
    state.smoothed_speed_kmh = None
    state.heading_deg = None
    state.last_speed_update_ms = None


def build_speed_gates_v3(
    calibration: SceneCalibrationV3,
    *,
    gate_stride_m: float,
    min_gate_count: int = 2,
) -> list[SpeedGateV3]:
    if (
        not calibration.ready
        or calibration.track_longitudinal_min_m is None
        or calibration.track_longitudinal_max_m is None
    ):
        return []
    gate_spacing_m = max(0.5, float(gate_stride_m))
    start_longitudinal = math.floor((calibration.track_longitudinal_min_m + 0.5) / gate_spacing_m) * gate_spacing_m
    gates: list[SpeedGateV3] = []
    gate_id = 0
    longitudinal = start_longitudinal
    while longitudinal <= (calibration.track_longitudinal_max_m - 0.5):
        image_point = calibration.point_on_axis_for_longitudinal(longitudinal)
        if image_point is not None:
            gates.append(
                SpeedGateV3(
                    gate_id=gate_id,
                    longitudinal_m=float(longitudinal),
                    image_point=image_point,
                )
            )
            gate_id += 1
        longitudinal += gate_spacing_m
    if len(gates) < min_gate_count:
        return []
    return gates


def _wrap_heading_delta_deg(current: float, previous: float) -> float:
    delta = current - previous
    while delta > 180.0:
        delta -= 360.0
    while delta < -180.0:
        delta += 360.0
    return delta


def update_track_trajectory_and_speed_v3(
    state: TrackGateStateV3,
    *,
    calibration: SceneCalibrationV3,
    gates: list[SpeedGateV3],
    image_point: tuple[float, float],
    timestamp_ms: int,
    speed_ema_alpha: float,
    max_longitudinal_accel_kmh_per_s: float,
) -> tuple[TrajectoryMetricsV3, SpeedMetricsV3]:
    image_point_int = (int(round(image_point[0])), int(round(image_point[1])))
    if not calibration.ready:
        clear_track_gate_state_v3(state)
        suppressed = "low_calibration"
        return (
            TrajectoryMetricsV3(
                valid=False,
                calibration_confidence=float(calibration.confidence),
                image_point=image_point_int,
                image_trail=[],
                world_point_m=None,
                heading_deg=None,
                gate_id=None,
                suppressed_reason=suppressed,
            ),
            SpeedMetricsV3(
                valid=False,
                calibration_confidence=float(calibration.confidence),
                speed_kmh=None,
                gate_id=None,
                suppressed_reason=suppressed,
            ),
        )
    if len(gates) < 2:
        clear_track_gate_state_v3(state)
        suppressed = "insufficient_gates"
        return (
            TrajectoryMetricsV3(
                valid=False,
                calibration_confidence=float(calibration.confidence),
                image_point=image_point_int,
                image_trail=[],
                world_point_m=None,
                heading_deg=None,
                gate_id=None,
                suppressed_reason=suppressed,
            ),
            SpeedMetricsV3(
                valid=False,
                calibration_confidence=float(calibration.confidence),
                speed_kmh=None,
                gate_id=None,
                suppressed_reason=suppressed,
            ),
        )
    world_point = calibration.project_ground_point(image_point)
    if world_point is None:
        clear_track_gate_state_v3(state)
        suppressed = "projection_failed"
        return (
            TrajectoryMetricsV3(
                valid=False,
                calibration_confidence=float(calibration.confidence),
                image_point=image_point_int,
                image_trail=[],
                world_point_m=None,
                heading_deg=None,
                gate_id=None,
                suppressed_reason=suppressed,
            ),
            SpeedMetricsV3(
                valid=False,
                calibration_confidence=float(calibration.confidence),
                speed_kmh=None,
                gate_id=None,
                suppressed_reason=suppressed,
            ),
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
    current_longitudinal = float(world_point[1])
    new_speed_observation = False
    if len(state.world_history) >= 2:
        previous_timestamp_ms, previous_world = state.world_history[-2]
        previous_longitudinal = float(previous_world[1])
        for gate in gates:
            previous_side = previous_longitudinal - gate.longitudinal_m
            current_side = current_longitudinal - gate.longitudinal_m
            if previous_side == current_side:
                continue
            if previous_side == 0.0 or current_side == 0.0 or ((previous_side < 0.0) != (current_side < 0.0)):
                denominator = previous_side - current_side
                ratio = 0.5 if abs(denominator) <= 1e-6 else float(previous_side / denominator)
                ratio = max(0.0, min(1.0, ratio))
                crossing_timestamp_ms = float(previous_timestamp_ms + (ratio * (timestamp_ms - previous_timestamp_ms)))
                last_crossing_time = state.gate_crossing_times_ms.get(gate.gate_id)
                if last_crossing_time is not None and abs(crossing_timestamp_ms - last_crossing_time) < 250.0:
                    continue
                state.gate_crossing_times_ms[gate.gate_id] = crossing_timestamp_ms
                current_gate_id = gate.gate_id
                if gate.gate_id > 0 and (gate.gate_id - 1) in state.gate_crossing_times_ms:
                    previous_gate = next(candidate for candidate in gates if candidate.gate_id == gate.gate_id - 1)
                    gate_distance_m = gate.longitudinal_m - previous_gate.longitudinal_m
                    gate_dt_s = max(1e-3, (crossing_timestamp_ms - state.gate_crossing_times_ms[gate.gate_id - 1]) / 1000.0)
                    raw_speed_kmh = max(0.0, float(gate_distance_m / gate_dt_s) * 3.6)
                    state.recent_speeds_kmh.append(raw_speed_kmh)
                    new_speed_observation = True
                state.last_gate_id = gate.gate_id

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

    trajectory_metrics = TrajectoryMetricsV3(
        valid=True,
        calibration_confidence=float(calibration.confidence),
        image_point=image_point_int,
        image_trail=image_trail,
        world_point_m=(float(world_point[0]), float(world_point[1])),
        heading_deg=heading_deg,
        gate_id=current_gate_id,
        suppressed_reason=None,
    )
    speed_metrics = SpeedMetricsV3(
        valid=speed_valid and state.smoothed_speed_kmh is not None,
        calibration_confidence=float(calibration.confidence),
        speed_kmh=state.smoothed_speed_kmh if speed_valid else None,
        gate_id=current_gate_id,
        suppressed_reason=None if speed_valid else suppressed_reason,
    )
    return trajectory_metrics, speed_metrics
