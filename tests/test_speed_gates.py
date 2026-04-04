from __future__ import annotations

from pipeline.runtime.scene_geometry import SceneLine
from pipeline.runtime.scene_geometry_v2 import SceneCalibrationV2
from pipeline.runtime.speed_gates import (
    build_speed_gates,
    build_track_gate_state,
    update_track_speed_gates,
)


def _calibration() -> SceneCalibrationV2:
    return SceneCalibrationV2(
        ready=True,
        confidence=0.88,
        reason="ok",
        sampled_frames=12,
        track_point_count=12,
        stripe_count=4,
        motion_axis=SceneLine(point=(100.0, 300.0), direction=(0.0, -1.0)),
        selected_vp=(100.0, 0.0),
        stripe_centers=[(100.0, 180.0), (100.0, 150.0), (100.0, 130.0)],
        projection_scale=12000.0,
        reference_t=180.0,
        vanishing_t=-120.0,
        track_longitudinal_min_m=0.0,
        track_longitudinal_max_m=8.0,
    )


def test_build_speed_gates_returns_visible_gates() -> None:
    gates = build_speed_gates(_calibration(), gate_stride_intervals=3, min_gate_count=2)
    assert len(gates) >= 2
    assert gates[0].gate_id == 0
    assert gates[1].longitudinal_m > gates[0].longitudinal_m


def test_update_track_speed_gates_estimates_positive_speed() -> None:
    calibration = _calibration()
    gates = build_speed_gates(calibration, gate_stride_intervals=3, min_gate_count=2)
    state = build_track_gate_state(trajectory_history_frames=12, speed_window_frames=4, contact_point_window_frames=1)
    first_point = calibration.point_on_axis_for_longitudinal(-0.5)
    second_point = calibration.point_on_axis_for_longitudinal(3.2)
    third_point = calibration.point_on_axis_for_longitudinal(6.4)
    assert first_point is not None and second_point is not None and third_point is not None
    first = update_track_speed_gates(
        state,
        calibration=calibration,
        gates=gates,
        image_point=first_point,
        timestamp_ms=1000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    second = update_track_speed_gates(
        state,
        calibration=calibration,
        gates=gates,
        image_point=second_point,
        timestamp_ms=2000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    third = update_track_speed_gates(
        state,
        calibration=calibration,
        gates=gates,
        image_point=third_point,
        timestamp_ms=3000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    assert first.valid
    assert second.valid
    assert third.valid
    assert third.speed_kmh is not None
    assert third.speed_kmh >= 0.0


def test_update_track_speed_gates_warms_up_before_second_interval() -> None:
    calibration = _calibration()
    gates = build_speed_gates(calibration, gate_stride_intervals=3, min_gate_count=2)
    state = build_track_gate_state(trajectory_history_frames=12, speed_window_frames=4)
    first_point = calibration.point_on_axis_for_longitudinal(-0.5)
    second_point = calibration.point_on_axis_for_longitudinal(3.2)
    assert first_point is not None and second_point is not None
    update_track_speed_gates(
        state,
        calibration=calibration,
        gates=gates,
        image_point=first_point,
        timestamp_ms=1000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    second = update_track_speed_gates(
        state,
        calibration=calibration,
        gates=gates,
        image_point=second_point,
        timestamp_ms=2000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    assert second.valid
    assert not second.speed_valid
    assert second.speed_status == "warming_up"
    assert second.speed_kmh is None


def test_update_track_speed_gates_suppresses_on_reverse_longitudinal() -> None:
    calibration = _calibration()
    gates = build_speed_gates(calibration, gate_stride_intervals=3, min_gate_count=2)
    state = build_track_gate_state(trajectory_history_frames=12, speed_window_frames=4)
    first_point = calibration.point_on_axis_for_longitudinal(3.2)
    reverse_point = calibration.point_on_axis_for_longitudinal(2.8)
    assert first_point is not None and reverse_point is not None
    update_track_speed_gates(
        state,
        calibration=calibration,
        gates=gates,
        image_point=first_point,
        timestamp_ms=1000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    reverse = update_track_speed_gates(
        state,
        calibration=calibration,
        gates=gates,
        image_point=reverse_point,
        timestamp_ms=1060,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
        reverse_longitudinal_tolerance_m=0.05,
    )
    assert reverse.valid
    assert not reverse.speed_valid
    assert reverse.speed_status == "suppressed_low_reliability"
