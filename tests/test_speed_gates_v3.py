from __future__ import annotations

from pipeline.runtime.scene_geometry import SceneLine
from pipeline.runtime.scene_geometry_v3 import SceneCalibrationV3
from pipeline.runtime.speed_gates_v3 import (
    build_speed_gates_v3,
    build_track_gate_state_v3,
    update_track_trajectory_and_speed_v3,
)


def _calibration(*, speed_scale_ready: bool) -> SceneCalibrationV3:
    return SceneCalibrationV3(
        ready=True,
        confidence=0.82,
        reason="ok",
        sampled_frames=12,
        track_point_count=12,
        stripe_count=3,
        motion_axis=SceneLine(point=(100.0, 300.0), direction=(0.0, -1.0)),
        selected_vp=(100.0, 0.0),
        projection_scale=12000.0,
        strong_projection_scale=12000.0 if speed_scale_ready else None,
        weak_projection_scale=11000.0 if not speed_scale_ready else None,
        speed_scale_ready=speed_scale_ready,
        speed_suppressed_reason=None if speed_scale_ready else "low_scale_confidence",
        scale_source="cross_marking_scale" if speed_scale_ready else "lane_width_scale",
        reference_t=180.0,
        vanishing_t=-120.0,
        track_longitudinal_min_m=0.0,
        track_longitudinal_max_m=8.0,
    )


def test_speed_gates_v3_suppresses_speed_when_only_weak_scale_exists() -> None:
    calibration = _calibration(speed_scale_ready=False)
    gates = build_speed_gates_v3(calibration, gate_stride_m=3.0, min_gate_count=2)
    state = build_track_gate_state_v3(trajectory_history_frames=12, speed_window_frames=4)
    first_point = calibration.point_on_axis_for_longitudinal(-0.5)
    second_point = calibration.point_on_axis_for_longitudinal(3.2)
    assert first_point is not None and second_point is not None
    trajectory_metrics, speed_metrics = update_track_trajectory_and_speed_v3(
        state,
        calibration=calibration,
        gates=gates,
        image_point=first_point,
        timestamp_ms=1000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    assert trajectory_metrics.valid
    assert not speed_metrics.valid
    assert speed_metrics.suppressed_reason == "low_scale_confidence"
    trajectory_metrics, speed_metrics = update_track_trajectory_and_speed_v3(
        state,
        calibration=calibration,
        gates=gates,
        image_point=second_point,
        timestamp_ms=2000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    assert trajectory_metrics.valid
    assert speed_metrics.speed_kmh is None


def test_speed_gates_v3_emits_speed_when_strong_scale_is_ready() -> None:
    calibration = _calibration(speed_scale_ready=True)
    gates = build_speed_gates_v3(calibration, gate_stride_m=3.0, min_gate_count=2)
    state = build_track_gate_state_v3(trajectory_history_frames=12, speed_window_frames=4)
    first_point = calibration.point_on_axis_for_longitudinal(-0.5)
    second_point = calibration.point_on_axis_for_longitudinal(3.2)
    third_point = calibration.point_on_axis_for_longitudinal(6.4)
    assert first_point is not None and second_point is not None and third_point is not None
    update_track_trajectory_and_speed_v3(
        state,
        calibration=calibration,
        gates=gates,
        image_point=first_point,
        timestamp_ms=1000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    update_track_trajectory_and_speed_v3(
        state,
        calibration=calibration,
        gates=gates,
        image_point=second_point,
        timestamp_ms=2000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    _trajectory_metrics, speed_metrics = update_track_trajectory_and_speed_v3(
        state,
        calibration=calibration,
        gates=gates,
        image_point=third_point,
        timestamp_ms=3000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    assert speed_metrics.valid
    assert speed_metrics.speed_kmh is not None
    assert speed_metrics.speed_kmh >= 0.0
