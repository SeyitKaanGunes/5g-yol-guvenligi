from __future__ import annotations

from pipeline.runtime.scene_geometry import SceneLine
from pipeline.runtime.scene_geometry_v4 import CrossLine, SceneCalibrationV4
from pipeline.runtime.speed_gates_v4 import (
    build_track_gate_state_v4,
    update_track_metrics_v4,
)


def _calibration() -> SceneCalibrationV4:
    return SceneCalibrationV4(
        ready=True,
        confidence=0.82,
        reason="ok",
        sampled_frames=12,
        track_point_count=12,
        stripe_count=3,
        scene_axis=SceneLine(point=(100.0, 300.0), direction=(0.0, -1.0)),
        speed_axis=SceneLine(point=(100.0, 300.0), direction=(0.0, -1.0)),
        scene_axis_source="cross_marking_axis+vp_axis",
        selected_vp_speed=(100.0, 0.0),
        stripe_centers=[(100.0, 260.0), (100.0, 220.0), (100.0, 180.0)],
        stripe_direction=(1.0, 0.0),
        projection_scale=12000.0,
        speed_scale_ready=True,
        reference_t=180.0,
        vanishing_t=-120.0,
        track_longitudinal_min_m=0.0,
        track_longitudinal_max_m=8.0,
        cross_lines=[
            CrossLine(0, (100.0, 260.0), (1.0, 0.0), ((40, 260), (160, 260))),
            CrossLine(1, (100.0, 220.0), (1.0, 0.0), ((40, 220), (160, 220))),
            CrossLine(2, (100.0, 180.0), (1.0, 0.0), ((40, 180), (160, 180))),
        ],
    )


def test_speed_gates_v4_emits_speed_from_real_cross_lines() -> None:
    calibration = _calibration()
    state = build_track_gate_state_v4(trajectory_history_frames=12, speed_window_frames=4)
    update_track_metrics_v4(
        state,
        calibration=calibration,
        cross_lines=calibration.cross_lines,
        image_point=(100.0, 280.0),
        timestamp_ms=1000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    update_track_metrics_v4(
        state,
        calibration=calibration,
        cross_lines=calibration.cross_lines,
        image_point=(100.0, 240.0),
        timestamp_ms=2000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    _trajectory_metrics, speed_metrics = update_track_metrics_v4(
        state,
        calibration=calibration,
        cross_lines=calibration.cross_lines,
        image_point=(100.0, 200.0),
        timestamp_ms=3000,
        speed_ema_alpha=0.35,
        max_longitudinal_accel_kmh_per_s=16.2,
    )
    assert speed_metrics.valid
    assert speed_metrics.speed_kmh is not None
    assert speed_metrics.speed_kmh > 0.0
