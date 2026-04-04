from __future__ import annotations

from pipeline.runtime.scene_geometry import SceneLine
from pipeline.runtime.scene_geometry_v2 import SceneCalibrationV2
from pipeline.runtime.speed_gates_v5 import build_sparse_speed_gates_v5, sparse_gate_line_segment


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
        stripe_centers=[(120.0, 220.0), (120.0, 180.0), (120.0, 140.0)],
        stripe_direction=(1.0, 0.0),
        projection_scale=12000.0,
        reference_t=180.0,
        vanishing_t=-120.0,
        track_longitudinal_min_m=0.0,
        track_longitudinal_max_m=8.0,
    )


def test_build_sparse_speed_gates_v5_returns_two_or_three_gates() -> None:
    gates = build_sparse_speed_gates_v5(_calibration())
    assert 2 <= len(gates) <= 3
    assert gates[0].longitudinal_m < gates[-1].longitudinal_m


def test_sparse_gate_line_segment_uses_gate_image_center() -> None:
    calibration = _calibration()
    gates = build_sparse_speed_gates_v5(calibration)
    assert gates
    segment = sparse_gate_line_segment(calibration, gates[0])
    assert segment is not None
    start, end = segment
    assert start != end
