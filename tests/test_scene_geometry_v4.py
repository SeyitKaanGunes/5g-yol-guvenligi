from __future__ import annotations

from pipeline.runtime.scene_geometry_v4 import StaticCue, _choose_scene_axis


def test_choose_scene_axis_prefers_static_cluster_over_outlier() -> None:
    scene_angle, cues, source = _choose_scene_axis(
        [
            StaticCue("cross_marking_axis", 88.0, 0.8),
            StaticCue("lane_axis", 92.0, 0.6),
            StaticCue("vp_axis", 86.0, 0.5),
            StaticCue("road_edge_axis", 64.0, 0.9),
        ]
    )
    assert scene_angle is not None
    assert 84.0 <= scene_angle <= 94.0
    assert source is not None
    assert "cross_marking_axis" in source
