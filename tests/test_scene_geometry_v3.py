from __future__ import annotations

import cv2
import numpy as np

from pipeline.runtime.scene_geometry_v3 import (
    AxisCue,
    _detect_cross_markings_v3,
    _robust_fuse_axis_cues,
)


def test_robust_fuse_axis_cues_downweights_single_outlier() -> None:
    fused_angle, fused_cues, agreement = _robust_fuse_axis_cues(
        [
            AxisCue("lane_axis", 82.0, 0.35, 0.9),
            AxisCue("road_edge_axis", 84.0, 0.25, 0.8),
            AxisCue("track_axis", 80.0, 0.15, 0.8),
            AxisCue("bad_vp_axis", 28.0, 0.15, 0.7),
        ],
        disagreement_threshold_deg=18.0,
    )
    assert 75.0 <= fused_angle <= 88.0
    assert agreement > 0.5
    cue_weights = {cue.name: cue.weight for cue in fused_cues}
    assert cue_weights["bad_vp_axis"] < 0.15


def test_detect_cross_markings_v3_returns_direction() -> None:
    frame = np.zeros((420, 640), dtype=np.uint8)
    frame[:] = 20
    drivable = np.zeros_like(frame, dtype=np.uint8)
    cv2.rectangle(drivable, (280, 150), (639, 419), 1, -1)
    for row in (250, 290, 330):
        cv2.rectangle(frame, (320, row), (620, row + 8), 255, -1)
    centers, direction, threshold, residual = _detect_cross_markings_v3(frame, drivable)
    assert len(centers) >= 2
    assert direction is not None
    assert threshold is not None
    assert residual is not None
    assert abs(direction[0]) > abs(direction[1])
