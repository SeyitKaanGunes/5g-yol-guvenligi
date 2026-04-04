"""Benchmark-only sparse gate helpers for v5 speed estimation."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from pipeline.runtime.scene_geometry_v2 import SceneCalibrationV2
from pipeline.runtime.speed_gates import SpeedGate


def _image_direction_segment(
    center: tuple[float, float],
    direction: tuple[float, float],
    *,
    span_px: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    direction_vec = np.asarray(direction, dtype=np.float32)
    norm = float(np.linalg.norm(direction_vec))
    if norm <= 1e-6:
        return None
    direction_vec = direction_vec / norm
    center_vec = np.asarray(center, dtype=np.float32)
    start = center_vec - (direction_vec * float(span_px))
    end = center_vec + (direction_vec * float(span_px))
    return (
        (int(round(start[0])), int(round(start[1]))),
        (int(round(end[0])), int(round(end[1]))),
    )


def _world_segment_to_image(
    calibration: SceneCalibrationV2,
    *,
    start_world: tuple[float, float],
    end_world: tuple[float, float],
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    start = calibration.project_world_point(start_world[0], start_world[1])
    end = calibration.project_world_point(end_world[0], end_world[1])
    if start is None or end is None:
        return None
    return (
        (int(round(start[0])), int(round(start[1]))),
        (int(round(end[0])), int(round(end[1]))),
    )


def sparse_gate_line_segment(
    calibration: SceneCalibrationV2,
    gate: SpeedGate,
    *,
    span_px: float = 2600.0,
    lateral_extent_m: float = 7.0,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    if calibration.stripe_direction is not None:
        return _image_direction_segment(gate.image_point, calibration.stripe_direction, span_px=span_px)
    return _world_segment_to_image(
        calibration,
        start_world=(-float(lateral_extent_m), float(gate.longitudinal_m)),
        end_world=(float(lateral_extent_m), float(gate.longitudinal_m)),
    )


def build_sparse_speed_gates_v5(
    calibration: SceneCalibrationV2,
    *,
    preferred_gate_count: int = 3,
    edge_margin_m: float = 0.75,
) -> list[SpeedGate]:
    if (
        not calibration.ready
        or calibration.track_longitudinal_min_m is None
        or calibration.track_longitudinal_max_m is None
    ):
        return []
    start = float(calibration.track_longitudinal_min_m)
    end = float(calibration.track_longitudinal_max_m)
    span = end - start
    if span < 1.5:
        return []
    gate_count = int(preferred_gate_count)
    if span < 3.5:
        gate_count = 2
    gate_count = max(2, min(3, gate_count))
    margin = min(float(edge_margin_m), max(0.15, span * 0.15))
    gate_start = start + margin
    gate_end = end - margin
    if gate_end <= gate_start:
        gate_start = start + (span * 0.2)
        gate_end = end - (span * 0.2)
    if gate_end <= gate_start:
        return []
    longitudinals = np.linspace(gate_start, gate_end, gate_count, dtype=np.float32)
    gates: list[SpeedGate] = []
    for gate_id, longitudinal in enumerate(longitudinals.tolist()):
        image_point = calibration.point_on_axis_for_longitudinal(float(longitudinal))
        if image_point is None:
            continue
        gates.append(
            SpeedGate(
                gate_id=int(gate_id),
                longitudinal_m=float(longitudinal),
                image_point=(float(image_point[0]), float(image_point[1])),
            )
        )
    return gates


def gate_longitudinals(gates: Iterable[SpeedGate]) -> list[float]:
    return [float(gate.longitudinal_m) for gate in gates]
