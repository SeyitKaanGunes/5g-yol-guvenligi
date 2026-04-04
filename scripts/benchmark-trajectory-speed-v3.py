"""Benchmark-only trajectory/speed v3 using multi-cue road geometry."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

import cv2
import matplotlib.pyplot as plt
import numpy as np

from pipeline.config import load_yaml
from pipeline.runtime.components import DetectorModel, YoloPv2RoadGeometryModel
from pipeline.runtime.offline_runner import write_annotated_video
from pipeline.runtime.scene_geometry_v3 import SceneCalibrationV3, bootstrap_scene_calibration_v3
from pipeline.runtime.speed_gates_v3 import (
    SpeedGateV3,
    SpeedMetricsV3,
    TrajectoryMetricsV3,
    build_speed_gates_v3,
    build_track_gate_state_v3,
    clear_track_gate_state_v3,
    update_track_trajectory_and_speed_v3,
)
from pipeline.runtime.tracker import Track, TrackManager
from pipeline.schemas import BoundingBox


def _scale_bbox(bbox: BoundingBox, source_frame: np.ndarray, target_frame: np.ndarray) -> BoundingBox:
    scale_x = target_frame.shape[1] / float(source_frame.shape[1])
    scale_y = target_frame.shape[0] / float(source_frame.shape[0])
    return BoundingBox(
        x_min=max(0, int(round(bbox.x_min * scale_x))),
        y_min=max(0, int(round(bbox.y_min * scale_y))),
        x_max=max(1, int(round(bbox.x_max * scale_x))),
        y_max=max(1, int(round(bbox.y_max * scale_y))),
    )


def _scale_track(track: Track, source_frame: np.ndarray, target_frame: np.ndarray) -> Track:
    scaled_bbox = _scale_bbox(track.bbox, source_frame, target_frame)
    return Track(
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


def _world_segment_to_image(
    calibration: SceneCalibrationV3,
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


def _road_axis_segment(calibration: SceneCalibrationV3) -> tuple[tuple[int, int], tuple[int, int]] | None:
    if calibration.track_longitudinal_min_m is None or calibration.track_longitudinal_max_m is None:
        return None
    return _world_segment_to_image(
        calibration,
        start_world=(0.0, float(calibration.track_longitudinal_min_m) - 1.0),
        end_world=(0.0, float(calibration.track_longitudinal_max_m) + 1.0),
    )


def _gate_line_segment(gate: SpeedGateV3, calibration: SceneCalibrationV3) -> tuple[tuple[int, int], tuple[int, int]] | None:
    if calibration.stripe_direction is not None:
        return _image_direction_segment(gate.image_point, calibration.stripe_direction, span_px=520.0)
    if calibration.track_lateral_min_m is None or calibration.track_lateral_max_m is None:
        return None
    lateral_extent = max(abs(calibration.track_lateral_min_m), abs(calibration.track_lateral_max_m), 2.5) + 0.75
    return _world_segment_to_image(
        calibration,
        start_world=(-lateral_extent, gate.longitudinal_m),
        end_world=(lateral_extent, gate.longitudinal_m),
    )


def _gate_normal_segment(gate: SpeedGateV3, calibration: SceneCalibrationV3) -> tuple[tuple[int, int], tuple[int, int]] | None:
    return _world_segment_to_image(
        calibration,
        start_world=(0.0, gate.longitudinal_m - 1.0),
        end_world=(0.0, gate.longitudinal_m + 1.0),
    )


def _draw_annotation(
    frame: np.ndarray,
    *,
    visible_tracks: list[Track],
    trajectory_by_track: dict[str, TrajectoryMetricsV3],
    speed_by_track: dict[str, SpeedMetricsV3],
    gates: list[SpeedGateV3],
    calibration: SceneCalibrationV3,
) -> np.ndarray:
    annotated = frame.copy()
    road_axis_color = (255, 255, 0)
    gate_color = (0, 255, 255)
    gate_normal_color = (255, 64, 255)
    speed_color = (24, 220, 24)
    if calibration.motion_axis is not None:
        road_axis_segment = _road_axis_segment(calibration)
        if road_axis_segment is not None:
            cv2.line(annotated, road_axis_segment[0], road_axis_segment[1], road_axis_color, 2, cv2.LINE_AA)
            cv2.putText(annotated, "road_axis", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, road_axis_color, 2, cv2.LINE_AA)
    for gate in gates:
        gate_segment = _gate_line_segment(gate, calibration)
        if gate_segment is None:
            continue
        normal_segment = _gate_normal_segment(gate, calibration)
        if normal_segment is not None:
            cv2.line(annotated, normal_segment[0], normal_segment[1], gate_normal_color, 2, cv2.LINE_AA)
        cv2.line(annotated, gate_segment[0], gate_segment[1], gate_color, 2, cv2.LINE_AA)
        cv2.putText(annotated, f"gate:{gate.gate_id}", (gate_segment[0][0], max(20, gate_segment[0][1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.66, gate_color, 2, cv2.LINE_AA)
    for track in visible_tracks:
        cv2.rectangle(annotated, (track.bbox.x_min, track.bbox.y_min), (track.bbox.x_max, track.bbox.y_max), (0, 255, 0), 2)
        trajectory = trajectory_by_track.get(track.track_id)
        speed = speed_by_track.get(track.track_id)
        if trajectory is not None and len(trajectory.image_trail) >= 2:
            cv2.polylines(annotated, [np.asarray(trajectory.image_trail, dtype=np.int32)], False, gate_color, 2, cv2.LINE_AA)
        speed_text = "speed_kmh:--"
        if speed is not None and speed.speed_kmh is not None:
            speed_text = f"speed_kmh:{speed.speed_kmh:.1f}"
        elif speed is not None and speed.suppressed_reason is not None:
            speed_text = f"speed:{speed.suppressed_reason}"
        heading_text = "heading_deg:--" if trajectory is None or trajectory.heading_deg is None else f"heading_deg:{trajectory.heading_deg:.1f}"
        gate_text = "gate:--" if trajectory is None or trajectory.gate_id is None else f"gate:{trajectory.gate_id}"
        cv2.putText(annotated, speed_text, (track.bbox.x_min, min(frame.shape[0] - 36, track.bbox.y_max + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.66, speed_color, 2, cv2.LINE_AA)
        cv2.putText(annotated, f"{heading_text} {gate_text}", (track.bbox.x_min, min(frame.shape[0] - 12, track.bbox.y_max + 48)), cv2.FONT_HERSHEY_SIMPLEX, 0.66, gate_color, 2, cv2.LINE_AA)
    axis_sources = "+".join(cue.name for cue in calibration.axis_cues) or "none"
    scale_source = calibration.scale_source or "none"
    cv2.putText(annotated, f"traj_conf:{calibration.confidence:.2f} scale:{scale_source}", (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.66, gate_color, 2, cv2.LINE_AA)
    cv2.putText(annotated, f"axis_sources:{axis_sources}", (20, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.58, gate_color, 2, cv2.LINE_AA)
    cv2.putText(annotated, "yellow=gate magenta=gate_normal cyan=road_axis", (20, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.58, gate_color, 2, cv2.LINE_AA)
    return annotated


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _plot_video(video_dir: Path, summary: dict[str, object]) -> None:
    plots_dir = video_dir.parent / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    speed_rows = _read_jsonl(video_dir / "speed_metrics_v3.jsonl")
    timestamps_s = [float(row["timestamp_ms"]) / 1000.0 for row in speed_rows]
    speed_values = [float("nan") if row.get("speed_kmh") is None else float(row["speed_kmh"]) for row in speed_rows]
    conf = float(summary["scene_geometry"]["confidence"])
    fig, (ax_speed, ax_cal) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax_speed.plot(timestamps_s, speed_values, color="#1f77b4", linewidth=2.0, label="v3")
    ax_speed.set_title(f"{video_dir.name} speed over time v3")
    ax_speed.set_ylabel("km/h")
    ax_speed.grid(True, alpha=0.3)
    ax_speed.legend(loc="upper right")
    ax_cal.plot(timestamps_s, [conf for _ in timestamps_s], color="#ff7f0e", linewidth=2.0, label="traj_conf_v3")
    ax_cal.axhline(0.60, color="#d62728", linestyle="--", linewidth=1.5, label="min_conf_v3")
    ax_cal.set_title(f"{video_dir.name} calibration confidence over time v3")
    ax_cal.set_ylabel("confidence")
    ax_cal.set_xlabel("time (s)")
    ax_cal.set_ylim(0.0, 1.05)
    ax_cal.grid(True, alpha=0.3)
    ax_cal.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(plots_dir / f"{video_dir.name}_speed_calibration_v3.png", dpi=160)
    plt.close(fig)


def _plot_comparison(video_dir: Path, v2_summary: dict[str, object], v3_summary: dict[str, object]) -> None:
    plots_dir = video_dir.parent / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    v2_rows = _read_jsonl(video_dir / "speed_metrics_v2.jsonl")
    v3_rows = _read_jsonl(video_dir / "speed_metrics_v3.jsonl")
    fig, (ax_speed, ax_cal) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for rows, color, label in (
        (v2_rows, "#888888", "v2"),
        (v3_rows, "#1f77b4", "v3"),
    ):
        timestamps_s = [float(row["timestamp_ms"]) / 1000.0 for row in rows]
        speed_values = [float("nan") if row.get("speed_kmh") is None else float(row["speed_kmh"]) for row in rows]
        ax_speed.plot(timestamps_s, speed_values, color=color, linewidth=2.0, label=label)
    ax_speed.set_title(f"{video_dir.name} speed comparison")
    ax_speed.set_ylabel("km/h")
    ax_speed.grid(True, alpha=0.3)
    ax_speed.legend(loc="upper right")
    conf_v2 = float(v2_summary["scene_geometry"]["confidence"])
    conf_v3 = float(v3_summary["scene_geometry"]["confidence"])
    time_base = [float(row["timestamp_ms"]) / 1000.0 for row in (v3_rows or v2_rows)]
    ax_cal.plot(time_base, [conf_v2 for _ in time_base], color="#888888", linewidth=2.0, label="v2")
    ax_cal.plot(time_base, [conf_v3 for _ in time_base], color="#1f77b4", linewidth=2.0, label="v3")
    ax_cal.axhline(0.60, color="#d62728", linestyle="--", linewidth=1.5, label="min_conf_v3")
    ax_cal.set_title(f"{video_dir.name} calibration comparison")
    ax_cal.set_xlabel("time (s)")
    ax_cal.set_ylabel("confidence")
    ax_cal.set_ylim(0.0, 1.05)
    ax_cal.grid(True, alpha=0.3)
    ax_cal.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(plots_dir / f"{video_dir.name}_v2_v3_comparison.png", dpi=160)
    plt.close(fig)


def _v3_summary(video_dir: Path, calibration: SceneCalibrationV3) -> dict[str, object]:
    speed_rows = _read_jsonl(video_dir / "speed_metrics_v3.jsonl")
    trajectory_rows = _read_jsonl(video_dir / "trajectory_metrics_v3.jsonl")
    valid_speed_rows = [row for row in speed_rows if bool(row.get("valid")) and row.get("speed_kmh") is not None]
    speed_values = [float(row["speed_kmh"]) for row in valid_speed_rows]
    return {
        "scene_geometry": calibration.to_dict(),
        "speed": {
            "row_count": len(speed_rows),
            "valid_rows": len(valid_speed_rows),
            "suppressed_rows": len([row for row in speed_rows if not bool(row.get("valid"))]),
            "mean_speed_kmh": None if not speed_values else round(sum(speed_values) / len(speed_values), 3),
            "max_speed_kmh": None if not speed_values else round(max(speed_values), 3),
        },
        "trajectory": {
            "row_count": len(trajectory_rows),
            "valid_rows": len([row for row in trajectory_rows if bool(row.get("valid"))]),
        },
    }


def _run_video(
    *,
    input_path: Path,
    output_dir: Path,
    vehicle_detector: DetectorModel,
    road_geometry_model: YoloPv2RoadGeometryModel,
    tracker_config: dict[str, object],
    sample_every_n_frames: int,
    low_quality_width: int,
    low_quality_height: int,
    scene_geometry_v3_config: dict[str, object],
    kinematics_config: dict[str, object],
) -> SceneCalibrationV3:
    calibration = bootstrap_scene_calibration_v3(
        input_path=input_path,
        vehicle_detector=vehicle_detector,
        road_geometry_model=road_geometry_model,
        tracker_config=tracker_config,
        sample_every_n_frames=sample_every_n_frames,
        calibration_bootstrap_frames=int(scene_geometry_v3_config["calibration_bootstrap_frames"]),
        low_quality_width=low_quality_width,
        low_quality_height=low_quality_height,
        cue_weights=dict(scene_geometry_v3_config["cue_weights"]),
        disagreement_threshold_deg=float(scene_geometry_v3_config["disagreement_threshold_deg"]),
        min_calibration_confidence=float(scene_geometry_v3_config["min_calibration_confidence"]),
        scale_agreement_ratio=float(scene_geometry_v3_config["scale_agreement_ratio"]),
    )
    gates = build_speed_gates_v3(
        calibration,
        gate_stride_m=float(scene_geometry_v3_config["gate_spacing_m"]),
        min_gate_count=2,
    )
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
    track_states: dict[str, object] = {}
    cue_rows = calibration.cue_rows()
    speed_rows: list[dict[str, object]] = []
    trajectory_rows: list[dict[str, object]] = []
    annotated_frames: list[np.ndarray] = []
    capture = cv2.VideoCapture(str(input_path))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 10.0)
    frame_index = 0
    while True:
        ok, source_frame = capture.read()
        if not ok:
            break
        frame_index += 1
        if frame_index % max(1, sample_every_n_frames) != 0:
            continue
        low_frame = cv2.resize(source_frame, (int(low_quality_width), int(low_quality_height)))
        detections = vehicle_detector.predict(low_frame)
        selection = tracker.update(detections, low_frame.shape)
        visible_ids = {track.track_id for track in selection.visible_tracks}
        stale_ids = [track_id for track_id in track_states if track_id not in visible_ids]
        for stale_track_id in stale_ids:
            clear_track_gate_state_v3(track_states[stale_track_id])
        trajectory_by_track: dict[str, TrajectoryMetricsV3] = {}
        speed_by_track: dict[str, SpeedMetricsV3] = {}
        for track in selection.active_tracks:
            source_track = _scale_track(track, low_frame, source_frame)
            state = track_states.setdefault(
                track.track_id,
                build_track_gate_state_v3(
                    trajectory_history_frames=int(kinematics_config["trajectory_history_frames"]),
                    speed_window_frames=int(kinematics_config["speed_window_frames"]),
                ),
            )
            timestamp_ms = int(round(((frame_index - 1) / fps) * 1000.0))
            trajectory_metrics, speed_metrics = update_track_trajectory_and_speed_v3(
                state,
                calibration=calibration,
                gates=gates,
                image_point=((source_track.bbox.x_min + source_track.bbox.x_max) / 2.0, float(source_track.bbox.y_max)),
                timestamp_ms=timestamp_ms,
                speed_ema_alpha=float(kinematics_config["speed_ema_alpha"]),
                max_longitudinal_accel_kmh_per_s=float(kinematics_config["max_longitudinal_accel_mps2"]) * 3.6,
            )
            trajectory_by_track[track.track_id] = trajectory_metrics
            speed_by_track[track.track_id] = speed_metrics
            trajectory_rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "track_id": track.track_id,
                    "valid": trajectory_metrics.valid,
                    "calibration_confidence": trajectory_metrics.calibration_confidence,
                    "suppressed_reason": trajectory_metrics.suppressed_reason,
                    "image_point": {"x": trajectory_metrics.image_point[0], "y": trajectory_metrics.image_point[1]},
                    "world_point_m": (
                        None
                        if trajectory_metrics.world_point_m is None
                        else {
                            "x": round(float(trajectory_metrics.world_point_m[0]), 4),
                            "y": round(float(trajectory_metrics.world_point_m[1]), 4),
                        }
                    ),
                    "heading_deg": trajectory_metrics.heading_deg,
                    "image_trail_length": len(trajectory_metrics.image_trail),
                    "gate_id": trajectory_metrics.gate_id,
                }
            )
            speed_rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "track_id": track.track_id,
                    "valid": speed_metrics.valid,
                    "calibration_confidence": speed_metrics.calibration_confidence,
                    "suppressed_reason": speed_metrics.suppressed_reason,
                    "speed_kmh": speed_metrics.speed_kmh,
                    "gate_id": speed_metrics.gate_id,
                }
            )
        annotated_frames.append(
            _draw_annotation(
                source_frame,
                visible_tracks=[_scale_track(track, low_frame, source_frame) for track in selection.visible_tracks],
                trajectory_by_track=trajectory_by_track,
                speed_by_track=speed_by_track,
                gates=gates,
                calibration=calibration,
            )
        )
    capture.release()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scene_geometry_v3.json").write_text(json.dumps(calibration.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    with (output_dir / "cue_metrics_v3.jsonl").open("w", encoding="utf-8") as handle:
        for row in cue_rows:
            handle.write(f"{json.dumps(row, ensure_ascii=False)}\n")
    with (output_dir / "speed_metrics_v3.jsonl").open("w", encoding="utf-8") as handle:
        for row in speed_rows:
            handle.write(f"{json.dumps(row, ensure_ascii=False)}\n")
    with (output_dir / "trajectory_metrics_v3.jsonl").open("w", encoding="utf-8") as handle:
        for row in trajectory_rows:
            handle.write(f"{json.dumps(row, ensure_ascii=False)}\n")
    write_annotated_video(output_dir / "annotated_v3.mp4", annotated_frames)
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark-only trajectory/speed v3.")
    parser.add_argument("--inputs", nargs="+", default=["video_1.mp4", "video_2.mp4", "video_3.mp4"])
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--output-root", default="artifacts/eval/trajectory_speed_benchmark_v3")
    parser.add_argument("--compare-v2-root", default="artifacts/eval/trajectory_speed_benchmark_v2_overlay_debug_v2")
    args = parser.parse_args()

    config = load_yaml(Path(args.config))
    vehicle_config = config["vehicle_detector"]
    tracker_config = config["tracker"]
    scene_geometry_v3_config = config["scene_geometry_v3"]
    road_geometry_model_config = config["road_geometry_model"]
    kinematics_config = config["kinematics"]
    pipeline_config = config["pipeline"]

    vehicle_detector = DetectorModel(
        model_path=str(vehicle_config["model_path"]),
        score_threshold=float(vehicle_config["score_threshold"]),
        class_names=list(vehicle_config["class_names"]),
        image_size=int(vehicle_config["image_size"]),
    )
    road_geometry_model = YoloPv2RoadGeometryModel(
        model_path=str(road_geometry_model_config["model_path"]),
        image_size=int(road_geometry_model_config["image_size"]),
        working_width=int(road_geometry_model_config["working_width"]),
        working_height=int(road_geometry_model_config["working_height"]),
    )

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    compare_v2_root = Path(args.compare_v2_root).resolve()
    root_summary: dict[str, object] = {}
    comparison_summary: dict[str, object] = {}
    timings: dict[str, float] = {}
    for input_arg in args.inputs:
        input_path = Path(input_arg).resolve()
        video_dir = output_root / input_path.stem
        start = time.perf_counter()
        calibration = _run_video(
            input_path=input_path,
            output_dir=video_dir,
            vehicle_detector=vehicle_detector,
            road_geometry_model=road_geometry_model,
            tracker_config=tracker_config,
            sample_every_n_frames=int(pipeline_config["sample_every_n_frames"]),
            low_quality_width=int(pipeline_config["low_quality"]["width"]),
            low_quality_height=int(pipeline_config["low_quality"]["height"]),
            scene_geometry_v3_config=scene_geometry_v3_config,
            kinematics_config=kinematics_config,
        )
        elapsed = time.perf_counter() - start
        summary = _v3_summary(video_dir, calibration)
        summary["runtime_seconds"] = round(elapsed, 3)
        (video_dir / "summary_v3.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        root_summary[input_path.stem] = summary
        timings[input_path.stem] = elapsed
        _plot_video(video_dir, summary)

        v2_summary_path = compare_v2_root / input_path.stem / "summary_v2.json"
        v2_speed_path = compare_v2_root / input_path.stem / "speed_metrics_v2.jsonl"
        if v2_summary_path.exists() and v2_speed_path.exists():
            v2_summary = json.loads(v2_summary_path.read_text(encoding="utf-8"))
            (video_dir / "speed_metrics_v2.jsonl").write_text(v2_speed_path.read_text(encoding="utf-8"), encoding="utf-8")
            comparison = {"v2": v2_summary, "v3": summary}
            (video_dir / "comparison_summary.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
            comparison_summary[input_path.stem] = comparison
            _plot_comparison(video_dir, v2_summary, summary)

    (output_root / "benchmark_summary_v3.json").write_text(json.dumps(root_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_root / "comparison_summary.json").write_text(json.dumps(comparison_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_root / "timings.json").write_text(json.dumps({key: round(value, 3) for key, value in timings.items()}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
