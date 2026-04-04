from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from _bootstrap import bootstrap

bootstrap()

from pipeline.config import load_yaml
from pipeline.runtime.components import BehaviorResult
from pipeline.runtime.components import DetectorModel
from pipeline.runtime.components import FaceAnchorModel
from pipeline.runtime.components import MediaPipeFaceFatigueModel
from pipeline.runtime.components import OCRResult
from pipeline.runtime.components import ObjectDetectionResult
from pipeline.runtime.components import PhoneDetectorModel
from pipeline.runtime.fatigue import GREEN, RED, YELLOW, build_fatigue_state, update_fatigue_metrics
from pipeline.runtime.offline_runner import OfflinePipeline
from pipeline.runtime.offline_runner import write_annotated_video
from pipeline.runtime.qod import QodScorer
from pipeline.schemas import BoundingBox

class NoopPlateDetector:
    def predict_vehicle(self, frame, vehicle_bbox: BoundingBox):  # noqa: ANN001
        return None


class NoopSmokingDetector:
    def predict_roi(self, frame, roi_bbox: BoundingBox | None) -> list[ObjectDetectionResult]:  # noqa: ANN001
        return []


class NoopCabinObjectDetector:
    def predict_roi(self, frame, roi_bbox: BoundingBox | None) -> list[ObjectDetectionResult]:  # noqa: ANN001
        return []


class NoopBehaviorModel:
    clip_length = 8

    def predict(self, frame_or_frames) -> BehaviorResult:  # noqa: ANN001
        return BehaviorResult(label="normal", confidence=0.0)


class NoopOCRModel:
    def predict_plate(self, frame, plate_bbox: BoundingBox | None) -> OCRResult:  # noqa: ANN001
        return OCRResult(text=None, confidence=None, bbox=plate_bbox)


def build_pipeline(config_path: Path) -> tuple[OfflinePipeline, MediaPipeFaceFatigueModel, dict[str, float | int]]:
    config = load_yaml(config_path)
    tracker_config = config["tracker"]
    vehicle_config = config["vehicle_detector"]
    driver_anchor_config = config["driver_anchor"]
    phone_config = config["phone_detector"]
    fatigue_config = config["fatigue"]
    debug_config = config["debug"]

    anchor_model_path = Path(str(driver_anchor_config["model_path"]))
    if not anchor_model_path.is_absolute():
        anchor_model_path = Path.cwd() / anchor_model_path
    fatigue_model_path = Path(str(fatigue_config["model_path"]))
    if not fatigue_model_path.is_absolute():
        fatigue_model_path = Path.cwd() / fatigue_model_path

    pipeline = OfflinePipeline(
        vehicle_detector=DetectorModel(
            model_path=str(vehicle_config["model_path"]),
            score_threshold=float(vehicle_config["score_threshold"]),
            class_names=list(vehicle_config["class_names"]),
            image_size=int(vehicle_config["image_size"]),
        ),
        plate_detector=NoopPlateDetector(),
        face_anchor_model=FaceAnchorModel(
            model_path=anchor_model_path,
            min_confidence=float(driver_anchor_config["min_confidence"]),
            image_size=int(driver_anchor_config["image_size"]),
        ),
        phone_detector=PhoneDetectorModel(
            model_path=Path(str(phone_config["model_path"])),
            score_threshold=float(phone_config["score_threshold"]),
            image_size=int(phone_config["image_size"]),
            class_name=str(phone_config["class_name"]),
        ),
        smoking_detector=NoopSmokingDetector(),
        cabin_object_detector=NoopCabinObjectDetector(),
        ocr_model=NoopOCRModel(),
        qod_scorer=QodScorer("configs/qod.yaml"),
        model_version="face-fatigue-benchmark",
        sample_every_n_frames=int(config["pipeline"]["sample_every_n_frames"]),
        max_analyzed_tracks_per_frame=int(config["pipeline"]["max_analyzed_tracks_per_frame"]),
        ocr_stride=int(config["pipeline"]["ocr_stride"]),
        low_quality_width=int(config["pipeline"]["low_quality"]["width"]),
        low_quality_height=int(config["pipeline"]["low_quality"]["height"]),
        high_quality_width=int(config["pipeline"]["high_quality"]["width"]),
        high_quality_height=int(config["pipeline"]["high_quality"]["height"]),
        draw_driver_roi=bool(debug_config["overlay"]["draw_driver_roi"]),
        draw_debug_inset=bool(debug_config["overlay"]["draw_inset"]),
        debug_enabled=bool(debug_config["enabled"]),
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
        tracker_weights={key: float(value) for key, value in tracker_config["weights"].items()},
        anchor_hold_frames=int(driver_anchor_config["hold_frames"]),
        min_vehicle_visible_ratio=float(driver_anchor_config["min_vehicle_visible_ratio"]),
        face_search_top_offset_ratio=float(driver_anchor_config["face_search_top_offset_ratio"]),
        face_search_height_ratio=float(driver_anchor_config["face_search_height_ratio"]),
        face_search_side_margin_ratio=float(driver_anchor_config["face_search_side_margin_ratio"]),
        min_face_area_ratio=float(driver_anchor_config["min_face_area_ratio"]),
        max_face_center_y_ratio=float(driver_anchor_config["max_face_center_y_ratio"]),
        anchor_exit_edge_margin_ratio=float(driver_anchor_config["exit_edge_margin_ratio"]),
        anchor_exit_previous_iou_min=float(driver_anchor_config["exit_previous_iou_min"]),
        min_single_face_right_ratio=float(driver_anchor_config["min_single_face_right_ratio"]),
        previous_face_keep_iou_min=float(driver_anchor_config["previous_face_keep_iou_min"]),
        max_face_jump_x_ratio=float(driver_anchor_config["max_face_jump_x_ratio"]),
        max_face_jump_y_ratio=float(driver_anchor_config["max_face_jump_y_ratio"]),
        face_right_bias_weight=float(driver_anchor_config["selection_weights"]["right_bias"]),
        face_previous_iou_weight=float(driver_anchor_config["selection_weights"]["previous_iou"]),
        face_size_weight=float(driver_anchor_config["selection_weights"]["face_size"]),
        face_upper_weight=float(driver_anchor_config["selection_weights"]["upper_position"]),
        driver_roi_width_multiplier=float(driver_anchor_config["action_zone"]["width_multiplier"]),
        driver_roi_height_multiplier=float(driver_anchor_config["action_zone"]["height_multiplier"]),
        driver_roi_vertical_shift=float(driver_anchor_config["action_zone"]["vertical_shift"]),
        phone_required_hits=int(phone_config["required_hits"]),
        phone_window_frames=int(phone_config["window_frames"]),
        phone_confidence_threshold=float(phone_config["score_threshold"]),
    )
    model = MediaPipeFaceFatigueModel(
        model_path=fatigue_model_path,
        face_expand_ratio=float(fatigue_config["face_expand_ratio"]),
        min_face_detection_confidence=float(fatigue_config["min_face_detection_confidence"]),
        min_face_presence_confidence=float(fatigue_config["min_face_presence_confidence"]),
        min_tracking_confidence=float(fatigue_config["min_tracking_confidence"]),
    )
    return pipeline, model, fatigue_config


def _severity_color(severity: str) -> tuple[int, int, int]:
    if severity == RED:
        return (0, 0, 255)
    if severity == YELLOW:
        return (0, 215, 255)
    return (0, 255, 0)


def _draw_fatigue_overlay(frame, face_bbox: BoundingBox | None, metrics) -> None:  # noqa: ANN001
    if face_bbox is None:
        return
    color = _severity_color(metrics.severity)
    cv2.putText(
        frame,
        f"fatigue eye:{metrics.eye_closed_mean:.2f}",
        (face_bbox.x_min, max(20, face_bbox.y_min - 56)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"perclos5:{metrics.perclos_5s:.2f}",
        (face_bbox.x_min, max(20, face_bbox.y_min - 34)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"closure_ms:{metrics.long_eye_closure_ms}",
        (face_bbox.x_min, max(20, face_bbox.y_min - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        color,
        2,
        cv2.LINE_AA,
    )


def benchmark_video(
    *,
    pipeline: OfflinePipeline,
    fatigue_model: MediaPipeFaceFatigueModel,
    fatigue_config: dict[str, float | int | str],
    input_path: Path,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Video acilamadi: {input_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 10.0)
    sampled_frame_ms = int(round(1000.0 * pipeline.sample_every_n_frames / fps))
    perclos_window_frames = max(1, int(round(float(fatigue_config["perclos_window_seconds"]) * fps / pipeline.sample_every_n_frames)))
    fatigue_states = {}
    metrics_rows: list[dict[str, object]] = []
    annotated_frames = []
    frame_index = 0
    start = time.perf_counter()

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_index += 1
        if frame_index % pipeline.sample_every_n_frames != 0:
            continue
        source_frame = frame.copy()
        low_frame = pipeline._downscale(frame, pipeline.low_quality_width, pipeline.low_quality_height)
        selection = pipeline.tracker.update(pipeline.vehicle_detector.predict(low_frame), low_frame.shape)
        frame_events = {}
        driver_roi_by_track = {}
        face_anchor_by_track = {}
        face_anchor_conf_by_track = {}
        supporting_objects_by_track = {}
        explanation_tags_by_track = {}
        visible_tracks = [pipeline._scale_track(track, low_frame, source_frame) for track in selection.visible_tracks]

        for track in pipeline._rank_active_tracks(selection.active_tracks):
            track_id = track.track_id
            driver_roi_bbox, face_anchor_bbox, face_anchor_conf, driver_anchor_tags, visible_ratio = pipeline._resolve_driver_anchor(
                track_id,
                low_frame,
                track.bbox,
            )
            source_vehicle_bbox = pipeline._scale_bbox(track.bbox, low_frame, source_frame)
            source_face_anchor_bbox = pipeline._scale_bbox(face_anchor_bbox, low_frame, source_frame)
            source_driver_roi_bbox = pipeline._scale_bbox(driver_roi_bbox, low_frame, source_frame)
            if visible_ratio < pipeline.min_vehicle_visible_ratio:
                pipeline._clear_anchor_dependent_state(track_id)
            state = fatigue_states.setdefault(track_id, build_fatigue_state(perclos_window_frames))
            fatigue_prediction = (
                fatigue_model.predict_face(
                    source_frame,
                    source_face_anchor_bbox,
                    timestamp_ms=int(round(((frame_index - 1) / fps) * 1000.0)),
                    region_bbox=source_vehicle_bbox,
                )
                if source_face_anchor_bbox is not None and source_vehicle_bbox is not None and visible_ratio >= pipeline.min_vehicle_visible_ratio
                else None
            )
            metrics = update_fatigue_metrics(
                state,
                face_present=fatigue_prediction is not None and fatigue_prediction.face_present,
                eye_closed_left=fatigue_prediction.eye_closed_left if fatigue_prediction is not None else 0.0,
                eye_closed_right=fatigue_prediction.eye_closed_right if fatigue_prediction is not None else 0.0,
                eye_closed_threshold=float(fatigue_config["eye_closed_threshold"]),
                frame_step_ms=sampled_frame_ms,
                yellow_perclos_threshold=float(fatigue_config["yellow_perclos_threshold"]),
                red_perclos_threshold=float(fatigue_config["red_perclos_threshold"]),
                yellow_closure_ms=int(fatigue_config["yellow_closure_ms"]),
                red_closure_ms=int(fatigue_config["red_closure_ms"]),
            )
            metrics_rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_ms": int(round(((frame_index - 1) / fps) * 1000.0)),
                    "track_id": track_id,
                    "face_present": metrics.face_present,
                    "eye_closed_left": metrics.eye_closed_left,
                    "eye_closed_right": metrics.eye_closed_right,
                    "eye_closed_mean": metrics.eye_closed_mean,
                    "is_closed": metrics.is_closed,
                    "perclos_5s": metrics.perclos_5s,
                    "long_eye_closure_ms": metrics.long_eye_closure_ms,
                    "severity": metrics.severity,
                }
            )
            explanation_tags = list(driver_anchor_tags)
            if metrics.face_present:
                explanation_tags.append(f"fatigue:{metrics.severity}")
            if source_driver_roi_bbox is not None:
                driver_roi_by_track[track_id] = source_driver_roi_bbox
            if source_face_anchor_bbox is not None:
                face_anchor_by_track[track_id] = source_face_anchor_bbox
            if face_anchor_conf is not None:
                face_anchor_conf_by_track[track_id] = float(face_anchor_conf)
            annotated = pipeline._draw_annotation(
                source_frame,
                visible_tracks=visible_tracks,
                frame_events=frame_events,
                driver_roi_by_track=driver_roi_by_track,
                face_anchor_by_track=face_anchor_by_track,
                face_anchor_conf_by_track=face_anchor_conf_by_track,
                plate_conf_by_track={},
                supporting_objects_by_track=supporting_objects_by_track,
                explanation_tags_by_track={track_id: explanation_tags},
            )
            _draw_fatigue_overlay(annotated, source_face_anchor_bbox, metrics)
            annotated_frames.append(annotated)
            break
        else:
            annotated_frames.append(source_frame)

    capture.release()
    wall_seconds = time.perf_counter() - start
    face_present_frames = sum(1 for row in metrics_rows if row["face_present"])
    face_present_eye_values = [float(row["eye_closed_mean"]) for row in metrics_rows if row["face_present"]]
    yellow_frames = sum(1 for row in metrics_rows if row["severity"] == YELLOW)
    red_frames = sum(1 for row in metrics_rows if row["severity"] == RED)
    summary = {
        "input": str(input_path),
        "model_family": "mediapipe_face_landmarker",
        "sampled_frames": len(metrics_rows),
        "face_present_ratio": face_present_frames / max(1, len(metrics_rows)),
        "mean_eye_closed": sum(face_present_eye_values) / max(1, len(face_present_eye_values)),
        "max_perclos_5s": max((float(row["perclos_5s"]) for row in metrics_rows), default=0.0),
        "max_long_eye_closure_ms": max((int(row["long_eye_closure_ms"]) for row in metrics_rows), default=0),
        "yellow_frames": yellow_frames,
        "red_frames": red_frames,
        "wall_seconds": wall_seconds,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (output_dir / "fatigue_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in metrics_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if annotated_frames:
        write_annotated_video(output_dir / "annotated.mp4", annotated_frames, fps=max(1, round(fps / pipeline.sample_every_n_frames)))
        cv2.imwrite(str(output_dir / "frame_preview.png"), annotated_frames[0])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--output-root", default="artifacts/eval/face_fatigue_benchmark_v1")
    parser.add_argument("--inputs", nargs="+", default=["video_1.mp4", "video_2.mp4", "video_3.mp4"])
    args = parser.parse_args()

    pipeline, fatigue_model, fatigue_config = build_pipeline(Path(args.config))
    summaries = []
    for input_item in args.inputs:
        pipeline, fatigue_model, fatigue_config = build_pipeline(Path(args.config))
        input_path = Path(input_item)
        output_dir = Path(args.output_root) / input_path.stem
        summary = benchmark_video(
            pipeline=pipeline,
            fatigue_model=fatigue_model,
            fatigue_config=fatigue_config,
            input_path=input_path,
            output_dir=output_dir,
        )
        summaries.append({"video": input_path.name, **summary})
        print(
            f"{input_path.name}: face_present={summary['face_present_ratio']:.3f} mean_eye={summary['mean_eye_closed']:.3f} max_perclos={summary['max_perclos_5s']:.3f}",
            flush=True,
        )
    (Path(args.output_root) / "benchmark_summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
