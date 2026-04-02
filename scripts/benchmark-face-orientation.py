from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from collections import deque
from pathlib import Path

import cv2

from _bootstrap import bootstrap

bootstrap()

from pipeline.config import load_yaml
from pipeline.runtime.components import BehaviorResult
from pipeline.runtime.components import DetectorModel
from pipeline.runtime.components import FaceAnchorModel
from pipeline.runtime.components import OCRResult
from pipeline.runtime.components import ObjectDetectionResult
from pipeline.runtime.components import PhoneDetectorModel
from pipeline.runtime.components import SixDRepNetFaceOrientationModel
from pipeline.runtime.face_orientation import FRONT, LEFT, NO_FACE, RIGHT, OrientationBucket, aggregate_interval_label, classify_face_orientation, median_orientation
from pipeline.runtime.offline_runner import OfflinePipeline
from pipeline.runtime.offline_runner import write_annotated_video
from pipeline.schemas import BoundingBox


GROUND_TRUTH = {
    "video_1.mp4": [
        LEFT, LEFT, LEFT, LEFT, LEFT,
        FRONT, FRONT,
        RIGHT, RIGHT,
        FRONT, FRONT, FRONT,
        NO_FACE, NO_FACE, NO_FACE, NO_FACE, NO_FACE,
    ],
    "video_2.mp4": [
        FRONT, FRONT, FRONT, FRONT, FRONT, FRONT, FRONT, FRONT, FRONT,
        NO_FACE, NO_FACE, NO_FACE, NO_FACE, NO_FACE, NO_FACE, NO_FACE, NO_FACE, NO_FACE, NO_FACE,
    ],
    "video_3.mp4": [
        FRONT, FRONT, FRONT, FRONT, FRONT, FRONT, FRONT, FRONT, FRONT,
        NO_FACE, NO_FACE, NO_FACE, NO_FACE, NO_FACE, NO_FACE,
    ],
}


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


class NoopQodScorer:
    pass


def build_pipeline(config_path: Path, *, face_expand_ratio: float) -> tuple[OfflinePipeline, SixDRepNetFaceOrientationModel, float, float, float, int]:
    config = load_yaml(config_path)
    tracker_config = config["tracker"]
    vehicle_config = config["vehicle_detector"]
    driver_anchor_config = config["driver_anchor"]
    phone_config = config["phone_detector"]
    debug_config = config["debug"]
    benchmark_config = config["face_orientation"]

    anchor_model_path = Path(str(driver_anchor_config["model_path"]))
    if not anchor_model_path.is_absolute():
        anchor_model_path = Path.cwd() / anchor_model_path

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
        behavior_model=NoopBehaviorModel(),
        ocr_model=NoopOCRModel(),
        qod_scorer=NoopQodScorer(),
        model_version="face-orientation-benchmark",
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
        phone_behavior_threshold=float(phone_config["behavior_threshold"]),
        behavior_clip_length=8,
    )
    model = SixDRepNetFaceOrientationModel(face_expand_ratio=face_expand_ratio)
    return (
        pipeline,
        model,
        float(benchmark_config["yaw_front_threshold_deg"]),
        float(benchmark_config.get("yaw_center_bias_deg", 0.0)),
        float(benchmark_config.get("yaw_right_extra_threshold_deg", 0.0)),
        int(benchmark_config["smoothing_frames"]),
    )


def _interval_index(frame_index: int, fps: float, interval_seconds: float) -> int:
    return int((((frame_index - 1) / fps)) // interval_seconds)


def _draw_interval_label(frame, text: str, line_index: int, color: tuple[int, int, int]) -> None:
    cv2.putText(
        frame,
        text,
        (20, 35 + (line_index * 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )


def benchmark_video(
    *,
    pipeline: OfflinePipeline,
    orientation_model: SixDRepNetFaceOrientationModel,
    yaw_front_threshold_deg: float,
    yaw_center_bias_deg: float,
    yaw_right_extra_threshold_deg: float,
    smoothing_frames: int,
    interval_seconds: float,
    input_path: Path,
    output_dir: Path,
) -> dict[str, object]:
    gt_labels = GROUND_TRUTH[input_path.name]
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Video acilamadi: {input_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 10.0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    predictions_by_interval: dict[int, list[str]] = {}
    yaw_by_interval: dict[int, list[float]] = {}
    pitch_by_interval: dict[int, list[float]] = {}
    roll_by_interval: dict[int, list[float]] = {}
    face_count_by_interval: Counter[int] = Counter()
    frame_count_by_interval: Counter[int] = Counter()
    annotated_frames: list = []
    frame_index = 0
    orientation_history: deque[FaceOrientationResult] = deque(maxlen=max(1, smoothing_frames))
    start = time.perf_counter()

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_index += 1
        source_frame = frame.copy()
        low_frame = pipeline._downscale(frame, pipeline.low_quality_width, pipeline.low_quality_height)
        if frame_index % pipeline.sample_every_n_frames != 0:
            continue
        selection = pipeline.tracker.update(pipeline.vehicle_detector.predict(low_frame), low_frame.shape)
        interval_idx = _interval_index(frame_index, fps, interval_seconds)
        if interval_idx >= len(gt_labels):
            break
        frame_count_by_interval[interval_idx] += 1
        predicted_label = NO_FACE
        predicted_orientation = None
        raw_orientation = None
        source_face_anchor_bbox = None
        source_vehicle_bbox = None
        source_driver_roi_bbox = None
        face_anchor_conf = None
        for track in pipeline._rank_active_tracks(selection.active_tracks):
            driver_roi_bbox, face_anchor_bbox, face_anchor_conf, _tags, visible_ratio = pipeline._resolve_driver_anchor(
                track.track_id,
                low_frame,
                track.bbox,
            )
            if face_anchor_bbox is None or visible_ratio < pipeline.min_vehicle_visible_ratio:
                continue
            source_vehicle_bbox = pipeline._scale_bbox(track.bbox, low_frame, source_frame)
            source_face_anchor_bbox = pipeline._scale_bbox(face_anchor_bbox, low_frame, source_frame)
            source_driver_roi_bbox = pipeline._scale_bbox(driver_roi_bbox, low_frame, source_frame)
            raw_orientation = orientation_model.predict_face(
                source_frame,
                source_face_anchor_bbox,
                region_bbox=source_vehicle_bbox,
            )
            if raw_orientation is None:
                orientation_history.clear()
                predicted_orientation = None
            else:
                orientation_history.append(raw_orientation)
                predicted_orientation = median_orientation(list(orientation_history))
            predicted_label = classify_face_orientation(
                predicted_orientation,
                yaw_front_threshold_deg=yaw_front_threshold_deg,
                yaw_center_bias_deg=yaw_center_bias_deg,
                yaw_right_extra_threshold_deg=yaw_right_extra_threshold_deg,
            )
            break
        else:
            orientation_history.clear()

        predictions_by_interval.setdefault(interval_idx, []).append(predicted_label)
        if predicted_orientation is not None:
            face_count_by_interval[interval_idx] += 1
            yaw_by_interval.setdefault(interval_idx, []).append(predicted_orientation.yaw)
            pitch_by_interval.setdefault(interval_idx, []).append(predicted_orientation.pitch)
            roll_by_interval.setdefault(interval_idx, []).append(predicted_orientation.roll)

        annotated = pipeline._draw_annotation(
            source_frame,
            visible_tracks=[pipeline._scale_track(track, low_frame, source_frame) for track in selection.visible_tracks],
            frame_events={},
            driver_roi_by_track={"1": source_driver_roi_bbox} if source_driver_roi_bbox is not None else {},
            face_anchor_by_track={"1": source_face_anchor_bbox} if source_face_anchor_bbox is not None else {},
            face_anchor_conf_by_track={"1": float(face_anchor_conf)} if face_anchor_conf is not None else {},
            plate_conf_by_track={},
            supporting_objects_by_track={},
            explanation_tags_by_track={},
        )
        interval_gt = gt_labels[interval_idx]
        _draw_interval_label(annotated, f"interval:{interval_idx + 1}", 0, (255, 255, 255))
        _draw_interval_label(annotated, f"gt:{interval_gt}", 1, (0, 255, 255))
        _draw_interval_label(annotated, f"pred:{predicted_label}", 2, (0, 200, 255))
        if predicted_orientation is not None:
            _draw_interval_label(
                annotated,
                f"yaw:{predicted_orientation.yaw:.1f} pitch:{predicted_orientation.pitch:.1f} roll:{predicted_orientation.roll:.1f}",
                3,
                (255, 180, 0),
            )
            if raw_orientation is not None and smoothing_frames > 1:
                _draw_interval_label(
                    annotated,
                    f"raw_yaw:{raw_orientation.yaw:.1f} smooth:{len(orientation_history)}",
                    4,
                    (180, 180, 255),
                )
        else:
            _draw_interval_label(annotated, "yaw:n/a pitch:n/a roll:n/a", 3, (120, 120, 120))
        annotated_frames.append(annotated)

    capture.release()
    wall_seconds = time.perf_counter() - start

    buckets: list[OrientationBucket] = []
    correct = 0
    face_correct = 0
    face_intervals = 0
    confusion: Counter[str] = Counter()
    for idx, gt_label in enumerate(gt_labels):
        labels = predictions_by_interval.get(idx, [])
        predicted_label = aggregate_interval_label(labels)
        yaw_values = yaw_by_interval.get(idx, [])
        pitch_values = pitch_by_interval.get(idx, [])
        roll_values = roll_by_interval.get(idx, [])
        bucket = OrientationBucket(
            index=idx + 1,
            gt_label=gt_label,
            predicted_label=predicted_label,
            frame_count=frame_count_by_interval.get(idx, 0),
            face_frame_count=face_count_by_interval.get(idx, 0),
            yaw_values=yaw_values,
            pitch_values=pitch_values,
            roll_values=roll_values,
        )
        buckets.append(bucket)
        confusion[f"{gt_label}->{predicted_label}"] += 1
        if predicted_label == gt_label:
            correct += 1
        if gt_label != NO_FACE:
            face_intervals += 1
            if predicted_label == gt_label:
                face_correct += 1

    summary = {
        "input": str(input_path),
        "model_family": "sixdrepnet",
        "interval_seconds": interval_seconds,
        "yaw_front_threshold_deg": yaw_front_threshold_deg,
        "yaw_center_bias_deg": yaw_center_bias_deg,
        "yaw_right_extra_threshold_deg": yaw_right_extra_threshold_deg,
        "smoothing_frames": smoothing_frames,
        "total_frames": total_frames,
        "sampled_frames": sum(frame_count_by_interval.values()),
        "interval_count": len(gt_labels),
        "interval_accuracy": correct / max(1, len(gt_labels)),
        "face_interval_accuracy": face_correct / max(1, face_intervals),
        "wall_seconds": wall_seconds,
        "confusion": dict(sorted(confusion.items())),
        "intervals": [
            {
                "index": bucket.index,
                "gt_label": bucket.gt_label,
                "predicted_label": bucket.predicted_label,
                "frame_count": bucket.frame_count,
                "face_frame_count": bucket.face_frame_count,
                "mean_yaw": statistics.fmean(bucket.yaw_values) if bucket.yaw_values else None,
                "mean_pitch": statistics.fmean(bucket.pitch_values) if bucket.pitch_values else None,
                "mean_roll": statistics.fmean(bucket.roll_values) if bucket.roll_values else None,
            }
            for bucket in buckets
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "intervals.json").write_text(json.dumps(summary["intervals"], indent=2, ensure_ascii=False), encoding="utf-8")
    if annotated_frames:
        write_annotated_video(output_dir / "annotated.mp4", annotated_frames, fps=max(1, round(fps / pipeline.sample_every_n_frames)))
        cv2.imwrite(str(output_dir / "frame_preview.png"), annotated_frames[0])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--output-root", default="artifacts/eval/face_orientation_benchmark_v1")
    parser.add_argument("--inputs", nargs="+", default=["video_1.mp4", "video_2.mp4", "video_3.mp4"])
    parser.add_argument("--face-expand-ratio", type=float, default=None)
    args = parser.parse_args()

    config = load_yaml(Path(args.config))
    benchmark_cfg = config["face_orientation"]
    interval_seconds = float(benchmark_cfg["interval_seconds"])
    face_expand_ratio = float(benchmark_cfg["face_expand_ratio"]) if args.face_expand_ratio is None else float(args.face_expand_ratio)
    pipeline, orientation_model, yaw_front_threshold_deg, yaw_center_bias_deg, yaw_right_extra_threshold_deg, smoothing_frames = build_pipeline(Path(args.config), face_expand_ratio=face_expand_ratio)
    summaries: list[dict[str, object]] = []
    for input_item in args.inputs:
        pipeline, _orientation_model_ignored, yaw_front_threshold_deg, yaw_center_bias_deg, yaw_right_extra_threshold_deg, smoothing_frames = build_pipeline(Path(args.config), face_expand_ratio=face_expand_ratio)
        input_path = Path(input_item)
        output_dir = Path(args.output_root) / input_path.stem
        summary = benchmark_video(
            pipeline=pipeline,
            orientation_model=orientation_model,
            yaw_front_threshold_deg=yaw_front_threshold_deg,
            yaw_center_bias_deg=yaw_center_bias_deg,
            yaw_right_extra_threshold_deg=yaw_right_extra_threshold_deg,
            smoothing_frames=smoothing_frames,
            interval_seconds=interval_seconds,
            input_path=input_path,
            output_dir=output_dir,
        )
        summaries.append({"video": input_path.name, **summary})
        print(
            f"{input_path.name}: interval_acc={summary['interval_accuracy']:.3f} face_acc={summary['face_interval_accuracy']:.3f} wall_seconds={summary['wall_seconds']:.3f}",
            flush=True,
        )
    (Path(args.output_root) / "benchmark_summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
