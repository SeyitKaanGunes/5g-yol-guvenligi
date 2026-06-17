from __future__ import annotations

"""Benchmark filtered canonical in-cabin supporting object detection path."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from _bootstrap import bootstrap

bootstrap()

from pipeline.config import load_yaml
from pipeline.runtime.cabin_objects import build_cabin_exclusion_regions
from pipeline.runtime.cabin_objects import filter_cabin_object_detections
from pipeline.runtime.components import BehaviorResult
from pipeline.runtime.components import DetectorModel
from pipeline.runtime.components import FaceAnchorModel
from pipeline.runtime.components import OCRResult
from pipeline.runtime.components import ObjectDetectionResult
from pipeline.runtime.components import PhoneDetectorModel
from pipeline.runtime.components import YoloWorldCabinObjectModel
from pipeline.runtime.offline_runner import OfflinePipeline
from pipeline.runtime.offline_runner import write_annotated_video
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


class NoopQodScorer:
    pass


def _write_json_lines(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True))
            handle.write("\n")


def build_context_pipeline(config_path: Path) -> OfflinePipeline:
    config = load_yaml(config_path)
    tracker_config = config["tracker"]
    vehicle_config = config["vehicle_detector"]
    driver_anchor_config = config["driver_anchor"]
    phone_config = config["phone_detector"]
    debug_config = config["debug"]

    anchor_model_path = Path(str(driver_anchor_config["model_path"]))
    if not anchor_model_path.is_absolute():
        anchor_model_path = Path.cwd() / anchor_model_path

    return OfflinePipeline(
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
        qod_scorer=NoopQodScorer(),
        model_version="cabin-object-benchmark",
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


def build_detector(config: dict[str, object], detector_name: str):
    prompts = [str(item) for item in config["prompts"]]
    if detector_name != "yolo_world":
        raise ValueError(f"Desteklenmeyen detector: {detector_name}")
    return YoloWorldCabinObjectModel(
        model_path=Path(str(config["model_path"])),
        prompts=prompts,
        score_threshold=float(config["score_threshold"]),
        image_size=int(config["image_size"]),
    )


def _draw_debug_regions(
    frame,
    *,
    phone_roi_by_track: dict[str, BoundingBox],
    mouth_roi_by_track: dict[str, BoundingBox],
):
    annotated = frame
    phone_roi_color = (0, 165, 255)
    mouth_roi_color = (255, 140, 0)
    for track_id, roi_bbox in phone_roi_by_track.items():
        cv2.rectangle(annotated, (roi_bbox.x_min, roi_bbox.y_min), (roi_bbox.x_max, roi_bbox.y_max), phone_roi_color, 2)
        cv2.putText(
            annotated,
            f"phone_roi:{track_id}",
            (roi_bbox.x_min, min(annotated.shape[0] - 10, roi_bbox.y_max + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            phone_roi_color,
            2,
            cv2.LINE_AA,
        )
    for track_id, roi_bbox in mouth_roi_by_track.items():
        cv2.rectangle(annotated, (roi_bbox.x_min, roi_bbox.y_min), (roi_bbox.x_max, roi_bbox.y_max), mouth_roi_color, 2)
        cv2.putText(
            annotated,
            f"mouth_roi:{track_id}",
            (roi_bbox.x_min, min(annotated.shape[0] - 10, roi_bbox.y_max + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            mouth_roi_color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def benchmark_video(
    pipeline: OfflinePipeline,
    detector,
    *,
    detector_name: str,
    benchmark_config: dict[str, object],
    input_path: Path,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(input_path))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 10.0)
    frame_index = 0
    sampled_frames = 0
    positive_frames = 0
    total_boxes = 0
    confidence_values: list[float] = []
    widths: list[int] = []
    heights: list[int] = []
    detections_jsonl: list[dict[str, object]] = []
    annotated_frames: list = []
    preview_frame = None
    detector_calls = 0
    detector_seconds = 0.0
    overlap_rejections = 0
    blacklist_rejections = 0
    unknown_rejections = 0
    geometry_rejections_total = 0
    disabled_rejections_total = 0
    post_filter_overlap_violations = 0
    label_counts: Counter[str] = Counter()
    track_label_frames: Counter[tuple[str, str]] = Counter()
    active_label_streaks: dict[tuple[str, str], int] = {}
    start = time.perf_counter()
    exclusion_iou_threshold = float(benchmark_config["exclusion_iou_threshold"])
    disabled_labels = {str(label) for label in benchmark_config.get("disabled_labels", [])}
    min_stable_frames = int(benchmark_config.get("min_stable_frames", 1))
    label_min_stable_frames = {
        str(label): max(1, int(frames))
        for label, frames in dict(benchmark_config.get("label_min_stable_frames", {})).items()
    }
    max_box_area_ratio = (
        float(benchmark_config["max_box_area_ratio"]) if benchmark_config.get("max_box_area_ratio") is not None else None
    )
    max_box_width_ratio = (
        float(benchmark_config["max_box_width_ratio"]) if benchmark_config.get("max_box_width_ratio") is not None else None
    )
    max_box_height_ratio = (
        float(benchmark_config["max_box_height_ratio"]) if benchmark_config.get("max_box_height_ratio") is not None else None
    )

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        source_frame = frame.copy()
        low_frame = pipeline._downscale(frame, pipeline.low_quality_width, pipeline.low_quality_height)
        if frame_index % pipeline.sample_every_n_frames != 0:
            frame_index += 1
            continue
        sampled_frames += 1
        selection = pipeline.tracker.update(pipeline.vehicle_detector.predict(low_frame), low_frame.shape)
        visible_tracks = [pipeline._scale_track(track, low_frame, source_frame) for track in selection.visible_tracks]
        ranked_tracks = pipeline._rank_active_tracks(selection.active_tracks)
        seen_streak_keys: set[tuple[str, str]] = set()
        combined_supporting_by_track: dict[str, list[ObjectDetectionResult]] = defaultdict(list)
        phone_roi_by_track: dict[str, BoundingBox] = {}
        mouth_roi_by_track: dict[str, BoundingBox] = {}
        driver_roi_by_track: dict[str, BoundingBox] = {}
        face_anchor_by_track: dict[str, BoundingBox] = {}
        face_conf_by_track: dict[str, float] = {}
        tags_by_track: dict[str, list[str]] = {}
        frame_positive = False
        frame_tracks: list[dict[str, object]] = []

        for track in ranked_tracks:
            driver_roi_bbox, face_anchor_bbox, face_anchor_conf, anchor_tags, visible_ratio = pipeline._resolve_driver_anchor(
                track.track_id,
                low_frame,
                track.bbox,
            )
            source_vehicle_bbox = pipeline._scale_bbox(track.bbox, low_frame, source_frame)
            source_driver_roi_bbox = pipeline._scale_bbox(driver_roi_bbox, low_frame, source_frame)
            source_face_anchor_bbox = pipeline._scale_bbox(face_anchor_bbox, low_frame, source_frame)
            anchor_valid = driver_roi_bbox is not None and visible_ratio >= pipeline.min_vehicle_visible_ratio
            phone_search_roi = (
                pipeline._phone_search_roi(source_driver_roi_bbox, source_vehicle_bbox, source_frame.shape)
                if anchor_valid and source_driver_roi_bbox is not None and source_vehicle_bbox is not None
                else None
            )
            mouth_roi, _smoking_roi_tags = pipeline._smoking_search_roi(
                track_id=track.track_id,
                face_bbox=source_face_anchor_bbox if anchor_valid else None,
                face_direction=None,
                vehicle_bbox=source_vehicle_bbox,
                frame_shape=source_frame.shape,
            )
            phone_boxes = pipeline.phone_detector.predict_roi(source_frame, phone_search_roi) if phone_search_roi is not None else []
            exclusion_regions = build_cabin_exclusion_regions(
                face_anchor_bbox=source_face_anchor_bbox,
                driver_roi_bbox=source_driver_roi_bbox,
                phone_search_roi=phone_search_roi,
                mouth_roi=mouth_roi,
                phone_boxes=phone_boxes,
                cigarette_boxes=[],
            )
            raw_cabin_boxes: list[ObjectDetectionResult] = []
            if source_vehicle_bbox is not None and track.state == "active_moving":
                detector_calls += 1
                detector_start = time.perf_counter()
                raw_cabin_boxes = detector.predict_roi(source_frame, source_vehicle_bbox)
                detector_seconds += time.perf_counter() - detector_start
            cabin_boxes, filter_stats = filter_cabin_object_detections(
                raw_cabin_boxes,
                exclusion_regions,
                exclusion_iou_threshold=exclusion_iou_threshold,
                vehicle_bbox=source_vehicle_bbox,
                disabled_labels=disabled_labels,
                max_box_area_ratio=max_box_area_ratio,
                max_box_width_ratio=max_box_width_ratio,
                max_box_height_ratio=max_box_height_ratio,
            )
            overlap_rejections += filter_stats.rejected_overlap
            blacklist_rejections += filter_stats.rejected_blacklist
            unknown_rejections += filter_stats.rejected_unknown
            geometry_rejections = filter_stats.rejected_geometry
            disabled_rejections = filter_stats.rejected_disabled
            geometry_rejections_total += geometry_rejections
            disabled_rejections_total += disabled_rejections
            post_filter_overlap_violations += filter_stats.post_filter_overlap_violations
            stable_cabin_boxes: list[ObjectDetectionResult] = []
            present_labels = {box.label for box in cabin_boxes}
            for label in present_labels:
                streak_key = (track.track_id, label)
                active_label_streaks[streak_key] = active_label_streaks.get(streak_key, 0) + 1
                seen_streak_keys.add(streak_key)
            for box in cabin_boxes:
                streak_key = (track.track_id, box.label)
                required_stable_frames = label_min_stable_frames.get(box.label, min_stable_frames)
                if active_label_streaks.get(streak_key, 0) >= required_stable_frames:
                    stable_cabin_boxes.append(box)
            combined_supporting_by_track[track.track_id].extend(phone_boxes)
            combined_supporting_by_track[track.track_id].extend(stable_cabin_boxes)
            if phone_search_roi is not None:
                phone_roi_by_track[track.track_id] = phone_search_roi
            if mouth_roi is not None:
                mouth_roi_by_track[track.track_id] = mouth_roi
            if source_driver_roi_bbox is not None:
                driver_roi_by_track[track.track_id] = source_driver_roi_bbox
            if source_face_anchor_bbox is not None:
                face_anchor_by_track[track.track_id] = source_face_anchor_bbox
            if face_anchor_conf is not None:
                face_conf_by_track[track.track_id] = float(face_anchor_conf)
            tags = list(anchor_tags)
            if phone_boxes:
                tags.append("direct_cell_phone")
            if cabin_boxes:
                tags.append(f"cabin_object:{detector_name}")
            tags_by_track[track.track_id] = tags
            if stable_cabin_boxes:
                frame_positive = True
                total_boxes += len(stable_cabin_boxes)
                confidence_values.extend(box.confidence for box in stable_cabin_boxes)
                widths.extend(box.bbox.x_max - box.bbox.x_min for box in stable_cabin_boxes)
                heights.extend(box.bbox.y_max - box.bbox.y_min for box in stable_cabin_boxes)
                for box in stable_cabin_boxes:
                    label_counts[box.label] += 1
                for label in {box.label for box in stable_cabin_boxes}:
                    track_label_frames[(track.track_id, label)] += 1
            frame_tracks.append(
                {
                    "track_id": track.track_id,
                    "vehicle_bbox": source_vehicle_bbox.model_dump() if source_vehicle_bbox is not None else None,
                    "driver_roi_bbox": source_driver_roi_bbox.model_dump() if source_driver_roi_bbox is not None else None,
                    "face_anchor_bbox": source_face_anchor_bbox.model_dump() if source_face_anchor_bbox is not None else None,
                    "face_anchor_conf": float(face_anchor_conf) if face_anchor_conf is not None else None,
                    "phone_search_roi": phone_search_roi.model_dump() if phone_search_roi is not None else None,
                    "mouth_roi": mouth_roi.model_dump() if mouth_roi is not None else None,
                    "phone_boxes": [
                        {
                            "label": box.label,
                            "confidence": float(box.confidence),
                            "bbox": box.bbox.model_dump(),
                        }
                        for box in phone_boxes
                    ],
                    "raw_cabin_boxes": [
                        {
                            "label": box.label,
                            "confidence": float(box.confidence),
                            "bbox": box.bbox.model_dump(),
                        }
                        for box in raw_cabin_boxes
                    ],
                    "filtered_cabin_boxes": [
                        {
                            "label": box.label,
                            "confidence": float(box.confidence),
                            "bbox": box.bbox.model_dump(),
                        }
                        for box in cabin_boxes
                    ],
                    "stable_cabin_boxes": [
                        {
                            "label": box.label,
                            "confidence": float(box.confidence),
                            "bbox": box.bbox.model_dump(),
                        }
                        for box in stable_cabin_boxes
                    ],
                    "filter_stats": {
                        "kept_count": filter_stats.kept_count,
                        "rejected_blacklist": filter_stats.rejected_blacklist,
                        "rejected_unknown": filter_stats.rejected_unknown,
                        "rejected_overlap": filter_stats.rejected_overlap,
                        "rejected_geometry": geometry_rejections,
                        "rejected_disabled": disabled_rejections,
                        "post_filter_overlap_violations": filter_stats.post_filter_overlap_violations,
                    },
                }
            )
        stale_keys = [key for key in active_label_streaks if key not in seen_streak_keys]
        for stale_key in stale_keys:
            active_label_streaks.pop(stale_key, None)

        if frame_positive:
            positive_frames += 1
        detections_jsonl.append({"frame_index": frame_index, "tracks": frame_tracks})
        annotated = pipeline._draw_annotation(
            source_frame,
            visible_tracks=visible_tracks,
            frame_events={},
            driver_roi_by_track=driver_roi_by_track,
            face_anchor_by_track=face_anchor_by_track,
            face_anchor_conf_by_track=face_conf_by_track,
            plate_conf_by_track={},
            supporting_objects_by_track=dict(combined_supporting_by_track),
            explanation_tags_by_track=tags_by_track,
        )
        annotated = _draw_debug_regions(
            annotated,
            phone_roi_by_track=phone_roi_by_track,
            mouth_roi_by_track=mouth_roi_by_track,
        )
        annotated_frames.append(annotated)
        if preview_frame is None and (frame_positive or frame_index == 0):
            preview_frame = annotated.copy()
        frame_index += 1

    capture.release()
    wall_seconds = time.perf_counter() - start
    stable_track_labels = [
        {
            "track_id": track_id,
            "label": label,
            "frames": count,
        }
        for (track_id, label), count in sorted(track_label_frames.items())
        if count >= 3
    ]
    _write_json_lines(output_dir / "detections.jsonl", detections_jsonl)
    if annotated_frames:
        write_annotated_video(output_dir / "annotated.mp4", annotated_frames, fps=max(1, round(source_fps / pipeline.sample_every_n_frames)))
    if preview_frame is not None:
        cv2.imwrite(str(output_dir / "frame_preview.png"), preview_frame)
    summary = {
        "input": str(input_path),
        "detector": detector_name,
        "total_frames": total_frames,
        "sampled_frames": sampled_frames,
        "positive_frames": positive_frames,
        "total_boxes": total_boxes,
        "mean_confidence": (sum(confidence_values) / len(confidence_values)) if confidence_values else 0.0,
        "mean_box_width": (sum(widths) / len(widths)) if widths else 0.0,
        "mean_box_height": (sum(heights) / len(heights)) if heights else 0.0,
        "detector_calls": detector_calls,
        "detector_seconds": detector_seconds,
        "wall_seconds": wall_seconds,
        "rejected_overlap": overlap_rejections,
        "rejected_blacklist": blacklist_rejections,
        "rejected_unknown": unknown_rejections,
        "rejected_geometry": geometry_rejections_total,
        "rejected_disabled": disabled_rejections_total,
        "overlap_violations_post_filter": post_filter_overlap_violations,
        "label_counts": dict(sorted(label_counts.items())),
        "stable_track_labels": stable_track_labels,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--output-root", default="artifacts/eval/cabin_object_yoloworld")
    parser.add_argument("--inputs", nargs="+", default=["video_1.mp4", "video_2.mp4", "video_3.mp4"])
    args = parser.parse_args()

    config = load_yaml(Path(args.config))
    benchmark_config = config["cabin_object_detector"]
    detector_name = "yolo_world"
    detector = build_detector(benchmark_config, detector_name)
    detector_summaries: list[dict[str, object]] = []
    for input_item in args.inputs:
        pipeline = build_context_pipeline(Path(args.config))
        input_path = Path(input_item)
        output_dir = Path(args.output_root) / input_path.stem
        summary = benchmark_video(
            pipeline,
            detector,
            detector_name=detector_name,
            benchmark_config=benchmark_config,
            input_path=input_path,
            output_dir=output_dir,
        )
        detector_summaries.append({"video": input_path.name, **summary})
        print(
            f"{detector_name}:{input_path.name} positive_frames={summary['positive_frames']} "
            f"total_boxes={summary['total_boxes']} detector_seconds={summary['detector_seconds']:.3f} "
            f"wall_seconds={summary['wall_seconds']:.3f}",
            flush=True,
        )
    (Path(args.output_root) / "benchmark_summary.json").write_text(json.dumps(detector_summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
