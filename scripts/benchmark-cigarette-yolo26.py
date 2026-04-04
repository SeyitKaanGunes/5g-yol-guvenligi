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
from pipeline.runtime.components import OCRResult
from pipeline.runtime.components import ObjectDetectionResult
from pipeline.runtime.components import PlateDetectorModel
from pipeline.runtime.components import YoloDetectorModel
from pipeline.runtime.offline_runner import OfflinePipeline
from pipeline.runtime.offline_runner import write_annotated_video
from pipeline.schemas import BoundingBox


class LocalSmokingDetector:
    def __init__(self, model_path: Path, score_threshold: float, image_size: int = 512) -> None:
        self.model = YoloDetectorModel(
            model_path,
            score_threshold,
            class_names={"cigarette"},
            image_size=image_size,
        )

    def predict_roi(self, frame, roi_bbox: BoundingBox | None) -> list[ObjectDetectionResult]:  # noqa: ANN001
        if roi_bbox is None:
            return []
        crop = frame[roi_bbox.y_min:roi_bbox.y_max, roi_bbox.x_min:roi_bbox.x_max]
        if crop.size == 0:
            return []
        detections = self.model.predict(crop)
        results: list[ObjectDetectionResult] = []
        for detection in detections:
            results.append(
                ObjectDetectionResult(
                    label=detection.label,
                    confidence=detection.confidence,
                    bbox=BoundingBox(
                        x_min=roi_bbox.x_min + detection.bbox.x_min,
                        y_min=roi_bbox.y_min + detection.bbox.y_min,
                        x_max=roi_bbox.x_min + detection.bbox.x_max,
                        y_max=roi_bbox.y_min + detection.bbox.y_max,
                    ),
                )
            )
        if len(results) <= 1:
            return results
        return [max(results, key=lambda item: item.confidence)]


class NoopPhoneDetector:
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


class NoopPlateDetector:
    def predict_vehicle(self, frame, vehicle_bbox: BoundingBox):  # noqa: ANN001
        return None


def _write_json_lines(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True))
            handle.write("\n")


def build_pipeline(config_path: Path, model_path: Path, score_threshold: float, image_size: int) -> OfflinePipeline:
    config = load_yaml(config_path)
    tracker_config = config["tracker"]
    vehicle_config = config["vehicle_detector"]
    driver_anchor_config = config["driver_anchor"]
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
        phone_detector=NoopPhoneDetector(),
        smoking_detector=LocalSmokingDetector(model_path, score_threshold=score_threshold, image_size=image_size),
        cabin_object_detector=NoopCabinObjectDetector(),
        ocr_model=NoopOCRModel(),
        qod_scorer=NoopQodScorer(),
        model_version="yolo26m-cigarette-benchmark",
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
        phone_required_hits=1,
        phone_window_frames=1,
        phone_confidence_threshold=1.0,
    )


def benchmark_vehicle_video(pipeline: OfflinePipeline, input_path: Path, output_dir: Path) -> dict[str, object]:
    capture = cv2.VideoCapture(str(input_path))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 10.0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_index = 0
    sampled_frames = 0
    positive_frames = 0
    total_boxes = 0
    confidence_values: list[float] = []
    detections_jsonl: list[dict[str, object]] = []
    annotated_frames: list = []
    preview_frame = None
    start = time.perf_counter()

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
        smoking_by_track: dict[str, list[ObjectDetectionResult]] = {}
        driver_roi_by_track: dict[str, BoundingBox] = {}
        face_anchor_by_track: dict[str, BoundingBox] = {}
        face_conf_by_track: dict[str, float] = {}
        tags_by_track: dict[str, list[str]] = {}
        smoking_roi_by_track: dict[str, BoundingBox] = {}
        frame_tracks: list[dict[str, object]] = []
        frame_positive = False

        for track in selection.active_tracks[: pipeline.max_analyzed_tracks_per_frame]:
            driver_roi_bbox, face_anchor_bbox, face_anchor_conf, anchor_tags, visible_ratio = pipeline._resolve_driver_anchor(
                track.track_id,
                low_frame,
                track.bbox,
            )
            source_vehicle_bbox = pipeline._scale_bbox(track.bbox, low_frame, source_frame)
            source_driver_roi_bbox = pipeline._scale_bbox(driver_roi_bbox, low_frame, source_frame)
            source_face_anchor_bbox = pipeline._scale_bbox(face_anchor_bbox, low_frame, source_frame)
            anchor_valid = driver_roi_bbox is not None and visible_ratio >= pipeline.min_vehicle_visible_ratio
            smoking_roi, _smoking_roi_tags = pipeline._smoking_search_roi(
                track_id=track.track_id,
                face_bbox=source_face_anchor_bbox,
                face_direction=None,
                vehicle_bbox=source_vehicle_bbox,
                frame_shape=source_frame.shape,
            )
            smoking_boxes = pipeline.smoking_detector.predict_roi(source_frame, smoking_roi) if smoking_roi is not None else []
            if smoking_boxes:
                frame_positive = True
                total_boxes += len(smoking_boxes)
                confidence_values.extend(box.confidence for box in smoking_boxes)
                smoking_by_track[track.track_id] = smoking_boxes
            if source_driver_roi_bbox is not None:
                driver_roi_by_track[track.track_id] = source_driver_roi_bbox
            if source_face_anchor_bbox is not None:
                face_anchor_by_track[track.track_id] = source_face_anchor_bbox
            if face_anchor_conf is not None:
                face_conf_by_track[track.track_id] = float(face_anchor_conf)
            if smoking_roi is not None:
                smoking_roi_by_track[track.track_id] = smoking_roi
            tags_by_track[track.track_id] = anchor_tags + (["direct_cigarette"] if smoking_boxes else [])
            frame_tracks.append(
                {
                    "track_id": track.track_id,
                    "vehicle_bbox": source_vehicle_bbox.model_dump() if source_vehicle_bbox is not None else None,
                    "driver_roi_bbox": source_driver_roi_bbox.model_dump() if source_driver_roi_bbox is not None else None,
                    "face_anchor_bbox": source_face_anchor_bbox.model_dump() if source_face_anchor_bbox is not None else None,
                    "face_anchor_conf": float(face_anchor_conf) if face_anchor_conf is not None else None,
                    "smoking_roi_bbox": smoking_roi.model_dump() if smoking_roi is not None else None,
                    "cigarette_boxes": [
                        {
                            "label": box.label,
                            "confidence": float(box.confidence),
                            "bbox": box.bbox.model_dump(),
                        }
                        for box in smoking_boxes
                    ],
                }
            )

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
            supporting_objects_by_track=smoking_by_track,
            explanation_tags_by_track=tags_by_track,
        )
        smoking_roi_color = (0, 165, 255)
        for track_id, roi_bbox in smoking_roi_by_track.items():
            cv2.rectangle(
                annotated,
                (roi_bbox.x_min, roi_bbox.y_min),
                (roi_bbox.x_max, roi_bbox.y_max),
                smoking_roi_color,
                2,
            )
            cv2.putText(
                annotated,
                f"smoking_roi:{track_id}",
                (roi_bbox.x_min, min(annotated.shape[0] - 10, roi_bbox.y_max + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                smoking_roi_color,
                2,
                cv2.LINE_AA,
            )
        annotated_frames.append(annotated)
        if preview_frame is None and (frame_positive or frame_index == 0):
            preview_frame = annotated.copy()
        frame_index += 1

    capture.release()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json_lines(output_dir / "detections.jsonl", detections_jsonl)
    if annotated_frames:
        write_annotated_video(output_dir / "annotated.mp4", annotated_frames, fps=max(1, round(source_fps / pipeline.sample_every_n_frames)))
    if preview_frame is not None:
        cv2.imwrite(str(output_dir / "frame_preview.png"), preview_frame)
    summary = {
        "input": str(input_path),
        "mode": "vehicle-face",
        "total_frames": total_frames,
        "sampled_frames": sampled_frames,
        "positive_frames": positive_frames,
        "total_boxes": total_boxes,
        "mean_confidence": (sum(confidence_values) / len(confidence_values)) if confidence_values else 0.0,
        "wall_seconds": time.perf_counter() - start,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def benchmark_direct_video(pipeline: OfflinePipeline, input_path: Path, output_dir: Path, sample_stride: int = 6) -> dict[str, object]:
    capture = cv2.VideoCapture(str(input_path))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 10.0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_index = 0
    sampled_frames = 0
    positive_frames = 0
    total_boxes = 0
    confidence_values: list[float] = []
    detections_jsonl: list[dict[str, object]] = []
    annotated_frames: list = []
    preview_frame = None
    start = time.perf_counter()

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        source_frame = frame.copy()
        if frame_index % sample_stride != 0:
            frame_index += 1
            continue
        sampled_frames += 1
        full_bbox = BoundingBox(x_min=0, y_min=0, x_max=source_frame.shape[1], y_max=source_frame.shape[0])
        face_candidates = pipeline.face_anchor_model.detect_roi(source_frame, full_bbox)
        face_bbox, anchor_tags = pipeline._select_driver_face(face_candidates, full_bbox, None, False)
        face_conf = None
        if face_bbox is not None:
            for candidate in face_candidates:
                if candidate.bbox == face_bbox:
                    face_conf = candidate.confidence
                    break
        driver_roi_bbox = pipeline._driver_roi_from_face(face_bbox, source_frame.shape, full_bbox) if face_bbox is not None else None
        smoking_roi, _smoking_roi_tags = pipeline._smoking_search_roi(
            track_id="direct",
            face_bbox=face_bbox,
            face_direction=None,
            vehicle_bbox=full_bbox,
            frame_shape=source_frame.shape,
        )
        smoking_boxes = pipeline.smoking_detector.predict_roi(source_frame, smoking_roi) if smoking_roi is not None else []
        if smoking_boxes:
            positive_frames += 1
            total_boxes += len(smoking_boxes)
            confidence_values.extend(box.confidence for box in smoking_boxes)
        detections_jsonl.append(
            {
                "frame_index": frame_index,
                "face_bbox": face_bbox.model_dump() if face_bbox is not None else None,
                "driver_roi_bbox": driver_roi_bbox.model_dump() if driver_roi_bbox is not None else None,
                "smoking_roi_bbox": smoking_roi.model_dump() if smoking_roi is not None else None,
                "cigarette_boxes": [
                    {
                        "label": box.label,
                        "confidence": float(box.confidence),
                        "bbox": box.bbox.model_dump(),
                    }
                    for box in smoking_boxes
                ],
            }
        )
        annotated = source_frame.copy()
        if driver_roi_bbox is not None:
            cv2.rectangle(annotated, (driver_roi_bbox.x_min, driver_roi_bbox.y_min), (driver_roi_bbox.x_max, driver_roi_bbox.y_max), (255, 255, 0), 2)
            cv2.putText(annotated, "driver_roi", (driver_roi_bbox.x_min, min(annotated.shape[0] - 10, driver_roi_bbox.y_max + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 0), 2, cv2.LINE_AA)
        if face_bbox is not None:
            cv2.rectangle(annotated, (face_bbox.x_min, face_bbox.y_min), (face_bbox.x_max, face_bbox.y_max), (255, 0, 0), 2)
            cv2.putText(annotated, f"driver_face:{face_conf or 0.0:.2f}", (face_bbox.x_min, max(20, face_bbox.y_min - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 0, 0), 2, cv2.LINE_AA)
        if smoking_roi is not None:
            cv2.rectangle(annotated, (smoking_roi.x_min, smoking_roi.y_min), (smoking_roi.x_max, smoking_roi.y_max), (0, 165, 255), 2)
            cv2.putText(annotated, "smoking_roi", (smoking_roi.x_min, min(annotated.shape[0] - 10, smoking_roi.y_max + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 165, 255), 2, cv2.LINE_AA)
        for box in smoking_boxes:
            cv2.rectangle(annotated, (box.bbox.x_min, box.bbox.y_min), (box.bbox.x_max, box.bbox.y_max), (0, 0, 255), 2)
            cv2.putText(annotated, f"cigarette:{box.confidence:.2f}", (box.bbox.x_min, max(20, box.bbox.y_min - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (0, 0, 255), 2, cv2.LINE_AA)
        annotated_frames.append(annotated)
        if preview_frame is None and (smoking_boxes or frame_index == 0):
            preview_frame = annotated.copy()
        frame_index += 1

    capture.release()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json_lines(output_dir / "detections.jsonl", detections_jsonl)
    if annotated_frames:
        write_annotated_video(output_dir / "annotated.mp4", annotated_frames, fps=max(1, round(source_fps / sample_stride)))
    if preview_frame is not None:
        cv2.imwrite(str(output_dir / "frame_preview.png"), preview_frame)
    summary = {
        "input": str(input_path),
        "mode": "direct-face",
        "total_frames": total_frames,
        "sampled_frames": sampled_frames,
        "positive_frames": positive_frames,
        "total_boxes": total_boxes,
        "mean_confidence": (sum(confidence_values) / len(confidence_values)) if confidence_values else 0.0,
        "wall_seconds": time.perf_counter() - start,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--model", default="artifacts/models/cigarette_detector/yolo26m_pseudo_v1/best.pt")
    parser.add_argument("--score-threshold", type=float, default=0.40)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--output-dir", default="artifacts/eval/cigarette_yolo26m_pseudo_v1")
    parser.add_argument("--direct-inputs", nargs="*", default=["cig.mp4", "no_cig.mp4"])
    parser.add_argument("--vehicle-inputs", nargs="*", default=["video_1.mp4", "video_2.mp4", "video_3.mp4"])
    args = parser.parse_args()

    pipeline = build_pipeline(
        Path(args.config),
        Path(args.model),
        score_threshold=float(args.score_threshold),
        image_size=int(args.image_size),
    )

    summaries: list[dict[str, object]] = []
    output_dir = Path(args.output_dir)
    for input_item in args.direct_inputs:
        path = Path(input_item)
        summary = benchmark_direct_video(pipeline, path, output_dir / "direct-face" / path.stem)
        summaries.append({"video": path.name, **summary})
        print(f"{path.name}: positive_frames={summary['positive_frames']} total_boxes={summary['total_boxes']} wall_seconds={summary['wall_seconds']:.3f}", flush=True)
    for input_item in args.vehicle_inputs:
        path = Path(input_item)
        summary = benchmark_vehicle_video(pipeline, path, output_dir / "vehicle-face" / path.stem)
        summaries.append({"video": path.name, **summary})
        print(f"{path.name}: positive_frames={summary['positive_frames']} total_boxes={summary['total_boxes']} wall_seconds={summary['wall_seconds']:.3f}", flush=True)
    (output_dir / "benchmark_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
