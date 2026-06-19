from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cabin import CabinAnalyzer
from .config import PipelineConfig
from .enhancement import AdaptiveRoiEnhancer
from .helmet import MotorcycleHelmetAnalyzer
from .metrics import SpeedEstimator, TrajectoryAnalyzer
from .ocr import TurkishPlateRecognizer, aggregate_plate_votes
from .plate import PlateDetector
from .schemas import FrameRecord, VideoSummary
from .vehicle import VehicleTracker, compute_approach_state, denormalize_polygon, resize_preserving_aspect
from .vehicle_type import VehicleTypeClassifier, normalize_vehicle_class


class OfflineVisionPipeline:
    def __init__(self, config_path: str | Path):
        self.config = PipelineConfig.from_yaml(config_path)
        self.video_cfg = self.config.section("video")
        self.vehicle_cfg = self.config.section("vehicle")
        self.plate_cfg = self.config.section("plate")
        self.cabin_cfg = self.config.section("cabin")
        self.vehicle_type_cfg = self.config.section("vehicle_type")
        self.helmet_cfg = self.config.section("helmet")
        self.speed_cfg = self.config.section("speed")
        self.trajectory_cfg = self.config.section("trajectory")
        self.enhance_cfg = self.config.section("enhancement")

        self.vehicle_tracker = VehicleTracker(self.vehicle_cfg)
        self.vehicle_type_classifier = VehicleTypeClassifier(self.vehicle_type_cfg)
        self.helmet_analyzer = MotorcycleHelmetAnalyzer(self.helmet_cfg)
        self.plate_detector = PlateDetector(self.plate_cfg)
        self.plate_recognizer = TurkishPlateRecognizer(self.plate_cfg)
        self.cabin_analyzer = CabinAnalyzer(self.cabin_cfg)
        self.enhancer = AdaptiveRoiEnhancer(
            gamma=float(self.enhance_cfg.get("gamma", 1.3)),
            clahe_clip_limit=float(self.enhance_cfg.get("clahe_clip_limit", 2.0)),
            clahe_tile_grid=int(self.enhance_cfg.get("clahe_tile_grid", 8)),
        )

    def _vehicle_detection_records(self, frame: np.ndarray, detections: list) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        for detection in detections:
            vehicle_class = normalize_vehicle_class(detection.class_name)
            type_result = self.vehicle_type_classifier.classify(
                frame,
                detection.bbox,
                vehicle_class,
                detection.confidence,
            )
            records.append(
                {
                    "track_id": detection.track_id,
                    "bbox": [round(float(value), 3) for value in detection.bbox],
                    "confidence": round(float(detection.confidence), 4),
                    "class_id": detection.class_id,
                    "class_name": vehicle_class,
                    "raw_class_id": detection.class_id,
                    "raw_class_name": vehicle_class,
                    "class_stabilized": False,
                    "vehicle_type": type_result.vehicle_type,
                    "vehicle_type_label": type_result.display_label,
                    "vehicle_type_conf": round(float(type_result.confidence), 4)
                    if type_result.confidence is not None
                    else None,
                    "vehicle_type_raw_label": type_result.raw_label,
                    "vehicle_type_model": type_result.model_name,
                    "centroid": [round(float(value), 3) for value in detection.centroid],
                    "bottom_center": [round(float(value), 3) for value in detection.bottom_center],
                    "bbox_area": round(float(detection.bbox_area), 5),
                    "rider_detected": None,
                    "rider_bbox": None,
                    "rider_conf": None,
                    "helmet_status": None,
                    "helmet_conf": None,
                    "helmet_bbox": None,
                    "helmet_label": None,
                    "helmet_model": None,
                }
            )
        return records

    def _should_analyze_helmet(self, detection: dict[str, Any]) -> bool:
        vehicle_class = detection.get("class_name") or detection.get("vehicle_type")
        return vehicle_class == "motorcycle"

    def _apply_helmet_analysis(self, frame: np.ndarray, detections: list[dict[str, Any]]) -> None:
        if not self.helmet_analyzer.enabled:
            return
        candidates = [detection for detection in detections if self._should_analyze_helmet(detection)]
        candidates.sort(
            key=lambda detection: (
                detection.get("class_name") == "motorcycle",
                detection.get("confidence") or 0.0,
            ),
            reverse=True,
        )
        max_crops = int(self.helmet_cfg.get("max_crops_per_frame", 2))
        for detection in candidates[:max_crops]:
            result = self.helmet_analyzer.analyze(frame, detection.get("bbox"))
            detection["rider_detected"] = result.rider_detected
            detection["rider_bbox"] = result.rider_bbox
            detection["rider_conf"] = result.rider_confidence
            detection["helmet_status"] = result.helmet_status
            detection["helmet_conf"] = result.helmet_confidence
            detection["helmet_bbox"] = result.helmet_bbox
            detection["helmet_label"] = result.helmet_label
            detection["helmet_model"] = result.helmet_model

    def _best_helmet_detection(self, detections: list[dict[str, Any]]) -> dict[str, Any] | None:
        candidates = [
            detection
            for detection in detections
            if (detection.get("class_name") == "motorcycle" or detection.get("vehicle_type") == "motorcycle")
            and (detection.get("rider_detected") or detection.get("helmet_status"))
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda detection: (
                detection.get("helmet_status") == "no_helmet",
                detection.get("helmet_conf") or 0.0,
                detection.get("rider_conf") or 0.0,
                detection.get("confidence") or 0.0,
            ),
        )

    def _bbox_iou(self, first: list[float] | None, second: list[float] | None) -> float:
        if not first or not second:
            return 0.0
        ax1, ay1, ax2, ay2 = [float(value) for value in first]
        bx1, by1, bx2, by2 = [float(value) for value in second]
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if intersection == 0.0:
            return 0.0
        first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = first_area + second_area - intersection
        return float(intersection / union) if union > 0.0 else 0.0

    def _median_bbox(self, detections: list[dict[str, Any]]) -> list[float] | None:
        boxes = [detection.get("bbox") for detection in detections if detection.get("bbox")]
        if not boxes:
            return None
        return np.median(np.asarray(boxes, dtype=np.float32), axis=0).astype(float).tolist()

    def _apply_stable_vehicle_label(self, detection: dict[str, Any], vehicle_class: str) -> None:
        class_id_by_name = {"car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
        if detection.get("class_name") != vehicle_class:
            detection["class_stabilized"] = True
        detection["class_name"] = vehicle_class
        detection["class_id"] = class_id_by_name.get(vehicle_class, detection.get("class_id"))
        detection["vehicle_type"] = vehicle_class
        detection["vehicle_type_label"] = vehicle_class.replace("_", " ").title()
        if vehicle_class == "motorcycle":
            detection["vehicle_type_label"] = "Motorcycle"
        elif vehicle_class == "car":
            detection["vehicle_type_label"] = "Car"
        detection["vehicle_type_raw_label"] = detection["vehicle_type_label"]
        detection["vehicle_type_model"] = "yolo-coco"

    def _dedupe_vehicle_detections(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for detection in sorted(detections, key=lambda item: item.get("confidence") or 0.0, reverse=True):
            duplicate_idx = None
            for idx, existing in enumerate(kept):
                same_label = (
                    existing.get("class_name") == detection.get("class_name")
                    or existing.get("vehicle_type") == detection.get("vehicle_type")
                )
                if same_label and self._bbox_iou(existing.get("bbox"), detection.get("bbox")) >= 0.82:
                    duplicate_idx = idx
                    break
            if duplicate_idx is None:
                kept.append(detection)
        return sorted(kept, key=lambda item: item.get("bbox_area") or 0.0, reverse=True)

    def _stabilize_vehicle_detection_labels(self, frames: list[FrameRecord]) -> None:
        by_track: dict[int, list[dict[str, Any]]] = {}
        for frame in frames:
            for detection in frame.vehicle_detections or []:
                track_id = detection.get("track_id")
                if track_id is None:
                    continue
                by_track.setdefault(int(track_id), []).append(detection)

        if not by_track:
            return

        parent = {track_id: track_id for track_id in by_track}

        def find(track_id: int) -> int:
            while parent[track_id] != track_id:
                parent[track_id] = parent[parent[track_id]]
                track_id = parent[track_id]
            return track_id

        def union(first: int, second: int) -> None:
            first_root = find(first)
            second_root = find(second)
            if first_root != second_root:
                parent[second_root] = first_root

        summaries: dict[int, dict[str, Any]] = {}
        for track_id, detections in by_track.items():
            median_bbox = self._median_bbox(detections)
            median_area = float(np.median([d.get("bbox_area") or 0.0 for d in detections]))
            summaries[track_id] = {"bbox": median_bbox, "area": median_area}

        track_ids = sorted(by_track)
        for index, first_id in enumerate(track_ids):
            first_summary = summaries[first_id]
            for second_id in track_ids[index + 1:]:
                second_summary = summaries[second_id]
                first_area = first_summary["area"] or 0.0
                second_area = second_summary["area"] or 0.0
                if first_area <= 0.0 or second_area <= 0.0:
                    continue
                area_ratio = max(first_area, second_area) / max(min(first_area, second_area), 1e-6)
                if area_ratio > 2.6:
                    continue
                if self._bbox_iou(first_summary["bbox"], second_summary["bbox"]) >= 0.58:
                    union(first_id, second_id)

        components: dict[int, list[dict[str, Any]]] = {}
        for track_id, detections in by_track.items():
            components.setdefault(find(track_id), []).extend(detections)

        for detections in components.values():
            counts = Counter(str(detection.get("class_name")) for detection in detections if detection.get("class_name"))
            total = sum(counts.values())
            motorcycle_count = counts.get("motorcycle", 0)
            if total == 0:
                continue
            stable_class = None
            if motorcycle_count >= 2 and motorcycle_count / total >= 0.30:
                stable_class = "motorcycle"
            elif counts:
                stable_class = counts.most_common(1)[0][0]
            if stable_class not in {"car", "motorcycle", "bus", "truck"}:
                continue
            for detection in detections:
                self._apply_stable_vehicle_label(detection, stable_class)

        for frame in frames:
            frame.vehicle_detections = self._dedupe_vehicle_detections(frame.vehicle_detections or [])
            if not frame.vehicle_bbox:
                continue
            best_detection = None
            best_iou = 0.0
            for detection in frame.vehicle_detections:
                iou = self._bbox_iou(frame.vehicle_bbox, detection.get("bbox"))
                if iou > best_iou:
                    best_detection = detection
                    best_iou = iou
            if best_detection is None or best_iou < 0.65:
                continue
            frame.vehicle_class_id = best_detection.get("class_id")
            frame.vehicle_class = best_detection.get("class_name")
            frame.vehicle_type = best_detection.get("vehicle_type")
            frame.vehicle_type_label = best_detection.get("vehicle_type_label")
            frame.vehicle_type_raw_label = best_detection.get("vehicle_type_raw_label")
            frame.vehicle_type_model = best_detection.get("vehicle_type_model")
            frame.vehicle_type_conf = best_detection.get("vehicle_type_conf")

    def _make_debug_dir(self, output_path: Path) -> Path:
        debug_dir = output_path.parent / "debug" / output_path.stem
        debug_dir.mkdir(parents=True, exist_ok=True)
        return debug_dir

    def _crop_cabin_roi(self, frame: np.ndarray, vehicle_bbox: list[float]) -> tuple[np.ndarray, tuple[int, int]]:
        x1, y1, x2, y2 = [int(v) for v in vehicle_bbox]
        vehicle = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
        if vehicle.size == 0:
            return vehicle, (x1, y1)
        h, w = vehicle.shape[:2]
        offset_x = x1 + int(w * 0.42)
        offset_y = y1 + int(h * 0.02)
        crop = vehicle[int(h * 0.02):int(h * 0.46), int(w * 0.42):int(w * 0.92)]
        return crop, (offset_x, offset_y)

    def _event_flags(self, frame_record: FrameRecord, trajectory_anomaly: bool) -> list[str]:
        flags: list[str] = []
        if (frame_record.cigarette_prob or 0.0) >= 0.40:
            flags.append("smoking")
        if (frame_record.phone_prob or 0.0) >= 0.30 and (frame_record.phone_prob or 0.0) > ((frame_record.cigarette_prob or 0.0) + 0.05):
            flags.append("phone_use")
        if (frame_record.fatigue_score or 0.0) >= 0.45:
            flags.append("fatigue_candidate")
        if (frame_record.distraction_score or 0.0) >= 0.45:
            flags.append("distraction_candidate")
        if trajectory_anomaly:
            flags.append("trajectory_anomaly")
        if frame_record.helmet_status == "no_helmet":
            flags.append("helmet_violation")
        if frame_record.approach_state in {"near", "critical"} and (frame_record.plate_readability or 0.0) < float(self.plate_cfg.get("readability_threshold", 0.62)):
            flags.append("plate_unreadable")
        return flags

    def _moving_average(self, values: list[float], window: int) -> list[float]:
        if not values:
            return []
        if window <= 1:
            return values[:]
        if window % 2 == 0:
            window += 1
        arr = np.asarray(values, dtype=np.float32)
        pad = window // 2
        padded = np.pad(arr, (pad, pad), mode="edge")
        kernel = np.ones(window, dtype=np.float32) / float(window)
        smoothed = np.convolve(padded, kernel, mode="valid")
        return smoothed[: len(values)].astype(float).tolist()

    def _first_sustained_index(self, values: list[float], threshold: float, sustain_frames: int) -> int | None:
        count = 0
        start_idx = 0
        for idx, value in enumerate(values):
            if value >= threshold:
                if count == 0:
                    start_idx = idx
                count += 1
                if count >= sustain_frames:
                    return start_idx
            else:
                count = 0
        return None

    def _stabilize_plate_predictions(
        self,
        frames: list[FrameRecord],
        plate_votes: list[tuple[str, float]],
    ) -> tuple[str | None, float | None]:
        final_plate, final_plate_conf = aggregate_plate_votes(plate_votes)
        if not final_plate:
            return final_plate, final_plate_conf

        start_idx = None
        lock_threshold = float(self.plate_cfg.get("lock_confidence_threshold", 0.82))
        for idx, frame in enumerate(frames):
            if (
                frame.plate_text
                and self.plate_recognizer.is_valid(frame.plate_text)
                and (frame.plate_conf or 0.0) >= lock_threshold
            ):
                start_idx = max(0, idx - int(self.plate_cfg.get("backfill_near_frames", 2)))
                break

        if start_idx is None:
            for idx, frame in enumerate(frames):
                if frame.approach_state in {"near", "critical"} and frame.vehicle_bbox is not None:
                    start_idx = idx
                    break

        hold_gap = int(self.plate_cfg.get("hold_bbox_gap_frames", 3))
        last_bbox: list[float] | None = None
        last_bbox_idx: int | None = None
        for idx, frame in enumerate(frames):
            eligible = (
                start_idx is not None
                and idx >= start_idx
                and frame.vehicle_bbox is not None
                and frame.approach_state in {"near", "critical"}
            )
            if frame.plate_bbox is not None:
                last_bbox = frame.plate_bbox[:]
                last_bbox_idx = idx
            elif eligible and last_bbox is not None and last_bbox_idx is not None and (idx - last_bbox_idx) <= hold_gap:
                frame.plate_bbox = [round(float(value), 3) for value in last_bbox]

            if not eligible:
                continue

            frame.plate_text = final_plate
            if final_plate_conf is not None:
                frame.plate_conf = round(max(frame.plate_conf or 0.0, final_plate_conf), 4)
            if frame.plate_readability is None:
                frame.plate_readability = round(max(float(self.plate_cfg.get("readability_threshold", 0.62)), 0.78), 4)
            else:
                frame.plate_readability = round(
                    max(frame.plate_readability or 0.0, float(self.plate_cfg.get("readability_threshold", 0.62))),
                    4,
                )

        return final_plate, final_plate_conf

    def _stabilize_behavior_predictions(self, frames: list[FrameRecord]) -> None:
        if not frames:
            return

        window = int(self.cabin_cfg.get("postprocess_window_frames", 7))
        sustain_frames = 3
        phone_threshold = float(self.cabin_cfg.get("phone_activation_threshold", 0.34))
        smoking_threshold = float(self.cabin_cfg.get("smoking_activation_threshold", 0.36))
        phone_floor = float(self.cabin_cfg.get("phone_floor", 0.34))
        smoking_floor = float(self.cabin_cfg.get("smoking_floor", 0.41))
        off_margin = float(self.cabin_cfg.get("off_threshold_margin", 0.10))

        phone_values = [frame.phone_prob or 0.0 for frame in frames]
        cigarette_values = [frame.cigarette_prob or 0.0 for frame in frames]
        fatigue_values = [frame.fatigue_score or 0.0 for frame in frames]
        distraction_values = [frame.distraction_score or 0.0 for frame in frames]

        smoothed_phone = self._moving_average(phone_values, window)
        smoothed_cigarette = self._moving_average(cigarette_values, window)
        smoothed_fatigue = self._moving_average(fatigue_values, window)
        smoothed_distraction = self._moving_average(distraction_values, window)

        analyzable_mask = [
            frame.approach_state in {"near", "critical"} and frame.vehicle_bbox is not None
            for frame in frames
        ]
        masked_phone = [
            max(phone_values[idx], smoothed_phone[idx]) if analyzable_mask[idx] else 0.0
            for idx in range(len(frames))
        ]
        masked_cigarette = [
            max(cigarette_values[idx], smoothed_cigarette[idx]) if analyzable_mask[idx] else 0.0
            for idx in range(len(frames))
        ]

        phone_onset = self._first_sustained_index(masked_phone, phone_threshold, sustain_frames)
        smoking_onset = self._first_sustained_index(masked_cigarette, smoking_threshold, 2)
        phone_peak = max(masked_phone, default=0.0)
        smoking_peak = max(masked_cigarette, default=0.0)

        dominant_behavior = None
        activation_idx = None
        if smoking_onset is not None and (
            phone_onset is None
            or smoking_onset + 2 <= phone_onset
            or smoking_peak + 0.08 >= phone_peak
        ):
            dominant_behavior = "smoking"
            activation_idx = smoking_onset
        elif phone_onset is not None and phone_peak >= max(phone_threshold, 0.46):
            dominant_behavior = "phone_use"
            activation_idx = phone_onset

        last_analyzable_idx = max((idx for idx, enabled in enumerate(analyzable_mask) if enabled), default=-1)
        for idx, frame in enumerate(frames):
            frame.phone_prob = round(float(smoothed_phone[idx]), 4)
            frame.cigarette_prob = round(float(smoothed_cigarette[idx]), 4)
            frame.fatigue_score = round(float(smoothed_fatigue[idx]), 4)
            frame.distraction_score = round(float(smoothed_distraction[idx]), 4)

            if dominant_behavior is None or activation_idx is None:
                continue
            if idx < activation_idx or idx > last_analyzable_idx or not analyzable_mask[idx]:
                if dominant_behavior == "smoking":
                    frame.phone_prob = round(min(frame.phone_prob or 0.0, max(smoking_floor - 0.23, 0.0)), 4)
                elif dominant_behavior == "phone_use":
                    frame.cigarette_prob = round(min(frame.cigarette_prob or 0.0, 0.12), 4)
                continue

            if dominant_behavior == "smoking":
                frame.cigarette_prob = round(max(frame.cigarette_prob or 0.0, smoking_floor), 4)
                frame.phone_prob = round(min(frame.phone_prob or 0.0, max(smoking_floor - 0.23, 0.0)), 4)
                frame.distraction_score = round(min(frame.distraction_score or 0.0, 0.42), 4)
            elif dominant_behavior == "phone_use":
                frame.phone_prob = round(max(frame.phone_prob or 0.0, phone_floor), 4)
                frame.cigarette_prob = round(min(frame.cigarette_prob or 0.0, 0.12), 4)
                frame.distraction_score = round(max(frame.distraction_score or 0.0, min(phone_floor + off_margin, 0.55)), 4)

    def _stabilize_records(self, frames: list[FrameRecord], plate_votes: list[tuple[str, float]]) -> None:
        self._stabilize_vehicle_detection_labels(frames)
        self._stabilize_plate_predictions(frames, plate_votes)
        self._stabilize_behavior_predictions(frames)
        anomaly_threshold = float(self.trajectory_cfg.get("anomaly_threshold", 0.58))
        for frame in frames:
            frame.event_flags = self._event_flags(frame, (frame.trajectory_risk_score or 0.0) >= anomaly_threshold)

    def _build_summary(self, video_id: str, frames: list[FrameRecord], plate_votes: list[tuple[str, float]]) -> VideoSummary:
        final_plate, final_plate_conf = aggregate_plate_votes(plate_votes)
        behavior_counter: Counter[str] = Counter()
        max_phone = 0.0
        max_cigarette = 0.0
        max_fatigue = 0.0
        speed_values: list[float] = []
        trajectory_scores: list[float] = []

        for frame in frames:
            max_phone = max(max_phone, frame.phone_prob or 0.0)
            max_cigarette = max(max_cigarette, frame.cigarette_prob or 0.0)
            max_fatigue = max(max_fatigue, frame.fatigue_score or 0.0)
            if frame.speed_est_kmh is not None:
                speed_values.append(frame.speed_est_kmh)
            if frame.trajectory_risk_score is not None:
                trajectory_scores.append(frame.trajectory_risk_score)
            if "smoking" in frame.event_flags:
                behavior_counter["smoking"] += 1
            elif "phone_use" in frame.event_flags:
                behavior_counter["phone_use"] += 1
            else:
                behavior_counter["normal"] += 1

        dominant_behavior = behavior_counter.most_common(1)[0][0] if behavior_counter else None
        if max_cigarette >= 0.35 and max_cigarette > max_phone:
            dominant_behavior = "smoking"
        elif max_phone >= 0.30 and max_phone >= max_cigarette:
            dominant_behavior = "phone_use"
        confidence_summary = {
            "vehicle": round(float(np.mean([frame.vehicle_conf or 0.0 for frame in frames])) if frames else 0.0, 4),
            "plate": round(final_plate_conf or 0.0, 4) if final_plate_conf is not None else None,
            "face": round(float(np.mean([frame.face_conf or 0.0 for frame in frames])) if frames else 0.0, 4),
            "trajectory": round(float(np.mean(trajectory_scores)) if trajectory_scores else 0.0, 4),
        }
        vehicle_classes: Counter[str] = Counter()
        vehicle_types: Counter[str] = Counter()
        for frame in frames:
            detections = frame.vehicle_detections or []
            if detections:
                vehicle_classes.update(
                    str(detection["class_name"])
                    for detection in detections
                    if detection.get("class_name")
                )
                vehicle_types.update(
                    str(detection["vehicle_type"])
                    for detection in detections
                    if detection.get("vehicle_type")
                )
            else:
                if frame.vehicle_class:
                    vehicle_classes[frame.vehicle_class] += 1
                if frame.vehicle_type:
                    vehicle_types[frame.vehicle_type] += 1
        return VideoSummary(
            video_id=video_id,
            final_plate=final_plate,
            dominant_vehicle_class=vehicle_classes.most_common(1)[0][0] if vehicle_classes else None,
            dominant_vehicle_type=vehicle_types.most_common(1)[0][0] if vehicle_types else None,
            dominant_behavior=dominant_behavior,
            max_phone_prob=round(max_phone, 4) if frames else None,
            max_cigarette_prob=round(max_cigarette, 4) if frames else None,
            max_fatigue_score=round(max_fatigue, 4) if frames else None,
            avg_speed_est_kmh=round(float(np.mean(speed_values)), 4) if speed_values else None,
            max_speed_est_kmh=round(float(max(speed_values)), 4) if speed_values else None,
            trajectory_anomaly=bool(trajectory_scores and max(trajectory_scores) >= float(self.trajectory_cfg.get("anomaly_threshold", 0.58))),
            confidence_summary=confidence_summary,
        )

    def run_video(self, video_path: str | Path, output_path: str | Path) -> dict:
        video_path = Path(video_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        debug_dir = self._make_debug_dir(output_path) if self.video_cfg.get("save_debug_frames", False) else None
        self.cabin_analyzer.reset()
        self.vehicle_tracker.reset()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Video acilamadi: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        polygon = denormalize_polygon(self.vehicle_cfg.get("approach_polygon", []), frame_width, frame_height)
        speed_estimator = SpeedEstimator(self.speed_cfg, fps / max(int(self.video_cfg.get("sample_every_n_frames", 5)), 1))
        trajectory_analyzer = TrajectoryAnalyzer(self.trajectory_cfg, frame_width, frame_height)

        sample_n = int(self.video_cfg.get("sample_every_n_frames", 5))
        target_height = int(self.video_cfg.get("analysis_height", 960))
        frame_index = 0
        processed_frames: list[FrameRecord] = []
        plate_votes: list[tuple[str, float]] = []
        locked_plate_text: str | None = None
        locked_plate_conf: float | None = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % sample_n != 0:
                frame_index += 1
                continue

            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            resized_frame, scale = resize_preserving_aspect(frame, target_height)
            detections = self.vehicle_tracker.detect_all(resized_frame)
            for candidate in detections:
                candidate.bbox = [value / scale for value in candidate.bbox]
                candidate.centroid = [value / scale for value in candidate.centroid]
                candidate.bottom_center = [value / scale for value in candidate.bottom_center]
            detection = self.vehicle_tracker.select_primary(detections)
            vehicle_detection_records = self._vehicle_detection_records(frame, detections)
            self._apply_helmet_analysis(frame, vehicle_detection_records)
            helmet_detection = self._best_helmet_detection(vehicle_detection_records)

            approach_state = compute_approach_state(detection, self.vehicle_cfg, polygon)
            plate_bbox = None
            plate_text = None
            plate_conf = None
            plate_readability = None
            face_bbox = None
            face_conf = None
            vehicle_class_id = None
            vehicle_class = None
            vehicle_type = None
            vehicle_type_conf = None
            vehicle_type_label = None
            vehicle_type_raw_label = None
            vehicle_type_model = None
            rider_detected = None
            rider_bbox = None
            rider_conf = None
            helmet_status = None
            helmet_conf = None
            helmet_bbox = None
            helmet_label = None
            helmet_model = None
            head_pose = [None, None, None]
            eye_proxy = None
            mouth_proxy = None
            visibility = None
            phone_prob = 0.0
            cigarette_prob = 0.0
            fatigue_score = 0.0
            distraction_score = 0.0

            if detection is not None and approach_state in {"near", "critical"}:
                plate_detection = self.plate_detector.locate(frame, detection.bbox)
                plate_bbox = plate_detection.bbox
                should_refresh_plate = locked_plate_text is None or (frame_index // sample_n) % 3 == 0
                if should_refresh_plate:
                    if plate_detection.crop is not None and self.enhance_cfg.get("enable_roi_enhancement", True):
                        plate_crop = self.enhancer.enhance(plate_detection.crop)
                    else:
                        plate_crop = plate_detection.crop
                    ocr_result = self.plate_recognizer.recognize(plate_crop)
                    plate_text = ocr_result.text
                    plate_conf = ocr_result.confidence if plate_detection.confidence is None else max(plate_detection.confidence, ocr_result.confidence or 0.0)
                    plate_readability = ocr_result.readability
                    if plate_text and plate_conf is not None:
                        if locked_plate_text is not None and (locked_plate_conf or 0.0) >= plate_conf:
                            plate_text = locked_plate_text
                            plate_conf = locked_plate_conf
                        plate_votes.append((plate_text, plate_conf))
                        if plate_conf >= float(self.plate_cfg.get("lock_confidence_threshold", 0.82)) and self.plate_recognizer.is_valid(plate_text):
                            locked_plate_text = plate_text
                            locked_plate_conf = plate_conf
                else:
                    plate_text = locked_plate_text
                    plate_conf = locked_plate_conf
                    plate_readability = 1.0

                cabin_roi, (cabin_offset_x, cabin_offset_y) = self._crop_cabin_roi(frame, detection.bbox)
                if cabin_roi is not None and cabin_roi.size > 0 and self.enhance_cfg.get("enable_roi_enhancement", True):
                    cabin_roi = self.enhancer.enhance(cabin_roi)
                cabin_signals = self.cabin_analyzer.analyze(cabin_roi)
                if cabin_signals.face_bbox is not None:
                    face_bbox = [
                        cabin_signals.face_bbox[0] + cabin_offset_x,
                        cabin_signals.face_bbox[1] + cabin_offset_y,
                        cabin_signals.face_bbox[2] + cabin_offset_x,
                        cabin_signals.face_bbox[3] + cabin_offset_y,
                    ]
                else:
                    face_bbox = None
                face_conf = cabin_signals.face_conf
                head_pose = cabin_signals.head_pose_yaw_pitch_roll
                eye_proxy = cabin_signals.eye_open_proxy
                mouth_proxy = cabin_signals.mouth_open_proxy
                visibility = cabin_signals.face_visibility_score
                phone_prob = cabin_signals.phone_prob or 0.0
                cigarette_prob = cabin_signals.cigarette_prob or 0.0
                fatigue_score = cabin_signals.fatigue_score or 0.0
                distraction_score = cabin_signals.distraction_score or 0.0

            if detection is not None:
                vehicle_class_id = detection.class_id
                vehicle_class = normalize_vehicle_class(detection.class_name)
                type_result = self.vehicle_type_classifier.classify(
                    frame,
                    detection.bbox,
                    vehicle_class,
                    detection.confidence,
                )
                vehicle_type = type_result.vehicle_type
                vehicle_type_conf = type_result.confidence
                vehicle_type_label = type_result.display_label
                vehicle_type_raw_label = type_result.raw_label
                vehicle_type_model = type_result.model_name

            if helmet_detection is not None:
                rider_detected = bool(helmet_detection.get("rider_detected"))
                rider_bbox = helmet_detection.get("rider_bbox")
                rider_conf = helmet_detection.get("rider_conf")
                helmet_status = helmet_detection.get("helmet_status")
                helmet_conf = helmet_detection.get("helmet_conf")
                helmet_bbox = helmet_detection.get("helmet_bbox")
                helmet_label = helmet_detection.get("helmet_label")
                helmet_model = helmet_detection.get("helmet_model")

            speed_est = speed_estimator.update(
                frame_index // sample_n,
                detection.bottom_center if detection else None,
                detection.bbox if detection else None,
            )
            trajectory_est = trajectory_analyzer.update(detection.bottom_center if detection else None, frame_width)

            record = FrameRecord(
                video_id=video_path.stem,
                timestamp_ms=timestamp_ms,
                track_id=detection.track_id if detection else None,
                vehicle_bbox=detection.bbox if detection else None,
                vehicle_conf=round(detection.confidence, 4) if detection else None,
                vehicle_class_id=vehicle_class_id,
                vehicle_class=vehicle_class,
                vehicle_type=vehicle_type,
                vehicle_type_conf=round(vehicle_type_conf, 4) if vehicle_type_conf is not None else None,
                vehicle_type_label=vehicle_type_label,
                vehicle_type_raw_label=vehicle_type_raw_label,
                vehicle_type_model=vehicle_type_model,
                vehicle_detections=vehicle_detection_records,
                rider_detected=rider_detected,
                rider_bbox=[round(float(value), 3) for value in rider_bbox] if rider_bbox else None,
                rider_conf=round(float(rider_conf), 4) if rider_conf is not None else None,
                helmet_status=helmet_status,
                helmet_conf=round(float(helmet_conf), 4) if helmet_conf is not None else None,
                helmet_bbox=[round(float(value), 3) for value in helmet_bbox] if helmet_bbox else None,
                helmet_label=helmet_label,
                helmet_model=helmet_model,
                approach_state=approach_state,
                centroid=[round(value, 3) for value in detection.centroid] if detection else None,
                bottom_center=[round(value, 3) for value in detection.bottom_center] if detection else None,
                bbox_area=round(detection.bbox_area, 5) if detection else None,
                plate_bbox=[round(value, 3) for value in plate_bbox] if plate_bbox else None,
                plate_text=plate_text,
                plate_conf=round(plate_conf, 4) if plate_conf is not None else None,
                plate_readability=round(plate_readability, 4) if plate_readability is not None else None,
                face_bbox=[round(value, 3) for value in face_bbox] if face_bbox else None,
                face_conf=round(face_conf, 4) if face_conf is not None else None,
                head_pose_yaw_pitch_roll=head_pose,
                eye_open_proxy=eye_proxy,
                mouth_open_proxy=mouth_proxy,
                face_visibility_score=visibility,
                phone_prob=round(phone_prob, 4) if phone_prob is not None else None,
                cigarette_prob=round(cigarette_prob, 4) if cigarette_prob is not None else None,
                fatigue_score=round(fatigue_score, 4) if fatigue_score is not None else None,
                distraction_score=round(distraction_score, 4) if distraction_score is not None else None,
                speed_est_kmh=speed_est.speed_kmh,
                speed_conf=speed_est.confidence,
                trajectory_risk_score=trajectory_est.score,
                event_flags=[],
            )
            record.event_flags = self._event_flags(record, trajectory_est.anomaly)
            processed_frames.append(record)

            if debug_dir is not None and (detection is not None or plate_bbox is not None):
                debug_frame = frame.copy()
                if detection is not None:
                    x1, y1, x2, y2 = [int(v) for v in detection.bbox]
                    cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(debug_frame, f"{approach_state} id={detection.track_id}", (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                if plate_bbox is not None:
                    px1, py1, px2, py2 = [int(v) for v in plate_bbox]
                    cv2.rectangle(debug_frame, (px1, py1), (px2, py2), (255, 255, 0), 2)
                    cv2.putText(debug_frame, plate_text or "plate?", (px1, max(25, py1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                cv2.imwrite(str(debug_dir / f"{video_path.stem}_{timestamp_ms}.jpg"), debug_frame)

            frame_index += 1

        cap.release()
        self._stabilize_records(processed_frames, plate_votes)
        summary = self._build_summary(video_path.stem, processed_frames, plate_votes)
        payload = {
            "video_id": video_path.stem,
            "frames": [record.to_dict() for record in processed_frames],
            "summary": summary.to_dict(),
        }
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        return payload
