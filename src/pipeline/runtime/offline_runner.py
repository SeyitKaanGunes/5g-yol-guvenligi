"""Offline video runner."""

from __future__ import annotations

import statistics
import time
import uuid
from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import re

import cv2
import numpy as np

from pipeline.config import load_yaml
from pipeline.exceptions import ModelArtifactError
from pipeline.env import load_project_env
from pipeline.runtime.cabin_objects import build_cabin_exclusion_regions
from pipeline.runtime.cabin_objects import filter_cabin_object_detections
from pipeline.runtime.components import (
    BehaviorModel,
    BehaviorResult,
    DetectorModel,
    FaceAnchorModel,
    FaceOrientationResult,
    FaceAnchorResult,
    ObjectDetectionResult,
    PaddleOCROnnxModel,
    PhoneDetectorModel,
    PlateDetectorModel,
    OCRResult,
    RoboflowSmokingDetectorModel,
    SixDRepNetFaceOrientationModel,
    YoloWorldCabinObjectModel,
)
from pipeline.runtime.face_orientation import classify_face_orientation, median_orientation
from pipeline.runtime.qod import QodScorer
from pipeline.runtime.tracker import Track, TrackManager
from pipeline.runtime.cigarette_debug import make_mouth_roi
from pipeline.schemas import BoundingBox
from pipeline.schemas import EventRecord, EvidenceRecord, SupportingObjectRecord
from pipeline.utils.hashing import sha256_frame
from pipeline.utils.jsonl import write_jsonl

QOD_REASON_PRIORITY = {
    "phone_call:borderline_behavior": 0,
    "smoking:borderline_behavior": 1,
    "ocr_instability": 2,
    "small_plate": 3,
    "low_plate_conf": 4,
    "high_blur": 5,
}


@dataclass(slots=True)
class DriverAnchorState:
    face_bbox: BoundingBox | None = None
    face_confidence: float | None = None
    driver_roi_bbox: BoundingBox | None = None
    missing_frames: int = 0


class OfflinePipeline:
    def __init__(
        self,
        vehicle_detector,  # noqa: ANN001
        plate_detector,  # noqa: ANN001
        face_anchor_model,  # noqa: ANN001
        phone_detector,  # noqa: ANN001
        smoking_detector,  # noqa: ANN001
        cabin_object_detector,  # noqa: ANN001
        behavior_model,  # noqa: ANN001
        ocr_model,  # noqa: ANN001
        qod_scorer: QodScorer,
        model_version: str,
        face_orientation_model=None,  # noqa: ANN001
        sample_every_n_frames: int = 3,
        max_analyzed_tracks_per_frame: int = 3,
        ocr_stride: int = 2,
        low_quality_width: int = 1280,
        low_quality_height: int = 720,
        high_quality_width: int = 1920,
        high_quality_height: int = 1080,
        draw_driver_roi: bool = True,
        draw_debug_inset: bool = True,
        debug_enabled: bool = True,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
        max_candidates_per_frame: int = 5,
        min_vehicle_area_ratio: float = 0.004,
        motion_window_frames: int = 8,
        activation_displacement_px: float = 12.0,
        activation_velocity_px: float = 5.0,
        stationary_displacement_px: float = 4.0,
        warmup_hits: int = 1,
        lost_ttl_frames: int = 8,
        active_hold_stationary_frames: int = 10,
        tracker_weights: dict[str, float] | None = None,
        anchor_hold_frames: int = 1,
        face_search_top_offset_ratio: float = 0.02,
        face_search_height_ratio: float = 0.56,
        face_search_side_margin_ratio: float = 0.04,
        min_face_area_ratio: float = 0.0012,
        max_face_center_y_ratio: float = 0.62,
        anchor_exit_edge_margin_ratio: float = 0.03,
        anchor_exit_previous_iou_min: float = 0.10,
        min_single_face_right_ratio: float = 0.54,
        previous_face_keep_iou_min: float = 0.18,
        max_face_jump_x_ratio: float = 0.18,
        max_face_jump_y_ratio: float = 0.16,
        face_right_bias_weight: float = 0.50,
        face_previous_iou_weight: float = 0.32,
        face_size_weight: float = 0.10,
        face_upper_weight: float = 0.08,
        driver_roi_width_multiplier: float = 2.2,
        driver_roi_height_multiplier: float = 2.8,
        driver_roi_vertical_shift: float = 0.20,
        phone_required_hits: int = 2,
        phone_window_frames: int = 3,
        phone_confidence_threshold: float = 0.35,
        phone_behavior_threshold: float = 0.55,
        cabin_disabled_labels: set[str] | None = None,
        cabin_exclusion_iou_threshold: float = 0.15,
        cabin_min_stable_frames: int = 1,
        cabin_max_box_area_ratio: float | None = None,
        cabin_max_box_width_ratio: float | None = None,
        cabin_max_box_height_ratio: float | None = None,
        face_orientation_yaw_front_threshold: float = 30.0,
        face_orientation_yaw_center_bias: float = 0.0,
        face_orientation_yaw_right_extra_threshold: float = 0.0,
        face_orientation_smoothing_frames: int = 2,
        weaving_window_frames: int = 12,
        weaving_direction_changes: int = 3,
        weaving_amplitude_ratio: float = 0.08,
        weaving_net_movement_ratio: float = 0.10,
        weaving_max_width_jitter: float = 0.25,
        weaving_lateral_approach_ratio: float = 0.45,
        weaving_width_growth_ratio: float = 0.75,
        weaving_velocity_sign_changes: int = 0,
        ocr_consensus_window_frames: int = 7,
        behavior_clip_length: int = 8,
        min_vehicle_visible_ratio: float = 0.85,
    ) -> None:
        self.vehicle_detector = vehicle_detector
        self.plate_detector = plate_detector
        self.face_anchor_model = face_anchor_model
        self.phone_detector = phone_detector
        self.smoking_detector = smoking_detector
        self.cabin_object_detector = cabin_object_detector
        self.face_orientation_model = face_orientation_model
        self.behavior_model = behavior_model
        self.ocr_model = ocr_model
        self.qod_scorer = qod_scorer
        self.model_version = model_version
        self.sample_every_n_frames = sample_every_n_frames
        self.max_analyzed_tracks_per_frame = max_analyzed_tracks_per_frame
        self.ocr_stride = ocr_stride
        self.low_quality_width = low_quality_width
        self.low_quality_height = low_quality_height
        self.high_quality_width = high_quality_width
        self.high_quality_height = high_quality_height
        self.draw_driver_roi = draw_driver_roi
        self.draw_debug_inset = draw_debug_inset
        self.debug_enabled = debug_enabled
        self.tracker = TrackManager(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            match_thresh=match_thresh,
            track_buffer=track_buffer,
            max_candidates_per_frame=max_candidates_per_frame,
            min_vehicle_area_ratio=min_vehicle_area_ratio,
            motion_window_frames=motion_window_frames,
            activation_displacement_px=activation_displacement_px,
            activation_velocity_px=activation_velocity_px,
            stationary_displacement_px=stationary_displacement_px,
            warmup_hits=warmup_hits,
            lost_ttl_frames=lost_ttl_frames,
            active_hold_stationary_frames=active_hold_stationary_frames,
            weights=tracker_weights,
        )
        self.anchor_hold_frames = anchor_hold_frames
        self.face_search_top_offset_ratio = face_search_top_offset_ratio
        self.face_search_height_ratio = face_search_height_ratio
        self.face_search_side_margin_ratio = face_search_side_margin_ratio
        self.min_face_area_ratio = min_face_area_ratio
        self.max_face_center_y_ratio = max_face_center_y_ratio
        self.anchor_exit_edge_margin_ratio = anchor_exit_edge_margin_ratio
        self.anchor_exit_previous_iou_min = anchor_exit_previous_iou_min
        self.min_single_face_right_ratio = min_single_face_right_ratio
        self.previous_face_keep_iou_min = previous_face_keep_iou_min
        self.max_face_jump_x_ratio = max_face_jump_x_ratio
        self.max_face_jump_y_ratio = max_face_jump_y_ratio
        self.face_right_bias_weight = face_right_bias_weight
        self.face_previous_iou_weight = face_previous_iou_weight
        self.face_size_weight = face_size_weight
        self.face_upper_weight = face_upper_weight
        self.driver_roi_width_multiplier = driver_roi_width_multiplier
        self.driver_roi_height_multiplier = driver_roi_height_multiplier
        self.driver_roi_vertical_shift = driver_roi_vertical_shift
        self.phone_required_hits = phone_required_hits
        self.phone_window_frames = phone_window_frames
        self.phone_confidence_threshold = phone_confidence_threshold
        self.phone_behavior_threshold = phone_behavior_threshold
        self.cabin_disabled_labels = cabin_disabled_labels or set()
        self.cabin_exclusion_iou_threshold = cabin_exclusion_iou_threshold
        self.cabin_min_stable_frames = cabin_min_stable_frames
        self.cabin_max_box_area_ratio = cabin_max_box_area_ratio
        self.cabin_max_box_width_ratio = cabin_max_box_width_ratio
        self.cabin_max_box_height_ratio = cabin_max_box_height_ratio
        self.face_orientation_yaw_front_threshold = face_orientation_yaw_front_threshold
        self.face_orientation_yaw_center_bias = face_orientation_yaw_center_bias
        self.face_orientation_yaw_right_extra_threshold = face_orientation_yaw_right_extra_threshold
        self.face_orientation_smoothing_frames = max(1, int(face_orientation_smoothing_frames))
        self.weaving_window_frames = weaving_window_frames
        self.weaving_direction_changes = weaving_direction_changes
        self.weaving_amplitude_ratio = weaving_amplitude_ratio
        self.weaving_net_movement_ratio = weaving_net_movement_ratio
        self.weaving_max_width_jitter = weaving_max_width_jitter
        self.weaving_lateral_approach_ratio = weaving_lateral_approach_ratio
        self.weaving_width_growth_ratio = weaving_width_growth_ratio
        self.weaving_velocity_sign_changes = weaving_velocity_sign_changes
        self.ocr_consensus_window_frames = ocr_consensus_window_frames
        self.behavior_clip_length = behavior_clip_length
        self.min_vehicle_visible_ratio = min_vehicle_visible_ratio
        self.phone_history: dict[str, deque[bool]] = {}
        self.cabin_label_streaks: dict[tuple[str, str], int] = {}
        self.face_orientation_history: dict[str, deque] = {}
        self.ocr_history: dict[str, deque[OCRResult]] = {}
        self.anchor_state: dict[str, DriverAnchorState] = {}
        self.weaving_history: dict[str, deque[tuple[float, float, float]]] = {}
        self.behavior_frame_history: dict[str, deque[np.ndarray]] = {}
        self.track_sample_counts: dict[str, int] = {}
        self.annotated_frames: list[np.ndarray] = []
        self.plate_regex = re.compile(r"^[0-9]{2}[A-Z]{1,3}[0-9]{2,4}$")

    def _downscale(self, frame, width: int, height: int):  # noqa: ANN001
        return cv2.resize(frame, (width, height))

    def _blur_variance(self, frame) -> float:  # noqa: ANN001
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _iou(self, first: BoundingBox | None, second: BoundingBox | None) -> float:
        if first is None or second is None:
            return 0.0
        x_left = max(first.x_min, second.x_min)
        y_top = max(first.y_min, second.y_min)
        x_right = min(first.x_max, second.x_max)
        y_bottom = min(first.y_max, second.y_max)
        if x_right <= x_left or y_bottom <= y_top:
            return 0.0
        intersection = (x_right - x_left) * (y_bottom - y_top)
        union = first.area + second.area - intersection
        return float(intersection / union) if union else 0.0

    def _crop_with_bbox(
        self,
        frame: np.ndarray,
        bbox: BoundingBox | None,
        fallback_to_full_frame: bool = True,
    ) -> np.ndarray:
        if bbox is None:
            return frame if fallback_to_full_frame else frame[0:0, 0:0]
        crop = frame[bbox.y_min:bbox.y_max, bbox.x_min:bbox.x_max]
        if crop.size == 0:
            return frame if fallback_to_full_frame else frame[0:0, 0:0]
        return crop

    def _scale_bbox(self, bbox: BoundingBox | None, source_frame: np.ndarray, target_frame: np.ndarray) -> BoundingBox | None:
        if bbox is None:
            return None
        scale_x = target_frame.shape[1] / float(source_frame.shape[1])
        scale_y = target_frame.shape[0] / float(source_frame.shape[0])
        return BoundingBox(
            x_min=max(0, int(bbox.x_min * scale_x)),
            y_min=max(0, int(bbox.y_min * scale_y)),
            x_max=max(1, int(bbox.x_max * scale_x)),
            y_max=max(1, int(bbox.y_max * scale_y)),
        )

    def _scale_track(self, track: Track, source_frame: np.ndarray, target_frame: np.ndarray) -> Track:
        scaled_bbox = self._scale_bbox(track.bbox, source_frame, target_frame)
        if scaled_bbox is None:
            msg = f"Track bbox scale edilemedi: {track.track_id}"
            raise ValueError(msg)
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

    def _vehicle_near_edge(
        self,
        vehicle_bbox: BoundingBox,
        frame_shape: tuple[int, int, int] | tuple[int, int],
    ) -> bool:
        margin_x = max(8, int(int(frame_shape[1]) * self.anchor_exit_edge_margin_ratio))
        margin_y = max(8, int(int(frame_shape[0]) * self.anchor_exit_edge_margin_ratio))
        return (
            vehicle_bbox.x_min <= margin_x
            or vehicle_bbox.y_min <= margin_y
            or vehicle_bbox.x_max >= int(frame_shape[1]) - margin_x
            or vehicle_bbox.y_max >= int(frame_shape[0]) - margin_y
        )

    def _vehicle_visible_ratio(
        self,
        vehicle_bbox: BoundingBox,
        frame_shape: tuple[int, int, int] | tuple[int, int],
    ) -> float:
        width = max(1, vehicle_bbox.x_max - vehicle_bbox.x_min)
        height = max(1, vehicle_bbox.y_max - vehicle_bbox.y_min)
        intended_area = width * height
        clipped = BoundingBox(
            x_min=max(0, vehicle_bbox.x_min),
            y_min=max(0, vehicle_bbox.y_min),
            x_max=min(int(frame_shape[1]), vehicle_bbox.x_max),
            y_max=min(int(frame_shape[0]), vehicle_bbox.y_max),
        )
        return clipped.area / float(intended_area)

    def _face_allowed(
        self,
        face_bbox: BoundingBox,
        vehicle_bbox: BoundingBox,
    ) -> bool:
        if (
            face_bbox.x_min < vehicle_bbox.x_min
            or face_bbox.y_min < vehicle_bbox.y_min
            or face_bbox.x_max > vehicle_bbox.x_max
            or face_bbox.y_max > vehicle_bbox.y_max
        ):
            return False
        vehicle_height = max(1.0, float(vehicle_bbox.y_max - vehicle_bbox.y_min))
        vehicle_area = max(1.0, float(vehicle_bbox.area))
        face_center_y = (face_bbox.y_min + face_bbox.y_max) / 2.0
        y_ratio = (face_center_y - vehicle_bbox.y_min) / vehicle_height
        face_area_ratio = face_bbox.area / vehicle_area
        return y_ratio <= self.max_face_center_y_ratio and face_area_ratio >= self.min_face_area_ratio

    def _face_search_roi_bbox(
        self,
        vehicle_bbox: BoundingBox,
        frame_shape: tuple[int, int, int] | tuple[int, int],
    ) -> BoundingBox:
        vehicle_width = max(1, vehicle_bbox.x_max - vehicle_bbox.x_min)
        vehicle_height = max(1, vehicle_bbox.y_max - vehicle_bbox.y_min)
        side_margin = int(vehicle_width * self.face_search_side_margin_ratio)
        top_offset = int(vehicle_height * self.face_search_top_offset_ratio)
        search_height = max(24, int(vehicle_height * self.face_search_height_ratio))
        x_min = max(0, vehicle_bbox.x_min + side_margin)
        x_max = min(int(frame_shape[1]), vehicle_bbox.x_max - side_margin)
        y_min = max(0, vehicle_bbox.y_min + top_offset)
        y_max = min(int(frame_shape[0]), y_min + search_height)
        if x_max <= x_min:
            x_min = max(0, vehicle_bbox.x_min)
            x_max = min(int(frame_shape[1]), vehicle_bbox.x_max)
        if y_max <= y_min:
            y_min = max(0, vehicle_bbox.y_min)
            y_max = min(int(frame_shape[0]), vehicle_bbox.y_max)
        return BoundingBox(
            x_min=x_min,
            y_min=y_min,
            x_max=max(x_min + 1, x_max),
            y_max=max(y_min + 1, y_max),
        )

    def _face_selection_score(
        self,
        face_bbox: BoundingBox,
        vehicle_bbox: BoundingBox,
        previous_face_bbox: BoundingBox | None,
    ) -> tuple[float, float, float]:
        vehicle_width = max(1.0, float(vehicle_bbox.x_max - vehicle_bbox.x_min))
        vehicle_height = max(1.0, float(vehicle_bbox.y_max - vehicle_bbox.y_min))
        vehicle_area = max(1.0, float(vehicle_bbox.area))
        face_center_x = (face_bbox.x_min + face_bbox.x_max) / 2.0
        face_center_y = (face_bbox.y_min + face_bbox.y_max) / 2.0
        right_ratio = (face_center_x - vehicle_bbox.x_min) / vehicle_width
        upper_position = 1.0 - ((face_center_y - vehicle_bbox.y_min) / vehicle_height)
        face_size = min(1.0, face_bbox.area / (vehicle_area * 0.08))
        previous_iou = self._iou(face_bbox, previous_face_bbox)
        score = (
            self.face_right_bias_weight * max(0.0, right_ratio)
            + self.face_previous_iou_weight * max(0.0, previous_iou)
            + self.face_size_weight * max(0.0, face_size)
            + self.face_upper_weight * max(0.0, upper_position)
        )
        return score, right_ratio, previous_iou

    def _face_jump_allowed(
        self,
        face_bbox: BoundingBox,
        vehicle_bbox: BoundingBox,
        previous_face_bbox: BoundingBox | None,
    ) -> bool:
        if previous_face_bbox is None:
            return True
        vehicle_width = max(1.0, float(vehicle_bbox.x_max - vehicle_bbox.x_min))
        vehicle_height = max(1.0, float(vehicle_bbox.y_max - vehicle_bbox.y_min))
        face_center_x = (face_bbox.x_min + face_bbox.x_max) / 2.0
        face_center_y = (face_bbox.y_min + face_bbox.y_max) / 2.0
        previous_center_x = (previous_face_bbox.x_min + previous_face_bbox.x_max) / 2.0
        previous_center_y = (previous_face_bbox.y_min + previous_face_bbox.y_max) / 2.0
        x_ratio = abs(face_center_x - previous_center_x) / vehicle_width
        y_ratio = abs(face_center_y - previous_center_y) / vehicle_height
        return x_ratio <= self.max_face_jump_x_ratio and y_ratio <= self.max_face_jump_y_ratio

    def _select_driver_face(
        self,
        faces: list[FaceAnchorResult],
        vehicle_bbox: BoundingBox,
        previous_face_bbox: BoundingBox | None,
        vehicle_near_edge: bool,
    ) -> tuple[BoundingBox | None, list[str]]:
        tags: list[str] = []
        valid_faces: list[BoundingBox] = []
        rejected_low_position = False
        for face in faces:
            if not self._face_allowed(face.bbox, vehicle_bbox):
                rejected_low_position = True
                continue
            if vehicle_near_edge and previous_face_bbox is not None and self._iou(face.bbox, previous_face_bbox) < self.anchor_exit_previous_iou_min:
                continue
            valid_faces.append(face.bbox)
        if rejected_low_position:
            tags.append("driver_face_rejected_low_position")
        if not valid_faces:
            return None, tags
        stable_faces = [
            bbox for bbox in valid_faces if self._face_jump_allowed(bbox, vehicle_bbox, previous_face_bbox)
        ]
        if previous_face_bbox is not None and stable_faces:
            if len(stable_faces) != len(valid_faces):
                tags.append("driver_face_rejected_large_jump")
            valid_faces = stable_faces
        if len(valid_faces) == 1:
            score, right_ratio, previous_iou = self._face_selection_score(valid_faces[0], vehicle_bbox, previous_face_bbox)
            if previous_iou >= self.previous_face_keep_iou_min or right_ratio >= self.min_single_face_right_ratio:
                tags.append("driver_face_selected_single")
                return valid_faces[0], tags
            tags.append("driver_face_rejected_wrong_side")
            return None, tags
        selected = max(valid_faces, key=lambda bbox: self._face_selection_score(bbox, vehicle_bbox, previous_face_bbox)[0])
        tags.append("driver_face_selected_rightmost")
        return selected, tags

    def _driver_roi_from_face(
        self,
        face_bbox: BoundingBox,
        frame_shape: tuple[int, int, int] | tuple[int, int],
        vehicle_bbox: BoundingBox,
    ) -> BoundingBox:
        face_width = face_bbox.x_max - face_bbox.x_min
        face_height = face_bbox.y_max - face_bbox.y_min
        center_x = (face_bbox.x_min + face_bbox.x_max) / 2.0
        center_y = (face_bbox.y_min + face_bbox.y_max) / 2.0 + (face_height * self.driver_roi_vertical_shift)
        roi_width = max(24, int(face_width * self.driver_roi_width_multiplier))
        roi_height = max(24, int(face_height * self.driver_roi_height_multiplier))
        x_min = max(vehicle_bbox.x_min, int(center_x - (roi_width / 2.0)))
        y_min = max(vehicle_bbox.y_min, int(center_y - (roi_height / 2.0)))
        x_max = min(min(int(frame_shape[1]), vehicle_bbox.x_max), x_min + roi_width)
        y_max = min(min(int(frame_shape[0]), vehicle_bbox.y_max), y_min + roi_height)
        return BoundingBox(
            x_min=x_min,
            y_min=y_min,
            x_max=max(x_min + 1, x_max),
            y_max=max(y_min + 1, y_max),
        )

    def _clear_anchor_dependent_state(self, track_id: str) -> None:
        behavior_buffer = self.behavior_frame_history.get(track_id)
        if behavior_buffer is not None:
            behavior_buffer.clear()
        phone_history = self.phone_history.get(track_id)
        if phone_history is not None:
            phone_history.clear()
        self.face_orientation_history.pop(track_id, None)

    def _resolve_driver_anchor(
        self,
        track_id: str,
        frame: np.ndarray,
        vehicle_bbox: BoundingBox,
    ) -> tuple[BoundingBox | None, BoundingBox | None, float | None, list[str], float]:
        state = self.anchor_state.setdefault(track_id, DriverAnchorState())
        previous_face_bbox = state.face_bbox
        vehicle_near_edge = self._vehicle_near_edge(vehicle_bbox, frame.shape)
        visible_ratio = self._vehicle_visible_ratio(vehicle_bbox, frame.shape)
        face_search_bbox = self._face_search_roi_bbox(vehicle_bbox, frame.shape)
        face_candidates = self.face_anchor_model.detect_roi(frame, face_search_bbox)
        selected_face_bbox, tags = self._select_driver_face(
            face_candidates,
            vehicle_bbox,
            previous_face_bbox,
            vehicle_near_edge,
        )
        selected_face_confidence = None
        if selected_face_bbox is not None:
            for candidate in face_candidates:
                if candidate.bbox == selected_face_bbox:
                    selected_face_confidence = candidate.confidence
                    break
        if selected_face_bbox is not None:
            state.face_bbox = selected_face_bbox
            state.face_confidence = selected_face_confidence
            state.missing_frames = 0
            driver_roi_bbox = self._driver_roi_from_face(selected_face_bbox, frame.shape, vehicle_bbox)
            state.driver_roi_bbox = driver_roi_bbox
            return driver_roi_bbox, selected_face_bbox, selected_face_confidence, tags, visible_ratio
        if (
            state.face_bbox is not None
            and state.driver_roi_bbox is not None
            and state.missing_frames < self.anchor_hold_frames
            and not vehicle_near_edge
            and visible_ratio >= self.min_vehicle_visible_ratio
        ):
            state.missing_frames += 1
            return state.driver_roi_bbox, state.face_bbox, state.face_confidence, ["driver_face_selected_single"], visible_ratio
        state.face_bbox = None
        state.face_confidence = None
        state.driver_roi_bbox = None
        state.missing_frames = self.anchor_hold_frames
        if visible_ratio < self.min_vehicle_visible_ratio or vehicle_near_edge:
            tags.append("driver_face_dropped_low_visibility")
        tags.append("driver_face_missing")
        return None, None, None, tags, visible_ratio

    def _update_phone_evidence(
        self,
        track_id: str,
        phone_boxes: list[ObjectDetectionResult],
    ) -> tuple[bool, list[SupportingObjectRecord]]:
        history = self.phone_history.setdefault(track_id, deque(maxlen=self.phone_window_frames))
        current_phone = any(box.confidence >= self.phone_confidence_threshold for box in phone_boxes)
        history.append(current_phone)
        strong_phone = sum(1 for flag in history if flag) >= self.phone_required_hits
        records = [
            SupportingObjectRecord(label=box.label, confidence=box.confidence, bbox=box.bbox)
            for box in phone_boxes
        ]
        return strong_phone, records

    def _detect_cabin_supporting_objects(
        self,
        *,
        track_id: str,
        frame: np.ndarray,
        vehicle_bbox: BoundingBox | None,
        face_anchor_bbox: BoundingBox | None,
        driver_roi_bbox: BoundingBox | None,
        phone_search_roi: BoundingBox | None,
        mouth_roi: BoundingBox | None,
        phone_boxes: list[ObjectDetectionResult],
        cigarette_boxes: list[ObjectDetectionResult],
        seen_label_keys: set[tuple[str, str]],
    ) -> tuple[list[ObjectDetectionResult], list[SupportingObjectRecord]]:
        if vehicle_bbox is None:
            return [], []
        raw_boxes = self.cabin_object_detector.predict_roi(frame, vehicle_bbox)
        exclusion_regions = build_cabin_exclusion_regions(
            face_anchor_bbox=face_anchor_bbox,
            driver_roi_bbox=driver_roi_bbox,
            phone_search_roi=phone_search_roi,
            mouth_roi=mouth_roi,
            phone_boxes=phone_boxes,
            cigarette_boxes=cigarette_boxes,
        )
        filtered_boxes, _filter_stats = filter_cabin_object_detections(
            raw_boxes,
            exclusion_regions,
            exclusion_iou_threshold=self.cabin_exclusion_iou_threshold,
            vehicle_bbox=vehicle_bbox,
            disabled_labels=self.cabin_disabled_labels,
            max_box_area_ratio=self.cabin_max_box_area_ratio,
            max_box_width_ratio=self.cabin_max_box_width_ratio,
            max_box_height_ratio=self.cabin_max_box_height_ratio,
        )
        stable_boxes: list[ObjectDetectionResult] = []
        present_labels = {box.label for box in filtered_boxes}
        for label in present_labels:
            streak_key = (track_id, label)
            self.cabin_label_streaks[streak_key] = self.cabin_label_streaks.get(streak_key, 0) + 1
            seen_label_keys.add(streak_key)
        for box in filtered_boxes:
            if self.cabin_label_streaks.get((track_id, box.label), 0) >= self.cabin_min_stable_frames:
                stable_boxes.append(box)
        records = [
            SupportingObjectRecord(label=box.label, confidence=box.confidence, bbox=box.bbox)
            for box in stable_boxes
        ]
        return stable_boxes, records

    def _phone_evidence_recent(self, track_id: str) -> bool:
        history = self.phone_history.get(track_id)
        return bool(history) and any(history)

    def _predict_face_orientation(
        self,
        *,
        track_id: str,
        frame: np.ndarray,
        face_anchor_bbox: BoundingBox | None,
        vehicle_bbox: BoundingBox | None,
    ) -> tuple[str | None, FaceOrientationResult | None]:
        if self.face_orientation_model is None or face_anchor_bbox is None or vehicle_bbox is None:
            self.face_orientation_history.pop(track_id, None)
            return None, None
        orientation = self.face_orientation_model.predict_face(
            frame,
            face_anchor_bbox,
            region_bbox=vehicle_bbox,
        )
        if orientation is None:
            self.face_orientation_history.pop(track_id, None)
            return None, None
        history = self.face_orientation_history.setdefault(
            track_id,
            deque(maxlen=self.face_orientation_smoothing_frames),
        )
        history.append(orientation)
        smoothed_orientation = median_orientation(list(history))
        if smoothed_orientation is None:
            return None, None
        label = classify_face_orientation(
            smoothed_orientation,
            yaw_front_threshold_deg=self.face_orientation_yaw_front_threshold,
            yaw_center_bias_deg=self.face_orientation_yaw_center_bias,
            yaw_right_extra_threshold_deg=self.face_orientation_yaw_right_extra_threshold,
        )
        return label, smoothed_orientation

    def _phone_search_roi(
        self,
        driver_roi_bbox: BoundingBox | None,
        vehicle_bbox: BoundingBox,
        frame_shape: tuple[int, int, int] | tuple[int, int],
    ) -> BoundingBox | None:
        if driver_roi_bbox is None:
            return None
        roi_width = driver_roi_bbox.x_max - driver_roi_bbox.x_min
        roi_height = driver_roi_bbox.y_max - driver_roi_bbox.y_min
        center_x = (driver_roi_bbox.x_min + driver_roi_bbox.x_max) / 2.0
        center_y = (driver_roi_bbox.y_min + driver_roi_bbox.y_max) / 2.0 + (roi_height * 0.08)
        expanded_width = int(roi_width * 1.45)
        expanded_height = int(roi_height * 1.25)
        x_min = max(vehicle_bbox.x_min, int(center_x - (expanded_width / 2.0)))
        y_min = max(vehicle_bbox.y_min, int(center_y - (expanded_height / 2.0)))
        x_max = min(vehicle_bbox.x_max, x_min + expanded_width)
        y_max = min(vehicle_bbox.y_max, y_min + expanded_height)
        x_max = min(int(frame_shape[1]), x_max)
        y_max = min(int(frame_shape[0]), y_max)
        if x_max <= x_min or y_max <= y_min:
            return None
        return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)

    def _smoking_search_roi(
        self,
        face_bbox: BoundingBox | None,
        vehicle_bbox: BoundingBox,
        frame_shape: tuple[int, int, int] | tuple[int, int],
    ) -> BoundingBox | None:
        if face_bbox is None:
            return None
        return make_mouth_roi(face_bbox, region_bbox=vehicle_bbox, frame_shape=frame_shape)

    def _consensus_ocr(self, track_id: str, ocr_result: OCRResult) -> tuple[OCRResult, bool]:
        history = self.ocr_history.setdefault(track_id, deque(maxlen=self.ocr_consensus_window_frames))
        history.append(ocr_result)
        valid_results = [result for result in history if result.text and self.plate_regex.fullmatch(result.text)]
        if not valid_results:
            had_text = any(result.text for result in history)
            return OCRResult(text=None, confidence=None, bbox=ocr_result.bbox), had_text
        grouped: dict[str, list[float]] = {}
        for result in valid_results:
            if result.text is None:
                continue
            grouped.setdefault(result.text, []).append(result.confidence or 0.0)
        unstable = len(grouped) > 1
        best_text = max(grouped.items(), key=lambda item: (len(item[1]), statistics.fmean(item[1])))[0]
        best_confidence = float(statistics.fmean(grouped[best_text]))
        return OCRResult(text=best_text, confidence=best_confidence, bbox=ocr_result.bbox), unstable

    def _unsafe_weaving(
        self,
        track_id: str,
        track: Track,
        frame_width: int,
    ) -> tuple[bool, float]:
        history = self.weaving_history.setdefault(track_id, deque(maxlen=self.weaving_window_frames))
        bbox_width = float(track.bbox.x_max - track.bbox.x_min)
        bbox_height = float(track.bbox.y_max - track.bbox.y_min)
        history.append((track.center_x, bbox_width, bbox_height))
        if len(history) < max(6, self.weaving_window_frames // 2):
            return False, 0.0
        centers = [item[0] for item in history]
        widths = [item[1] for item in history]
        sample_axis = np.arange(len(centers), dtype=np.float32)
        trend_coefficients = np.polyfit(sample_axis, np.array(centers, dtype=np.float32), 1)
        trend = np.polyval(trend_coefficients, sample_axis)
        residuals = [float(center - trend[index]) for index, center in enumerate(centers)]
        residual_smoothed: list[float] = []
        for index in range(len(residuals)):
            window = residuals[max(0, index - 1):min(len(residuals), index + 2)]
            residual_smoothed.append(float(statistics.median(window)))
        deltas = [
            residual_smoothed[index + 1] - residual_smoothed[index]
            for index in range(len(residual_smoothed) - 1)
        ]
        direction_changes = 0
        last_sign = 0
        for delta in deltas:
            sign = 1 if delta > 0.8 else -1 if delta < -0.8 else 0
            if sign == 0:
                continue
            if last_sign != 0 and sign != last_sign:
                direction_changes += 1
            last_sign = sign
        amplitude_ratio = (max(residual_smoothed) - min(residual_smoothed)) / max(1.0, float(frame_width))
        net_movement_ratio = abs(residual_smoothed[-1] - residual_smoothed[0]) / max(1.0, float(frame_width))
        raw_net_movement_ratio = abs(centers[-1] - centers[0]) / max(1.0, float(frame_width))
        width_mean = statistics.fmean(widths)
        width_changes = [widths[index + 1] - widths[index] for index in range(len(widths) - 1)]
        width_change_median = statistics.median(width_changes) if width_changes else 0.0
        width_jitter = (
            statistics.median(abs(change - width_change_median) for change in width_changes) / max(1.0, width_mean)
            if width_changes
            else 0.0
        )
        oscillation_triggered = (
            direction_changes >= self.weaving_direction_changes
            and amplitude_ratio >= self.weaving_amplitude_ratio
            and net_movement_ratio >= self.weaving_net_movement_ratio
            and width_jitter < self.weaving_max_width_jitter
        )
        velocities = [centers[index + 1] - centers[index] for index in range(len(centers) - 1)]
        velocity_sign_changes = 0
        velocity_last_sign = 0
        for velocity in velocities:
            velocity_sign = 1 if velocity > 2.0 else -1 if velocity < -2.0 else 0
            if velocity_sign == 0:
                continue
            if velocity_last_sign != 0 and velocity_sign != velocity_last_sign:
                velocity_sign_changes += 1
            velocity_last_sign = velocity_sign
        width_growth_ratio = max(0.0, (widths[-1] - widths[0]) / max(1.0, widths[0]))
        lateral_approach_triggered = (
            raw_net_movement_ratio >= self.weaving_lateral_approach_ratio
            and width_growth_ratio >= self.weaving_width_growth_ratio
            and width_jitter < self.weaving_max_width_jitter
        )
        triggered = oscillation_triggered or lateral_approach_triggered
        confidence = min(
            1.0,
            (direction_changes / max(1.0, float(self.weaving_direction_changes + 1)))
            + amplitude_ratio
            + net_movement_ratio
            - (0.5 * width_jitter),
        )
        if lateral_approach_triggered:
            confidence = max(
                confidence,
                min(
                    1.0,
                    raw_net_movement_ratio
                    + (0.35 * width_growth_ratio)
                    + (velocity_sign_changes / max(1.0, float(self.weaving_velocity_sign_changes + 1)))
                    - (0.5 * width_jitter),
                ),
            )
        return triggered, max(0.0, confidence)

    def _final_behavior(
        self,
        base_behavior: BehaviorResult,
        *,
        weaving_triggered: bool,
        weaving_conf: float,
        strong_phone: bool,
        phone_evidence_recent: bool,
        smoking_detected: bool,
        smoking_conf: float,
    ) -> BehaviorResult:
        phone_candidate = base_behavior.label == "phone_call" and base_behavior.confidence >= self.phone_behavior_threshold
        if strong_phone or phone_candidate:
            return BehaviorResult(label="phone_call", confidence=max(base_behavior.confidence, 0.8))
        if smoking_detected:
            return BehaviorResult(label="smoking", confidence=max(smoking_conf, 0.55))
        if weaving_triggered and not phone_evidence_recent:
            return BehaviorResult(label="unsafe_weaving", confidence=max(weaving_conf, base_behavior.confidence))
        return BehaviorResult(label="normal", confidence=base_behavior.confidence if base_behavior.label == "normal" else 0.0)

    def _rank_active_tracks(self, active_tracks: list[Track]) -> list[Track]:
        return sorted(
            active_tracks,
            key=lambda track: (track.area_ratio, track.motion_score, track.vehicle_conf),
            reverse=True,
        )[: self.max_analyzed_tracks_per_frame]

    def _qod_priority(self, reason: str, behavior_label: str, behavior_conf: float) -> tuple[int, float]:
        if reason == "borderline_behavior":
            key = f"{behavior_label}:{reason}"
        else:
            key = reason
        return (QOD_REASON_PRIORITY.get(key, 99), -behavior_conf)

    def _build_explanation_tags(
        self,
        behavior_label: str,
        weaving_triggered: bool,
        qod_reason: str,
        driver_anchor_tags: list[str],
        face_orientation_label: str | None,
        direct_phone: bool,
        direct_cigarette: bool,
        inactive_present: bool,
    ) -> list[str]:
        tags = [f"behavior:{behavior_label}"]
        tags.extend(driver_anchor_tags)
        if face_orientation_label is not None:
            tags.append(f"face_dir:{face_orientation_label}")
            if face_orientation_label in {"sol", "sag"}:
                tags.append("driver_attention_off_center")
        if direct_phone:
            tags.append("direct_cell_phone")
        if direct_cigarette:
            tags.append("direct_cigarette")
        if weaving_triggered:
            tags.append("trajectory_weaving")
        if inactive_present:
            tags.append("inactive_background_vehicle")
        if qod_reason != "none":
            tags.append(f"qod:{qod_reason}")
        deduped: list[str] = []
        for tag in tags:
            if tag not in deduped:
                deduped.append(tag)
        return deduped

    def _draw_annotation(
        self,
        frame: np.ndarray,
        *,
        visible_tracks: list[Track],
        frame_events: dict[str, EventRecord],
        driver_roi_by_track: dict[str, BoundingBox],
        face_anchor_by_track: dict[str, BoundingBox],
        face_anchor_conf_by_track: dict[str, float],
        plate_conf_by_track: dict[str, float],
        supporting_objects_by_track: dict[str, list[ObjectDetectionResult]],
        explanation_tags_by_track: dict[str, list[str]],
        face_orientation_by_track: dict[str, tuple[str, FaceOrientationResult]] | None = None,
    ) -> np.ndarray:
        annotated = frame.copy()
        face_orientation_by_track = face_orientation_by_track or {}
        plate_color = (0, 165, 255)
        driver_roi_color = (255, 255, 0)
        face_color = (255, 0, 0)
        face_orientation_color = (0, 215, 255)
        support_colors = {
            "cell phone": (255, 0, 255),
            "cigarette": (0, 0, 255),
        }
        text_color = (255, 255, 255)
        label_font_scale = 0.72
        label_thickness = 2
        small_label_scale = 0.66
        state_colors = {
            "active_moving": (0, 255, 0),
            "inactive_stationary": (128, 128, 128),
            "candidate": (0, 215, 255),
        }
        for track in visible_tracks:
            color = state_colors.get(track.state, (255, 255, 255))
            cv2.rectangle(
                annotated,
                (track.bbox.x_min, track.bbox.y_min),
                (track.bbox.x_max, track.bbox.y_max),
                color,
                2,
            )
            event = frame_events.get(track.track_id)
            vehicle_text = f"id:{track.track_id} {track.state}"
            if event is not None:
                vehicle_text = f"{vehicle_text} {event.behavior_label}:{event.behavior_conf:.2f}"
            cv2.putText(
                annotated,
                vehicle_text,
                (track.bbox.x_min, max(20, track.bbox.y_min - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_font_scale,
                color,
                label_thickness,
                cv2.LINE_AA,
            )
            if event is not None and event.plate_bbox is not None:
                cv2.rectangle(
                    annotated,
                    (event.plate_bbox.x_min, event.plate_bbox.y_min),
                    (event.plate_bbox.x_max, event.plate_bbox.y_max),
                    plate_color,
                    2,
                )
                if event.plate_text:
                    cv2.putText(
                        annotated,
                        f"plate:{event.plate_text} p:{plate_conf_by_track.get(track.track_id, 0.0):.2f}",
                        (event.plate_bbox.x_min, max(20, event.plate_bbox.y_min - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        label_font_scale,
                        plate_color,
                        label_thickness,
                        cv2.LINE_AA,
                    )
                elif track.track_id in plate_conf_by_track:
                    cv2.putText(
                        annotated,
                        f"plate_conf:{plate_conf_by_track[track.track_id]:.2f}",
                        (event.plate_bbox.x_min, max(20, event.plate_bbox.y_min - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        label_font_scale,
                        plate_color,
                        label_thickness,
                        cv2.LINE_AA,
                    )
        for track_id, driver_roi_bbox in driver_roi_by_track.items():
            if not self.draw_driver_roi:
                continue
            cv2.rectangle(
                annotated,
                (driver_roi_bbox.x_min, driver_roi_bbox.y_min),
                (driver_roi_bbox.x_max, driver_roi_bbox.y_max),
                driver_roi_color,
                2,
            )
            cv2.putText(
                annotated,
                f"driver_roi:{track_id}",
                (driver_roi_bbox.x_min, min(frame.shape[0] - 10, driver_roi_bbox.y_max + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_font_scale,
                driver_roi_color,
                label_thickness,
                cv2.LINE_AA,
            )
        for track_id, face_anchor_bbox in face_anchor_by_track.items():
            cv2.rectangle(
                annotated,
                (face_anchor_bbox.x_min, face_anchor_bbox.y_min),
                (face_anchor_bbox.x_max, face_anchor_bbox.y_max),
                face_color,
                2,
            )
            cv2.putText(
                annotated,
                f"driver_face:{track_id}:{face_anchor_conf_by_track.get(track_id, 0.0):.2f}",
                (face_anchor_bbox.x_min, max(20, face_anchor_bbox.y_min - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                small_label_scale,
                face_color,
                label_thickness,
                cv2.LINE_AA,
            )
            if track_id in face_orientation_by_track:
                face_dir, orientation = face_orientation_by_track[track_id]
                cv2.putText(
                    annotated,
                    f"face_dir:{face_dir} yaw:{orientation.yaw:.1f}",
                    (face_anchor_bbox.x_min, max(42, face_anchor_bbox.y_min - 32)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    small_label_scale,
                    face_orientation_color,
                    label_thickness,
                    cv2.LINE_AA,
                )
        for track_id, objects in supporting_objects_by_track.items():
            for obj in objects:
                object_color = (0, 200, 255) if obj.label.startswith("cabin:") else support_colors.get(obj.label, (255, 0, 255))
                cv2.rectangle(
                    annotated,
                    (obj.bbox.x_min, obj.bbox.y_min),
                    (obj.bbox.x_max, obj.bbox.y_max),
                    object_color,
                    2,
                )
                cv2.putText(
                    annotated,
                    f"{track_id}:{obj.label}:{obj.confidence:.2f}",
                    (obj.bbox.x_min, max(20, obj.bbox.y_min - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    small_label_scale,
                    object_color,
                    label_thickness,
                    cv2.LINE_AA,
                )
        if explanation_tags_by_track:
            summary_tags = []
            for track_id, tags in explanation_tags_by_track.items():
                summary_tags.append(f"{track_id}:{','.join(tags[:2])}")
            cv2.putText(
                annotated,
                "xai:" + " | ".join(summary_tags[:3]),
                (20, annotated.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_font_scale,
                text_color,
                label_thickness,
                cv2.LINE_AA,
            )
        if self.draw_debug_inset and driver_roi_by_track:
            inset_track_id = next(iter(driver_roi_by_track))
            driver_roi_bbox = driver_roi_by_track[inset_track_id]
            inset = frame[driver_roi_bbox.y_min:driver_roi_bbox.y_max, driver_roi_bbox.x_min:driver_roi_bbox.x_max].copy()
            if inset.size != 0:
                inset_height = min(180, max(60, inset.shape[0] * 2))
                inset_width = min(280, max(80, int(inset.shape[1] * (inset_height / inset.shape[0]))))
                resized = cv2.resize(inset, (inset_width, inset_height))
                inset_x = max(10, annotated.shape[1] - inset_width - 10)
                inset_y = 10
                annotated[inset_y:inset_y + inset_height, inset_x:inset_x + inset_width] = resized
                cv2.rectangle(
                    annotated,
                    (inset_x, inset_y),
                    (inset_x + inset_width, inset_y + inset_height),
                    driver_roi_color,
                    2,
                )
                cv2.putText(
                    annotated,
                    f"driver zoom:{inset_track_id}",
                    (inset_x, inset_y + inset_height + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    driver_roi_color,
                    2,
                    cv2.LINE_AA,
                )
        return annotated

    def process_video(self, input_path: Path) -> tuple[list[EventRecord], list[EvidenceRecord]]:
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            msg = f"Video acilamadi: {input_path}"
            raise ModelArtifactError(msg)

        events: list[EventRecord] = []
        evidence_records: list[EvidenceRecord] = []
        frame_index = 0
        runtime_ts = int(time.time() * 1000)

        while True:
            has_frame, frame = capture.read()
            if not has_frame:
                break
            frame_index += 1
            if frame_index % self.sample_every_n_frames != 0:
                continue

            source_frame = frame.copy()
            low_frame = self._downscale(frame, self.low_quality_width, self.low_quality_height)
            blur_variance = self._blur_variance(low_frame)
            detections = self.vehicle_detector.predict(low_frame)
            selection = self.tracker.update(detections, low_frame.shape)
            analyses: list[dict[str, object]] = []
            analyzed_track_ids: set[str] = set()
            seen_cabin_label_keys: set[tuple[str, str]] = set()
            for track in self._rank_active_tracks(selection.active_tracks):
                analyzed_track_ids.add(track.track_id)
                track_id = track.track_id
                self.track_sample_counts[track_id] = self.track_sample_counts.get(track_id, 0) + 1
                driver_roi_bbox, face_anchor_bbox, face_anchor_conf, driver_anchor_tags, visible_ratio = self._resolve_driver_anchor(
                    track_id,
                    low_frame,
                    track.bbox,
                )
                source_vehicle_bbox = self._scale_bbox(track.bbox, low_frame, source_frame)
                source_driver_roi_bbox = self._scale_bbox(driver_roi_bbox, low_frame, source_frame)
                source_face_anchor_bbox = self._scale_bbox(face_anchor_bbox, low_frame, source_frame)
                anchor_valid = driver_roi_bbox is not None and visible_ratio >= self.min_vehicle_visible_ratio
                face_orientation_label, face_orientation_result = self._predict_face_orientation(
                    track_id=track_id,
                    frame=source_frame,
                    face_anchor_bbox=source_face_anchor_bbox if anchor_valid else None,
                    vehicle_bbox=source_vehicle_bbox if anchor_valid else None,
                )
                behavior_buffer = self.behavior_frame_history.setdefault(track_id, deque(maxlen=self.behavior_clip_length))
                if anchor_valid:
                    roi_crop = self._crop_with_bbox(source_frame, source_driver_roi_bbox, fallback_to_full_frame=False)
                    if roi_crop.size != 0:
                        behavior_buffer.append(roi_crop.copy())
                else:
                    self._clear_anchor_dependent_state(track_id)
                behavior_pre = (
                    self.behavior_model.predict(list(behavior_buffer))
                    if anchor_valid and len(behavior_buffer) >= self.behavior_clip_length
                    else BehaviorResult(label="normal", confidence=0.0)
                )
                phone_search_roi = (
                    self._phone_search_roi(source_driver_roi_bbox, source_vehicle_bbox, source_frame.shape)
                    if anchor_valid and source_driver_roi_bbox is not None and source_vehicle_bbox is not None
                    else None
                )
                phone_boxes_pre = self.phone_detector.predict_roi(source_frame, phone_search_roi) if phone_search_roi is not None else []
                smoking_search_roi = (
                    self._smoking_search_roi(source_face_anchor_bbox, source_vehicle_bbox, source_frame.shape)
                    if anchor_valid and source_face_anchor_bbox is not None and source_vehicle_bbox is not None
                    else None
                )
                smoking_boxes_pre = self.smoking_detector.predict_roi(source_frame, smoking_search_roi) if smoking_search_roi is not None else []
                smoking_supporting_pre = [
                    SupportingObjectRecord(label=box.label, confidence=box.confidence, bbox=box.bbox)
                    for box in smoking_boxes_pre
                ]
                cabin_boxes_pre, cabin_supporting_pre = self._detect_cabin_supporting_objects(
                    track_id=track_id,
                    frame=source_frame,
                    vehicle_bbox=source_vehicle_bbox,
                    face_anchor_bbox=source_face_anchor_bbox,
                    driver_roi_bbox=source_driver_roi_bbox,
                    phone_search_roi=phone_search_roi,
                    mouth_roi=smoking_search_roi,
                    phone_boxes=phone_boxes_pre,
                    cigarette_boxes=smoking_boxes_pre,
                    seen_label_keys=seen_cabin_label_keys,
                )
                smoking_detected_pre = bool(smoking_boxes_pre)
                smoking_conf_pre = max((box.confidence for box in smoking_boxes_pre), default=0.0)
                if anchor_valid:
                    strong_phone, phone_supporting_pre = self._update_phone_evidence(track_id, phone_boxes_pre)
                    phone_evidence_recent = self._phone_evidence_recent(track_id)
                else:
                    strong_phone = False
                    phone_supporting_pre = []
                    phone_evidence_recent = False
                plate_detection_pre = self.plate_detector.predict_vehicle(source_frame, source_vehicle_bbox) if source_vehicle_bbox is not None else None
                plate_bbox_pre = plate_detection_pre.bbox if plate_detection_pre is not None else None
                plate_conf_pre = plate_detection_pre.confidence if plate_detection_pre is not None else None
                should_run_ocr = (self.track_sample_counts[track_id] % max(1, self.ocr_stride)) == 0 or track_id not in self.ocr_history
                if should_run_ocr:
                    ocr_frame_pre = self.ocr_model.predict_plate(source_frame, plate_bbox_pre)
                elif self.ocr_history.get(track_id):
                    previous_ocr = self.ocr_history[track_id][-1]
                    ocr_frame_pre = OCRResult(
                        text=previous_ocr.text,
                        confidence=previous_ocr.confidence,
                        bbox=plate_bbox_pre,
                    )
                else:
                    ocr_frame_pre = OCRResult(text=None, confidence=None, bbox=plate_bbox_pre)
                ocr_pre, ocr_unstable = self._consensus_ocr(track_id, ocr_frame_pre)
                weaving_triggered, weaving_conf = self._unsafe_weaving(track_id, track, low_frame.shape[1])
                behavior_result_pre = self._final_behavior(
                    behavior_pre,
                    weaving_triggered=weaving_triggered,
                    weaving_conf=weaving_conf,
                    strong_phone=strong_phone,
                    phone_evidence_recent=phone_evidence_recent,
                    smoking_detected=smoking_detected_pre,
                    smoking_conf=smoking_conf_pre,
                )
                plate_area_ratio = None
                if plate_bbox_pre is not None:
                    plate_area_ratio = plate_bbox_pre.area / float(source_frame.shape[0] * source_frame.shape[1])
                decision = self.qod_scorer.decide(
                    plate_conf=plate_conf_pre,
                    plate_area_ratio=plate_area_ratio,
                    blur_variance=blur_variance,
                    behavior_label=behavior_result_pre.label,
                    behavior_conf=behavior_result_pre.confidence,
                    ocr_conf=ocr_pre.confidence,
                    ocr_unstable=ocr_unstable or ocr_pre.text is None,
                )
                analyses.append(
                    {
                        "track": track,
                        "driver_roi_bbox": source_driver_roi_bbox,
                        "face_anchor_bbox": source_face_anchor_bbox,
                        "face_anchor_conf": face_anchor_conf,
                        "face_orientation_label": face_orientation_label,
                        "face_orientation_result": face_orientation_result,
                        "driver_anchor_tags": driver_anchor_tags,
                        "behavior_buffer": list(behavior_buffer),
                        "behavior_result_pre": behavior_result_pre,
                        "phone_boxes_pre": phone_boxes_pre,
                        "phone_supporting_pre": phone_supporting_pre,
                        "smoking_boxes_pre": smoking_boxes_pre,
                        "smoking_supporting_pre": smoking_supporting_pre,
                        "cabin_boxes_pre": cabin_boxes_pre,
                        "cabin_supporting_pre": cabin_supporting_pre,
                        "smoking_search_roi": smoking_search_roi,
                        "source_vehicle_bbox": source_vehicle_bbox,
                        "plate_bbox_pre": plate_bbox_pre,
                        "plate_conf_pre": plate_conf_pre,
                        "ocr_pre": ocr_pre,
                        "weaving_triggered": weaving_triggered,
                        "weaving_conf": weaving_conf,
                        "decision": decision,
                    }
                )

            stale_cabin_keys = [
                key for key in self.cabin_label_streaks
                if key[0] not in analyzed_track_ids or key not in seen_cabin_label_keys
            ]
            for stale_key in stale_cabin_keys:
                self.cabin_label_streaks.pop(stale_key, None)

            qod_target = None
            triggered_analyses = [analysis for analysis in analyses if analysis["decision"].triggered]
            if triggered_analyses:
                qod_target = min(
                    triggered_analyses,
                    key=lambda analysis: self._qod_priority(
                        str(analysis["decision"].reason),
                        str(analysis["behavior_result_pre"].label),
                        float(analysis["behavior_result_pre"].confidence),
                    ),
                )

            frame_events: dict[str, EventRecord] = {}
            driver_roi_by_track: dict[str, BoundingBox] = {}
            face_anchor_by_track: dict[str, BoundingBox] = {}
            face_anchor_conf_by_track: dict[str, float] = {}
            face_orientation_by_track: dict[str, tuple[str, FaceOrientationResult]] = {}
            plate_conf_by_track: dict[str, float] = {}
            supporting_objects_by_track: dict[str, list[ObjectDetectionResult]] = {}
            explanation_tags_by_track: dict[str, list[str]] = {}
            for analysis in analyses:
                track = analysis["track"]
                source_vehicle_bbox = analysis["source_vehicle_bbox"]
                driver_roi_bbox = analysis["driver_roi_bbox"]
                face_anchor_bbox = analysis["face_anchor_bbox"]
                face_anchor_conf = analysis["face_anchor_conf"]
                face_orientation_label = analysis["face_orientation_label"]
                face_orientation_result = analysis["face_orientation_result"]
                behavior_post = analysis["behavior_result_pre"]
                phone_boxes_post = analysis["phone_boxes_pre"]
                phone_supporting_post = analysis["phone_supporting_pre"]
                smoking_boxes_post = analysis["smoking_boxes_pre"]
                smoking_supporting_post = analysis["smoking_supporting_pre"]
                cabin_boxes_post = analysis["cabin_boxes_pre"]
                cabin_supporting_post = analysis["cabin_supporting_pre"]
                ocr_post = analysis["ocr_pre"]
                final_plate_bbox = analysis["plate_bbox_pre"]
                final_plate_conf = analysis["plate_conf_pre"]
                decision = analysis["decision"]
                qod_state = "requested" if decision.triggered else "off"
                qod_requested_at_ms = None
                if qod_target is analysis:
                    qod_state = "active"
                    qod_requested_at_ms = runtime_ts + frame_index
                    high_frame = source_frame
                    high_vehicle_bbox = source_vehicle_bbox
                    high_driver_roi_bbox = driver_roi_bbox
                    if high_vehicle_bbox is not None:
                        plate_detection_post = self.plate_detector.predict_vehicle(high_frame, high_vehicle_bbox)
                        high_plate_bbox = plate_detection_post.bbox if plate_detection_post is not None else None
                        final_plate_conf = plate_detection_post.confidence if plate_detection_post is not None else final_plate_conf
                        final_plate_bbox = high_plate_bbox
                        ocr_frame_post = self.ocr_model.predict_plate(high_frame, high_plate_bbox)
                        ocr_post = OCRResult(
                            text=ocr_frame_post.text,
                            confidence=ocr_frame_post.confidence,
                            bbox=final_plate_bbox,
                        )
                    if high_driver_roi_bbox is not None:
                        high_crop = self._crop_with_bbox(high_frame, high_driver_roi_bbox, fallback_to_full_frame=False)
                        if high_crop.size != 0:
                            high_buffer = list(analysis["behavior_buffer"])
                            if high_buffer:
                                high_buffer[-1] = high_crop
                            else:
                                high_buffer.append(high_crop)
                            high_behavior = (
                                self.behavior_model.predict(high_buffer)
                                if len(high_buffer) >= self.behavior_clip_length
                                else BehaviorResult(label="normal", confidence=0.0)
                            )
                        else:
                            high_behavior = BehaviorResult(label="normal", confidence=0.0)
                        high_phone_search_roi = self._phone_search_roi(high_driver_roi_bbox, high_vehicle_bbox, high_frame.shape)
                        phone_boxes_high = self.phone_detector.predict_roi(high_frame, high_phone_search_roi) if high_phone_search_roi is not None else []
                        phone_boxes_post = list(phone_boxes_high)
                        strong_phone, phone_supporting_post = self._update_phone_evidence(track.track_id, phone_boxes_post)
                        high_face_anchor_bbox = face_anchor_bbox
                        smoking_boxes_high = self.smoking_detector.predict_roi(
                            high_frame,
                            self._smoking_search_roi(high_face_anchor_bbox, high_vehicle_bbox, high_frame.shape)
                            if high_vehicle_bbox is not None
                            else None,
                        )
                        smoking_boxes_post = list(smoking_boxes_high)
                        smoking_supporting_post = [
                            SupportingObjectRecord(label=box.label, confidence=box.confidence, bbox=box.bbox)
                            for box in smoking_boxes_post
                        ]
                        behavior_post = self._final_behavior(
                            high_behavior,
                            weaving_triggered=bool(analysis["weaving_triggered"]),
                            weaving_conf=float(analysis["weaving_conf"]),
                            strong_phone=strong_phone,
                            phone_evidence_recent=self._phone_evidence_recent(track.track_id),
                            smoking_detected=bool(smoking_boxes_post),
                            smoking_conf=max((box.confidence for box in smoking_boxes_post), default=0.0),
                        )

                explanation_tags = self._build_explanation_tags(
                    behavior_post.label,
                    bool(analysis["weaving_triggered"]),
                    decision.reason if decision.triggered else "none",
                    list(analysis["driver_anchor_tags"]),
                    face_orientation_label,
                    any(box.confidence >= self.phone_confidence_threshold for box in phone_boxes_post),
                    any(box.label == "cigarette" for box in smoking_boxes_post),
                    bool(selection.inactive_tracks),
                )
                event = EventRecord(
                    event_id=str(uuid.uuid4()),
                    video_or_stream_id=input_path.name,
                    ts_ms=runtime_ts + frame_index,
                    track_id=track.track_id,
                    vehicle_bbox=source_vehicle_bbox if source_vehicle_bbox is not None else track.bbox,
                    plate_bbox=final_plate_bbox,
                    plate_text=ocr_post.text,
                    ocr_conf=ocr_post.confidence,
                    behavior_label=behavior_post.label,
                    behavior_conf=behavior_post.confidence,
                    qod_state=qod_state,
                    qod_trigger_reason=decision.reason if decision.triggered else "none",
                    frame_hash=sha256_frame(low_frame),
                    model_version=self.model_version,
                )
                events.append(event)
                evidence_records.append(
                    EvidenceRecord(
                        event_id=event.event_id,
                        track_id=track.track_id,
                        timestamp_ms=event.ts_ms,
                        frame_hash=event.frame_hash,
                        model_version=self.model_version,
                        driver_roi_bbox=driver_roi_bbox,
                        plate_conf_pre_qod=analysis["plate_conf_pre"],
                        ocr_text_pre_qod=analysis["ocr_pre"].text,
                        ocr_conf_pre_qod=analysis["ocr_pre"].confidence,
                        behavior_label_pre_qod=analysis["behavior_result_pre"].label,
                        behavior_conf_pre_qod=analysis["behavior_result_pre"].confidence,
                        supporting_objects_pre_qod=list(analysis["phone_supporting_pre"]) + list(analysis["smoking_supporting_pre"]) + list(analysis["cabin_supporting_pre"]),
                        qod_trigger_reason=decision.reason,
                        qod_requested_at_ms=qod_requested_at_ms,
                        ocr_text_post_qod=ocr_post.text,
                        ocr_conf_post_qod=ocr_post.confidence,
                        behavior_label_post_qod=behavior_post.label,
                        behavior_conf_post_qod=behavior_post.confidence,
                        supporting_objects_post_qod=phone_supporting_post + smoking_supporting_post + cabin_supporting_post,
                        explanation_tags=explanation_tags,
                    )
                )
                frame_events[track.track_id] = event
                if driver_roi_bbox is not None:
                    driver_roi_by_track[track.track_id] = driver_roi_bbox
                if face_anchor_bbox is not None:
                    face_anchor_by_track[track.track_id] = face_anchor_bbox
                if face_anchor_conf is not None:
                    face_anchor_conf_by_track[track.track_id] = float(face_anchor_conf)
                if face_orientation_label is not None and face_orientation_result is not None:
                    face_orientation_by_track[track.track_id] = (face_orientation_label, face_orientation_result)
                if final_plate_conf is not None:
                    plate_conf_by_track[track.track_id] = float(final_plate_conf)
                combined_supporting = list(phone_boxes_post) + list(smoking_boxes_post) + list(cabin_boxes_post)
                if combined_supporting:
                    supporting_objects_by_track[track.track_id] = combined_supporting
                explanation_tags_by_track[track.track_id] = explanation_tags

            self.annotated_frames.append(
                self._draw_annotation(
                    source_frame,
                    visible_tracks=[self._scale_track(track, low_frame, source_frame) for track in selection.visible_tracks],
                    frame_events=frame_events,
                    driver_roi_by_track=driver_roi_by_track,
                    face_anchor_by_track=face_anchor_by_track,
                    face_anchor_conf_by_track=face_anchor_conf_by_track,
                    face_orientation_by_track=face_orientation_by_track,
                    plate_conf_by_track=plate_conf_by_track,
                    supporting_objects_by_track=supporting_objects_by_track,
                    explanation_tags_by_track=explanation_tags_by_track,
                )
            )
        capture.release()
        return events, evidence_records


def write_annotated_video(output_path: Path, frames: list[np.ndarray], fps: int = 10) -> None:
    if not frames:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()


def run_offline_pipeline(input_path: Path, config_path: Path, models_dir: Path, output_dir: Path) -> None:
    load_project_env(Path.cwd())
    config = load_yaml(config_path)
    if str(config.get("tracker_backend")) != "bytetrack":
        msg = f"Canonical tracker backend 'bytetrack' olmali: {config.get('tracker_backend')}"
        raise ModelArtifactError(msg)
    if str(config.get("ocr_backend")) != "paddleocr_onnx":
        msg = f"Canonical OCR backend 'paddleocr_onnx' olmali: {config.get('ocr_backend')}"
        raise ModelArtifactError(msg)
    if str(config.get("behavior_backend")) != "tsm":
        msg = f"Canonical davranis backend 'tsm' olmali: {config.get('behavior_backend')}"
        raise ModelArtifactError(msg)
    qod_scorer = QodScorer(str(config["qod_config"]))
    behavior_path = models_dir / "behavior_classifier" / str(config["models"]["behavior_version"]) / "best.pth"
    if not behavior_path.exists():
        msg = f"Davranis agirligi bulunamadi: {behavior_path}"
        raise ModelArtifactError(msg)

    vehicle_config = config["vehicle_detector"]
    plate_config = config["plate_detector"]
    driver_anchor_config = config["driver_anchor"]
    face_orientation_config = config["face_orientation"]
    phone_config = config["phone_detector"]
    smoking_config = config["smoking_detector"]
    cabin_object_config = config["cabin_object_detector"]
    ocr_config = config["ocr_consensus"]
    tracker_config = config["tracker"]
    weaving_config = config["weaving"]
    debug_config = config["debug"]

    plate_model_path = Path(str(plate_config["model_path"]))
    if not plate_model_path.is_absolute():
        plate_model_path = Path.cwd() / plate_model_path
    anchor_model_path = Path(str(driver_anchor_config["model_path"]))
    if not anchor_model_path.is_absolute():
        anchor_model_path = Path.cwd() / anchor_model_path
    ocr_det_model_path = Path(str(ocr_config["det_model_path"]))
    if not ocr_det_model_path.is_absolute():
        ocr_det_model_path = Path.cwd() / ocr_det_model_path
    ocr_rec_model_path = Path(str(ocr_config["rec_model_path"]))
    if not ocr_rec_model_path.is_absolute():
        ocr_rec_model_path = Path.cwd() / ocr_rec_model_path
    ocr_dict_path = Path(str(ocr_config["rec_char_dict_path"]))
    if not ocr_dict_path.is_absolute():
        ocr_dict_path = Path.cwd() / ocr_dict_path
    smoking_api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not smoking_api_key:
        msg = "Smoking detector icin ROBOFLOW_API_KEY gerekli."
        raise ModelArtifactError(msg)
    behavior_model = BehaviorModel(behavior_path)
    cabin_model_path = Path(str(cabin_object_config["model_path"]))
    if not cabin_model_path.is_absolute():
        cabin_model_path = Path.cwd() / cabin_model_path
    pipeline = OfflinePipeline(
        vehicle_detector=DetectorModel(
            model_path=str(vehicle_config["model_path"]),
            score_threshold=float(vehicle_config["score_threshold"]),
            class_names=list(vehicle_config["class_names"]),
            image_size=int(vehicle_config["image_size"]),
        ),
        plate_detector=PlateDetectorModel(
            model_path=plate_model_path,
            score_threshold=float(plate_config["score_threshold"]),
            image_size=int(plate_config["image_size"]),
        ),
        face_anchor_model=FaceAnchorModel(
            model_path=anchor_model_path,
            min_confidence=float(driver_anchor_config["min_confidence"]),
            image_size=int(driver_anchor_config["image_size"]),
        ),
        phone_detector=PhoneDetectorModel(
            model_path=str(phone_config["model_path"]),
            score_threshold=float(phone_config["score_threshold"]),
            image_size=int(phone_config["image_size"]),
            class_name=str(phone_config["class_name"]),
        ),
        smoking_detector=RoboflowSmokingDetectorModel(
            api_key=smoking_api_key,
            workspace=str(smoking_config["workspace"]),
            project=str(smoking_config["project"]),
            version=int(smoking_config["version"]),
            confidence=int(smoking_config["confidence"]),
            overlap=int(smoking_config["overlap"]),
            api_url=str(smoking_config["api_url"]),
            api_resolve=str(smoking_config.get("api_resolve", "")),
            verify_ssl=bool(smoking_config.get("verify_ssl", True)),
        ),
        cabin_object_detector=YoloWorldCabinObjectModel(
            model_path=cabin_model_path,
            prompts=[str(item) for item in cabin_object_config["prompts"]],
            score_threshold=float(cabin_object_config["score_threshold"]),
            image_size=int(cabin_object_config["image_size"]),
        ),
        face_orientation_model=SixDRepNetFaceOrientationModel(
            face_expand_ratio=float(face_orientation_config["face_expand_ratio"]),
        ),
        behavior_model=behavior_model,
        ocr_model=PaddleOCROnnxModel(
            allowlist=str(ocr_config["allowlist"]),
            min_text_length=int(ocr_config["min_text_length"]),
            max_text_length=int(ocr_config["max_text_length"]),
            min_confidence=float(ocr_config["min_confidence"]),
            bbox_expand_ratio=float(ocr_config["bbox_expand_ratio"]),
            clahe_clip_limit=float(ocr_config["clahe_clip_limit"]),
            bilateral_diameter=int(ocr_config["bilateral_diameter"]),
            upscale_factor=float(ocr_config["upscale_factor"]),
            det_model_path=ocr_det_model_path,
            rec_model_path=ocr_rec_model_path,
            rec_char_dict_path=ocr_dict_path,
        ),
        qod_scorer=qod_scorer,
        model_version=str(config["version"]),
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
        cabin_disabled_labels={str(label) for label in cabin_object_config.get("disabled_labels", [])},
        cabin_exclusion_iou_threshold=float(cabin_object_config["exclusion_iou_threshold"]),
        cabin_min_stable_frames=int(cabin_object_config.get("min_stable_frames", 1)),
        cabin_max_box_area_ratio=(
            float(cabin_object_config["max_box_area_ratio"])
            if cabin_object_config.get("max_box_area_ratio") is not None
            else None
        ),
        cabin_max_box_width_ratio=(
            float(cabin_object_config["max_box_width_ratio"])
            if cabin_object_config.get("max_box_width_ratio") is not None
            else None
        ),
        cabin_max_box_height_ratio=(
            float(cabin_object_config["max_box_height_ratio"])
            if cabin_object_config.get("max_box_height_ratio") is not None
            else None
        ),
        face_orientation_yaw_front_threshold=float(face_orientation_config["yaw_front_threshold_deg"]),
        face_orientation_yaw_center_bias=float(face_orientation_config.get("yaw_center_bias_deg", 0.0)),
        face_orientation_yaw_right_extra_threshold=float(face_orientation_config.get("yaw_right_extra_threshold_deg", 0.0)),
        face_orientation_smoothing_frames=int(face_orientation_config.get("smoothing_frames", 1)),
        weaving_window_frames=int(weaving_config["window_frames"]),
        weaving_direction_changes=int(weaving_config["direction_changes_min"]),
        weaving_amplitude_ratio=float(weaving_config["amplitude_ratio_min"]),
        weaving_net_movement_ratio=float(weaving_config["net_movement_ratio_min"]),
        weaving_max_width_jitter=float(weaving_config["max_width_jitter"]),
        weaving_lateral_approach_ratio=float(weaving_config["lateral_approach_ratio_min"]),
        weaving_width_growth_ratio=float(weaving_config["width_growth_ratio_min"]),
        weaving_velocity_sign_changes=int(weaving_config["velocity_sign_changes_min"]),
        ocr_consensus_window_frames=int(ocr_config["window_frames"]),
        behavior_clip_length=int(behavior_model.clip_length),
    )
    events, evidence_records = pipeline.process_video(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "events.jsonl", events)
    write_jsonl(output_dir / "evidence.jsonl", evidence_records)
    write_annotated_video(output_dir / "annotated.mp4", pipeline.annotated_frames)
