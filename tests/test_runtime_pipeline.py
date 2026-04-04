from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pipeline.runtime.components import BehaviorResult, FaceAnchorResult, FaceFatigueResult, FaceOrientationResult, ObjectDetectionResult, OCRResult
from pipeline.runtime.offline_runner import OfflinePipeline, run_offline_pipeline, write_annotated_video
from pipeline.runtime.qod import QodScorer
from pipeline.runtime.speed_gates import SpeedGateMetrics
from pipeline.runtime.tracker import Track
from pipeline.schemas import BoundingBox


class FakeVehicleDetector:
    def __init__(self, mode: str) -> None:
        self.index = 0
        self.mode = mode

    def predict(self, frame):  # noqa: ANN001
        height, width = frame.shape[:2]
        if self.mode == "unsafe_weaving":
            centers = [0.22, 0.48, 0.20, 0.52, 0.18, 0.50, 0.22, 0.49, 0.20, 0.51]
            center_x = centers[min(self.index, len(centers) - 1)] * width
        elif self.mode == "stationary":
            center_x = width * 0.75
        else:
            center_x = width * min(0.75, 0.20 + (0.07 * self.index))
        self.index += 1
        vehicle_bbox = BoundingBox(
            x_min=max(0, int(center_x - 80)),
            y_min=100,
            x_max=min(width - 1, int(center_x + 80)),
            y_max=260,
        )
        from pipeline.runtime.components import DetectionResult

        return [DetectionResult(vehicle_bbox=vehicle_bbox, vehicle_conf=0.9)]


class FakeMovingAndParkedVehicleDetector:
    def __init__(self) -> None:
        self.index = 0

    def predict(self, frame):  # noqa: ANN001
        height, width = frame.shape[:2]
        moving_center_x = width * min(0.72, 0.18 + (0.07 * self.index))
        moving_bbox = BoundingBox(
            x_min=max(0, int(moving_center_x - 90)),
            y_min=90,
            x_max=min(width - 1, int(moving_center_x + 90)),
            y_max=270,
        )
        parked_bbox = BoundingBox(
            x_min=max(0, int(width * 0.76) - 70),
            y_min=105,
            x_max=min(width - 1, int(width * 0.76) + 70),
            y_max=235,
        )
        self.index += 1
        from pipeline.runtime.components import DetectionResult

        return [
            DetectionResult(vehicle_bbox=moving_bbox, vehicle_conf=0.92),
            DetectionResult(vehicle_bbox=parked_bbox, vehicle_conf=0.88),
        ]


class FakePlateDetector:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def predict_vehicle(self, _frame, vehicle_bbox):  # noqa: ANN001
        if not self.enabled:
            return None
        return ObjectDetectionResult(
            label="license_plate",
            confidence=0.72,
            bbox=BoundingBox(
                x_min=vehicle_bbox.x_min + 20,
                y_min=vehicle_bbox.y_min + 110,
                x_max=vehicle_bbox.x_min + 85,
                y_max=vehicle_bbox.y_min + 138,
            ),
        )


class FakeFaceAnchorModel:
    def __init__(self, pattern: list[bool] | None = None) -> None:
        self.pattern = pattern or [True]
        self.index = 0

    def detect_roi(self, _frame, roi_bbox):  # noqa: ANN001
        use_face = self.pattern[min(self.index, len(self.pattern) - 1)]
        self.index += 1
        if not use_face or roi_bbox is None:
            return []
        width = roi_bbox.x_max - roi_bbox.x_min
        return [
            FaceAnchorResult(
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + int(width * 0.62),
                    y_min=roi_bbox.y_min + 12,
                    x_max=min(roi_bbox.x_max, roi_bbox.x_min + int(width * 0.82)),
                    y_max=min(roi_bbox.y_max, roi_bbox.y_min + 52),
                ),
                confidence=0.9,
            )
        ]


class FakeRightmostFaceAnchorModel:
    def detect_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return []
        width = roi_bbox.x_max - roi_bbox.x_min
        return [
            FaceAnchorResult(
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + int(width * 0.10),
                    y_min=roi_bbox.y_min + 12,
                    x_max=roi_bbox.x_min + int(width * 0.28),
                    y_max=roi_bbox.y_min + 52,
                ),
                confidence=0.82,
            ),
            FaceAnchorResult(
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + int(width * 0.62),
                    y_min=roi_bbox.y_min + 10,
                    x_max=roi_bbox.x_min + int(width * 0.80),
                    y_max=roi_bbox.y_min + 56,
                ),
                confidence=0.88,
            ),
        ]


class FakeLowFaceAnchorModel:
    def detect_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return []
        return [
            FaceAnchorResult(
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + 12,
                    y_min=roi_bbox.y_max + 18,
                    x_max=min(roi_bbox.x_max, roi_bbox.x_min + 42),
                    y_max=roi_bbox.y_max + 62,
                ),
                confidence=0.9,
            )
        ]


class FakeLeftFaceAnchorModel:
    def detect_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return []
        width = roi_bbox.x_max - roi_bbox.x_min
        return [
            FaceAnchorResult(
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + int(width * 0.12),
                    y_min=roi_bbox.y_min + 12,
                    x_max=roi_bbox.x_min + int(width * 0.28),
                    y_max=roi_bbox.y_min + 52,
                ),
                confidence=0.9,
            )
        ]


class FakeRecordingFaceAnchorModel:
    def __init__(self) -> None:
        self.last_roi_bbox = None

    def detect_roi(self, _frame, roi_bbox):  # noqa: ANN001
        self.last_roi_bbox = roi_bbox
        if roi_bbox is None:
            return []
        width = roi_bbox.x_max - roi_bbox.x_min
        return [
            FaceAnchorResult(
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + int(width * 0.62),
                    y_min=roi_bbox.y_min + 8,
                    x_max=roi_bbox.x_min + int(width * 0.80),
                    y_max=min(roi_bbox.y_max, roi_bbox.y_min + 48),
                ),
                confidence=0.9,
            )
        ]


class FakeJumpingFaceAnchorModel:
    def __init__(self) -> None:
        self.index = 0

    def detect_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return []
        width = roi_bbox.x_max - roi_bbox.x_min
        if self.index == 0:
            boxes = [
                BoundingBox(
                    x_min=roi_bbox.x_min + int(width * 0.62),
                    y_min=roi_bbox.y_min + 12,
                    x_max=roi_bbox.x_min + int(width * 0.80),
                    y_max=roi_bbox.y_min + 52,
                )
            ]
        else:
            boxes = [
                BoundingBox(
                    x_min=roi_bbox.x_min + int(width * 0.08),
                    y_min=roi_bbox.y_min + 10,
                    x_max=roi_bbox.x_min + int(width * 0.24),
                    y_max=roi_bbox.y_min + 50,
                )
            ]
        self.index += 1
        return [FaceAnchorResult(bbox=bbox, confidence=0.9) for bbox in boxes]


class FakeEdgeExitVehicleDetector:
    def __init__(self) -> None:
        self.index = 0

    def predict(self, frame):  # noqa: ANN001
        height, width = frame.shape[:2]
        centers = [width * 0.82, width * 0.90, width * 0.96, width * 0.98, width * 0.99]
        center_x = centers[min(self.index, len(centers) - 1)]
        self.index += 1
        vehicle_bbox = BoundingBox(
            x_min=max(0, int(center_x - 80)),
            y_min=100,
            x_max=min(width - 1, int(center_x + 80)),
            y_max=260,
        )
        from pipeline.runtime.components import DetectionResult

        return [DetectionResult(vehicle_bbox=vehicle_bbox, vehicle_conf=0.9)]


class FakePhoneDetector:
    def __init__(self, mode: str = "none") -> None:
        self.mode = mode
        self.index = 0

    def predict_roi(self, _frame, roi_bbox):  # noqa: ANN001
        self.index += 1
        if roi_bbox is None or self.mode == "none":
            return []
        if self.mode == "intermittent" and self.index % 2 == 0:
            return []
        return [
            ObjectDetectionResult(
                label="cell phone",
                confidence=0.5,
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + 10,
                    y_min=roi_bbox.y_min + 20,
                    x_max=min(roi_bbox.x_max, roi_bbox.x_min + 24),
                    y_max=min(roi_bbox.y_max, roi_bbox.y_min + 46),
                ),
            )
        ]


class FakeSmokingDetector:
    def __init__(self, mode: str = "none") -> None:
        self.mode = mode
        self.index = 0

    def predict_roi(self, _frame, roi_bbox):  # noqa: ANN001
        self.index += 1
        if roi_bbox is None or self.mode == "none":
            return []
        if self.mode == "single_then_none" and self.index > 1:
            return []
        return [
            ObjectDetectionResult(
                label="cigarette",
                confidence=0.72,
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + 4,
                    y_min=roi_bbox.y_min + 4,
                    x_max=min(roi_bbox.x_max, roi_bbox.x_min + 16),
                    y_max=min(roi_bbox.y_max, roi_bbox.y_min + 16),
                ),
            )
        ]


class FakeCabinObjectDetector:
    def __init__(self, mode: str = "none") -> None:
        self.mode = mode

    def predict_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None or self.mode == "none":
            return []
        return [
            ObjectDetectionResult(
                label="cabin:toy",
                confidence=0.42,
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + 20,
                    y_min=roi_bbox.y_max - 70,
                    x_max=min(roi_bbox.x_max, roi_bbox.x_min + 95),
                    y_max=min(roi_bbox.y_max, roi_bbox.y_max - 20),
                ),
            )
        ]


class FakeBehaviorModel:
    def __init__(self, label: str, confidence: float) -> None:
        self.label = label
        self.confidence = confidence

    def predict(self, _frames) -> BehaviorResult:  # noqa: ANN001
        return BehaviorResult(label=self.label, confidence=self.confidence)


class FakeNoQodScorer:
    class Decision:
        def __init__(self) -> None:
            self.triggered = False
            self.reason = "none"
            self.state = "off"

    def decide(
        self,
        plate_conf: float | None,
        plate_area_ratio: float | None,
        blur_variance: float,
        behavior_label: str,
        behavior_conf: float,
        ocr_conf: float | None,
        ocr_unstable: bool,
    ):  # noqa: ANN001
        return self.Decision()


class FakeBehaviorSequenceModel:
    def __init__(self, results: list[BehaviorResult]) -> None:
        self.results = results
        self.index = 0

    def predict(self, _frames) -> BehaviorResult:  # noqa: ANN001
        result = self.results[min(self.index, len(self.results) - 1)]
        self.index += 1
        return result


class FakeCountingBehaviorModel:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, _frames) -> BehaviorResult:  # noqa: ANN001
        self.calls += 1
        return BehaviorResult(label="smoking", confidence=0.9)


class FakeOCRModel:
    def __init__(self) -> None:
        self.calls = 0

    def predict_plate(self, _frame, plate_bbox) -> OCRResult:  # noqa: ANN001
        self.calls += 1
        if plate_bbox is None:
            return OCRResult(text=None, confidence=None, bbox=None)
        if self.calls % 2 == 0:
            return OCRResult(text="34ABC123", confidence=0.92, bbox=plate_bbox)
        return OCRResult(text="34ABC12", confidence=0.40, bbox=plate_bbox)


class StableOCRModel:
    def __init__(self) -> None:
        self.calls = 0

    def predict_plate(self, _frame, plate_bbox) -> OCRResult:  # noqa: ANN001
        self.calls += 1
        if plate_bbox is None:
            return OCRResult(text=None, confidence=None, bbox=None)
        return OCRResult(text="34ABC123", confidence=0.95, bbox=plate_bbox)


class FakeFatigueModel:
    def __init__(self, eye_closed_mean: float = 0.8) -> None:
        self.eye_closed_mean = eye_closed_mean

    def predict_face(self, _frame, face_bbox, *, timestamp_ms: int, region_bbox=None):  # noqa: ANN001
        if face_bbox is None:
            return None
        value = self.eye_closed_mean
        return FaceFatigueResult(
            face_present=True,
            eye_closed_left=value,
            eye_closed_right=value,
            eye_closed_mean=value,
        )


class CountingFatigueModel(FakeFatigueModel):
    def __init__(self, eye_closed_mean: float = 0.8) -> None:
        super().__init__(eye_closed_mean=eye_closed_mean)
        self.calls = 0

    def predict_face(self, _frame, face_bbox, *, timestamp_ms: int, region_bbox=None):  # noqa: ANN001
        self.calls += 1
        return super().predict_face(_frame, face_bbox, timestamp_ms=timestamp_ms, region_bbox=region_bbox)


class CountingPlateDetector(FakePlateDetector):
    def __init__(self) -> None:
        super().__init__(enabled=True)
        self.calls = 0

    def predict_vehicle(self, _frame, vehicle_bbox):  # noqa: ANN001
        self.calls += 1
        return super().predict_vehicle(_frame, vehicle_bbox)


class CountingCabinObjectDetector(FakeCabinObjectDetector):
    def __init__(self, mode: str = "always") -> None:
        super().__init__(mode=mode)
        self.calls = 0

    def predict_roi(self, _frame, roi_bbox):  # noqa: ANN001
        self.calls += 1
        return super().predict_roi(_frame, roi_bbox)


class CountingFaceOrientationModel:
    def __init__(self, yaw: float = 42.0) -> None:
        self.calls = 0
        self.yaw = yaw

    def predict_face(self, _frame, face_bbox, *, region_bbox=None):  # noqa: ANN001
        if face_bbox is None or region_bbox is None:
            return None
        self.calls += 1
        return FaceOrientationResult(pitch=0.0, yaw=self.yaw, roll=0.0)


def _write_video(path: Path, frame_count: int = 24) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (640, 360))
    for index in range(frame_count):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(frame, f"frame-{index}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def _build_pipeline(**overrides) -> OfflinePipeline:
    defaults = {
        "vehicle_detector": FakeVehicleDetector("smoking"),
        "plate_detector": FakePlateDetector(),
        "face_anchor_model": FakeFaceAnchorModel(),
        "phone_detector": FakePhoneDetector("none"),
        "smoking_detector": FakeSmokingDetector("always"),
        "cabin_object_detector": FakeCabinObjectDetector("none"),
        "ocr_model": FakeOCRModel(),
        "qod_scorer": QodScorer("configs/qod.yaml"),
        "model_version": "v1.2.0",
        "sample_every_n_frames": 1,
        "fatigue_model": None,
    }
    defaults.update(overrides)
    return OfflinePipeline(**defaults)


def test_offline_pipeline_smoking(tmp_path: Path) -> None:
    video_path = tmp_path / "video_1.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline()
    events, evidence = pipeline.process_video(video_path)
    assert any(event.behavior_label == "smoking" for event in events)
    assert len(events) == len(evidence)


def test_offline_pipeline_phone_call_triggers_qod(tmp_path: Path) -> None:
    video_path = tmp_path / "video_2.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        vehicle_detector=FakeVehicleDetector("phone"),
        phone_detector=FakePhoneDetector("always"),
    )
    events, evidence = pipeline.process_video(video_path)
    assert any(event.qod_state == "active" for event in events)
    assert any(record.qod_requested_at_ms is not None for record in evidence)
    assert any(record.supporting_objects_pre_qod for record in evidence)


def test_offline_pipeline_filters_parked_background_vehicle(tmp_path: Path) -> None:
    video_path = tmp_path / "video_mixed.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        vehicle_detector=FakeMovingAndParkedVehicleDetector(),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert len({event.track_id for event in events}) == 1
    assert len(events) == len(evidence)


def test_offline_pipeline_skips_stationary_only_vehicles(tmp_path: Path) -> None:
    video_path = tmp_path / "video_stationary.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        vehicle_detector=FakeVehicleDetector("stationary"),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert not events
    assert not evidence


def test_offline_pipeline_uses_direct_phone_evidence_to_override_classifier(tmp_path: Path) -> None:
    video_path = tmp_path / "video_phone.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        vehicle_detector=FakeVehicleDetector("phone"),
        phone_detector=FakePhoneDetector("always"),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert any(event.behavior_label == "phone_call" for event in events)
    assert any("phone_call" in event.derived_labels for event in events)
    assert any("direct_cell_phone" in record.explanation_tags for record in evidence)
    assert any("phone_call" in record.derived_labels for record in evidence)


def test_offline_pipeline_uses_roboflow_cigarette_for_smoking(tmp_path: Path) -> None:
    video_path = tmp_path / "video_smoking.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("always"),
        phone_detector=FakePhoneDetector("none"),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert any(event.behavior_label == "smoking" for event in events)
    assert any("smoking" in event.derived_labels for event in events)
    assert any("direct_cigarette" in record.explanation_tags for record in evidence)
    assert any("smoking" in record.derived_labels for record in evidence)
    assert any(
        any(obj.label == "cigarette" for obj in record.supporting_objects_pre_qod)
        for record in evidence
    )


def test_offline_pipeline_requires_repeated_smoking_hits(tmp_path: Path) -> None:
    video_path = tmp_path / "video_smoking_single_fp.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("single_then_none"),
        phone_detector=FakePhoneDetector("none"),
        smoking_required_hits=2,
        smoking_window_frames=3,
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert all(event.behavior_label != "smoking" for event in events)
    assert all("smoking" not in record.derived_labels for record in evidence)


def test_smoking_roi_holds_briefly_when_face_is_missing() -> None:
    pipeline = _build_pipeline(smoking_roi_hold_frames=2)
    vehicle_bbox = BoundingBox(x_min=100, y_min=80, x_max=320, y_max=300)
    face_bbox = BoundingBox(x_min=220, y_min=110, x_max=270, y_max=170)
    frame_shape = (360, 640, 3)

    first_roi, first_tags = pipeline._smoking_search_roi(
        track_id="1",
        face_bbox=face_bbox,
        face_direction=None,
        vehicle_bbox=vehicle_bbox,
        frame_shape=frame_shape,
    )
    assert first_roi is not None
    assert first_tags == []

    second_roi, second_tags = pipeline._smoking_search_roi(
        track_id="1",
        face_bbox=None,
        face_direction=None,
        vehicle_bbox=vehicle_bbox,
        frame_shape=frame_shape,
    )
    assert second_roi is not None
    assert "smoking_roi_held" in second_tags

    third_roi, third_tags = pipeline._smoking_search_roi(
        track_id="1",
        face_bbox=None,
        face_direction=None,
        vehicle_bbox=vehicle_bbox,
        frame_shape=frame_shape,
    )
    assert third_roi is not None
    assert "smoking_roi_held" in third_tags

    fourth_roi, fourth_tags = pipeline._smoking_search_roi(
        track_id="1",
        face_bbox=None,
        face_direction=None,
        vehicle_bbox=vehicle_bbox,
        frame_shape=frame_shape,
    )
    assert fourth_roi is None
    assert fourth_tags == []


def test_offline_pipeline_adds_cabin_supporting_objects_without_changing_behavior(tmp_path: Path) -> None:
    video_path = tmp_path / "video_cabin.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        cabin_object_detector=FakeCabinObjectDetector("always"),
        face_anchor_model=FakeFaceAnchorModel([False]),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert all(event.behavior_label == "normal" for event in events)
    assert any("cabin_distraction_present" in event.derived_labels for event in events)
    assert any(
        any(obj.label == "cabin:toy" for obj in record.supporting_objects_pre_qod)
        for record in evidence
    )
    assert any("cabin:toy" in record.derived_labels for record in evidence)


def test_offline_pipeline_adds_fatigue_tag_without_changing_behavior(tmp_path: Path) -> None:
    video_path = tmp_path / "video_fatigue.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        fatigue_model=FakeFatigueModel(0.9),
        sample_every_n_frames=1,
        fatigue_yellow_perclos_threshold=0.2,
        fatigue_red_perclos_threshold=0.3,
        fatigue_yellow_closure_ms=200,
        fatigue_red_closure_ms=400,
        fatigue_perclos_window_seconds=1.0,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert all(event.behavior_label == "normal" for event in events)
    assert any(any(tag.startswith("fatigue:") for tag in record.explanation_tags) for record in evidence)
    assert any("driver_eye_fatigue_risk" in record.derived_labels for record in evidence)
    assert pipeline.fatigue_metrics


def test_offline_pipeline_marks_dangerous_driving_from_speed_plus_distraction() -> None:
    pipeline = _build_pipeline(dangerous_driving_speed_threshold_kmh=12.0)
    high_confidence_warming_speed = SpeedGateMetrics(
        valid=True,
        speed_valid=False,
        speed_status="warming_up",
        calibration_confidence=0.90,
        image_point=(0, 0),
        image_trail=[],
        world_point_m=(0.0, 0.0),
        heading_deg=0.0,
        speed_kmh=None,
        gate_id=None,
    )
    labels_without_valid_speed = pipeline._build_derived_labels(
        behavior_label="normal",
        face_orientation_label="sag",
        fatigue_metrics=None,
        kinematic_metrics=high_confidence_warming_speed,
        supporting_objects=[],
    )
    assert "dangerous_driving" not in labels_without_valid_speed

    valid_speed = SpeedGateMetrics(
        valid=True,
        speed_valid=True,
        speed_status="valid",
        calibration_confidence=0.65,
        image_point=(0, 0),
        image_trail=[],
        world_point_m=(0.0, 0.0),
        heading_deg=-18.0,
        speed_kmh=17.8,
        gate_id=1,
    )
    labels_with_speed_risk = pipeline._build_derived_labels(
        behavior_label="normal",
        face_orientation_label="sag",
        fatigue_metrics=None,
        kinematic_metrics=valid_speed,
        supporting_objects=[],
    )
    assert "dangerous_driving" in labels_with_speed_risk


def test_offline_pipeline_stays_normal_without_cigarette(tmp_path: Path) -> None:
    video_path = tmp_path / "video_no_smoking.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        sample_every_n_frames=1,
    )
    events, _evidence = pipeline.process_video(video_path)
    assert events
    assert all(event.behavior_label != "smoking" for event in events)


def test_offline_pipeline_drops_driver_anchor_without_fresh_face(tmp_path: Path) -> None:
    video_path = tmp_path / "video_anchor_drop.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        face_anchor_model=FakeFaceAnchorModel([True, False, False, False]),
        phone_detector=FakePhoneDetector("always"),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert evidence[0].driver_roi_bbox is not None
    assert any(record.driver_roi_bbox is None for record in evidence[1:])
    assert any(event.behavior_label == "normal" for event, record in zip(events[1:], evidence[1:], strict=False) if record.driver_roi_bbox is None)


def test_offline_pipeline_selects_rightmost_face_as_driver() -> None:
    pipeline = _build_pipeline(face_anchor_model=FakeRightmostFaceAnchorModel())
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=120, y_min=90, x_max=320, y_max=270)
    driver_roi_bbox, face_bbox, _face_conf, tags, _visible_ratio = pipeline._resolve_driver_anchor("1", frame, vehicle_bbox)
    assert driver_roi_bbox is not None
    assert face_bbox is not None
    assert "driver_face_selected_rightmost" in tags
    assert face_bbox.x_min >= 120 + int((320 - 120) * 0.58)


def test_offline_pipeline_rejects_single_left_face_without_history() -> None:
    pipeline = _build_pipeline(face_anchor_model=FakeLeftFaceAnchorModel())
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=120, y_min=90, x_max=320, y_max=270)
    driver_roi_bbox, face_bbox, _face_conf, tags, _visible_ratio = pipeline._resolve_driver_anchor("1", frame, vehicle_bbox)
    assert driver_roi_bbox is None
    assert face_bbox is None
    assert "driver_face_rejected_wrong_side" in tags


def test_offline_pipeline_searches_faces_in_upper_vehicle_band() -> None:
    face_model = FakeRecordingFaceAnchorModel()
    pipeline = _build_pipeline(face_anchor_model=face_model)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=120, y_min=90, x_max=320, y_max=270)
    driver_roi_bbox, face_bbox, _face_conf, _tags, _visible_ratio = pipeline._resolve_driver_anchor("1", frame, vehicle_bbox)
    assert driver_roi_bbox is not None
    assert face_bbox is not None
    assert face_model.last_roi_bbox is not None
    assert face_model.last_roi_bbox.y_min >= vehicle_bbox.y_min
    assert face_model.last_roi_bbox.y_max < vehicle_bbox.y_max
    assert face_model.last_roi_bbox.x_min > vehicle_bbox.x_min
    assert face_model.last_roi_bbox.x_max < vehicle_bbox.x_max


def test_offline_pipeline_rejects_large_face_jump() -> None:
    pipeline = _build_pipeline(face_anchor_model=FakeJumpingFaceAnchorModel())
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=120, y_min=90, x_max=320, y_max=270)
    first_driver_roi_bbox, first_face_bbox, _first_face_conf, first_tags, _ = pipeline._resolve_driver_anchor("1", frame, vehicle_bbox)
    second_driver_roi_bbox, second_face_bbox, _second_face_conf, second_tags, _ = pipeline._resolve_driver_anchor("1", frame, vehicle_bbox)
    assert first_driver_roi_bbox is not None
    assert first_face_bbox is not None
    assert "driver_face_selected_single" in first_tags
    assert second_driver_roi_bbox is not None
    assert second_face_bbox == first_face_bbox
    assert "driver_face_selected_single" in second_tags


def test_offline_pipeline_rejects_low_face_anchor(tmp_path: Path) -> None:
    video_path = tmp_path / "video_low_face.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        face_anchor_model=FakeLowFaceAnchorModel(),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert all(record.driver_roi_bbox is None for record in evidence)
    assert any("driver_face_rejected_low_position" in record.explanation_tags for record in evidence)


def test_offline_pipeline_drops_anchor_when_vehicle_exits_frame(tmp_path: Path) -> None:
    video_path = tmp_path / "video_exit_anchor.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        vehicle_detector=FakeEdgeExitVehicleDetector(),
        face_anchor_model=FakeFaceAnchorModel([True, False, False, False]),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert any("driver_face_dropped_low_visibility" in record.explanation_tags for record in evidence)


def test_offline_pipeline_runs_supporting_models_on_reduced_cadence(tmp_path: Path) -> None:
    video_path = tmp_path / "video_supporting_cadence.mp4"
    _write_video(video_path, frame_count=18)
    face_orientation_model = CountingFaceOrientationModel()
    fatigue_model = CountingFatigueModel(0.4)
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        plate_detector=FakePlateDetector(enabled=False),
        qod_scorer=FakeNoQodScorer(),
        face_orientation_model=face_orientation_model,
        fatigue_model=fatigue_model,
        sample_every_n_frames=1,
        face_orientation_interval_frames=4,
        fatigue_interval_frames=3,
        new_track_boost_seconds=0.0,
        support_promotion_seconds=0.0,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert face_orientation_model.calls < len(events)
    assert fatigue_model.calls < len(events)
    assert any("face_dir:sag" in record.explanation_tags for record in evidence)


def test_offline_pipeline_plate_lock_reduces_plate_and_ocr_calls(tmp_path: Path) -> None:
    video_path = tmp_path / "video_plate_lock.mp4"
    _write_video(video_path, frame_count=18)
    plate_detector = CountingPlateDetector()
    ocr_model = StableOCRModel()
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        qod_scorer=FakeNoQodScorer(),
        plate_detector=plate_detector,
        ocr_model=ocr_model,
        sample_every_n_frames=1,
        ocr_stride=1,
        plate_lock_window_frames=4,
        plate_lock_min_same_text_count=3,
        plate_lock_min_avg_confidence=0.85,
        plate_lock_min_bbox_iou=0.6,
        locked_plate_interval_frames=2,
        locked_ocr_interval_frames=4,
    )
    events, _evidence = pipeline.process_video(video_path)
    assert events
    assert plate_detector.calls < len(events)
    assert ocr_model.calls < len(events)
    assert any(event.plate_text == "34ABC123" for event in events)


def test_offline_pipeline_cabin_cache_reuses_labels_between_inference_steps(tmp_path: Path) -> None:
    video_path = tmp_path / "video_cabin_cache.mp4"
    _write_video(video_path, frame_count=18)
    cabin_detector = CountingCabinObjectDetector("always")
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        plate_detector=FakePlateDetector(enabled=False),
        qod_scorer=FakeNoQodScorer(),
        cabin_object_detector=cabin_detector,
        face_anchor_model=FakeFaceAnchorModel([False]),
        sample_every_n_frames=1,
        cabin_interval_frames=4,
        cabin_cache_ttl_seconds=5.0,
        new_track_boost_seconds=0.0,
        support_promotion_seconds=0.0,
    )
    events, evidence = pipeline.process_video(video_path)
    frames_with_cabin = sum(
        1
        for record in evidence
        if any(obj.label == "cabin:toy" for obj in record.supporting_objects_pre_qod)
    )
    assert events
    assert cabin_detector.calls < len(events)
    assert frames_with_cabin > cabin_detector.calls


def test_offline_pipeline_promotes_supporting_cadence_after_qod(tmp_path: Path) -> None:
    video_path = tmp_path / "video_support_promotion.mp4"
    _write_video(video_path, frame_count=18)
    baseline_orientation_model = CountingFaceOrientationModel()
    baseline_pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        plate_detector=FakePlateDetector(enabled=False),
        qod_scorer=FakeNoQodScorer(),
        face_orientation_model=baseline_orientation_model,
        sample_every_n_frames=1,
        face_orientation_interval_frames=6,
        face_orientation_promotion_interval_frames=2,
        new_track_boost_seconds=0.0,
        support_promotion_seconds=1.5,
    )
    baseline_pipeline.process_video(video_path)

    promoted_orientation_model = CountingFaceOrientationModel()
    promoted_pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("always"),
        face_orientation_model=promoted_orientation_model,
        sample_every_n_frames=1,
        face_orientation_interval_frames=6,
        face_orientation_promotion_interval_frames=2,
        new_track_boost_seconds=0.0,
        support_promotion_seconds=1.5,
    )
    promoted_pipeline.process_video(video_path)

    assert promoted_pipeline.support_promotion_until
    assert promoted_orientation_model.calls > baseline_orientation_model.calls




def test_run_offline_pipeline_writes_outputs(tmp_path: Path) -> None:
    video_path = tmp_path / "video.mp4"
    _write_video(video_path)
    output_dir = tmp_path / "output"
    run_offline_pipeline(video_path, Path("configs/runtime.yaml"), output_dir)
    assert (output_dir / "events.jsonl").exists()
    assert (output_dir / "evidence.jsonl").exists()
    assert (output_dir / "annotated.mp4").exists()
    assert (output_dir / "fatigue_metrics.jsonl").exists()
    assert (output_dir / "scene_geometry.json").exists()
    assert (output_dir / "trajectory_metrics.jsonl").exists()
    assert (output_dir / "speed_metrics.jsonl").exists()


def test_write_annotated_video_creates_mp4(tmp_path: Path) -> None:
    frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(3)]
    output_path = tmp_path / "annotated.mp4"
    write_annotated_video(output_path, frames, fps=12)
    assert output_path.exists()
    assert output_path.stat().st_size > 0
