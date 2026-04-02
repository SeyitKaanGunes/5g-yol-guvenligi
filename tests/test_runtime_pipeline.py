from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pipeline.runtime.components import BehaviorResult, FaceAnchorResult, ObjectDetectionResult, OCRResult
from pipeline.runtime.offline_runner import OfflinePipeline, run_offline_pipeline, write_annotated_video
from pipeline.runtime.qod import QodScorer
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

    def predict_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None or self.mode == "none":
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
        "behavior_model": FakeBehaviorModel("smoking", 0.95),
        "ocr_model": FakeOCRModel(),
        "qod_scorer": QodScorer("configs/qod.yaml"),
        "model_version": "v1.2.0",
        "sample_every_n_frames": 1,
        "behavior_clip_length": 4,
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
        behavior_model=FakeBehaviorModel("phone_call", 0.5),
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
        behavior_model=FakeBehaviorModel("smoking", 0.85),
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
        behavior_model=FakeBehaviorModel("normal", 0.95),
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
        behavior_model=FakeBehaviorModel("normal", 0.4),
        phone_detector=FakePhoneDetector("always"),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert any(event.behavior_label == "phone_call" for event in events)
    assert any("direct_cell_phone" in record.explanation_tags for record in evidence)


def test_offline_pipeline_uses_roboflow_cigarette_for_smoking(tmp_path: Path) -> None:
    video_path = tmp_path / "video_smoking.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        behavior_model=FakeBehaviorModel("normal", 0.2),
        smoking_detector=FakeSmokingDetector("always"),
        phone_detector=FakePhoneDetector("none"),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert any(event.behavior_label == "smoking" for event in events)
    assert any("direct_cigarette" in record.explanation_tags for record in evidence)
    assert any(
        any(obj.label == "cigarette" for obj in record.supporting_objects_pre_qod)
        for record in evidence
    )


def test_offline_pipeline_adds_cabin_supporting_objects_without_changing_behavior(tmp_path: Path) -> None:
    video_path = tmp_path / "video_cabin.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        behavior_model=FakeBehaviorModel("normal", 0.6),
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        cabin_object_detector=FakeCabinObjectDetector("always"),
        face_anchor_model=FakeFaceAnchorModel([False]),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert all(event.behavior_label == "normal" for event in events)
    assert any(
        any(obj.label == "cabin:toy" for obj in record.supporting_objects_pre_qod)
        for record in evidence
    )


def test_offline_pipeline_ignores_tsm_smoking_without_cigarette(tmp_path: Path) -> None:
    video_path = tmp_path / "video_no_smoking.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        behavior_model=FakeBehaviorModel("smoking", 0.95),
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
        behavior_model=FakeBehaviorModel("smoking", 0.8),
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
        behavior_model=FakeBehaviorModel("smoking", 0.95),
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
        behavior_model=FakeBehaviorModel("smoking", 0.95),
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert events
    assert any("driver_face_dropped_low_visibility" in record.explanation_tags for record in evidence)


def test_offline_pipeline_waits_for_full_tsm_clip_before_positive(tmp_path: Path) -> None:
    video_path = tmp_path / "video_clip.mp4"
    _write_video(video_path, frame_count=6)
    behavior_model = FakeCountingBehaviorModel()
    pipeline = _build_pipeline(
        behavior_model=behavior_model,
        smoking_detector=FakeSmokingDetector("none"),
        sample_every_n_frames=1,
        behavior_clip_length=8,
    )
    events, _evidence = pipeline.process_video(video_path)
    assert events
    assert all(event.behavior_label == "normal" for event in events)
    assert behavior_model.calls == 0


def test_offline_pipeline_unsafe_weaving() -> None:
    pipeline = _build_pipeline(
        weaving_direction_changes=1,
        weaving_amplitude_ratio=0.01,
        weaving_net_movement_ratio=0.01,
    )
    triggered = False
    for center_x in [120, 300, 140, 330, 125, 320, 130, 310]:
        track = Track(
            track_id="1",
            bbox=BoundingBox(x_min=int(center_x - 80), y_min=100, x_max=int(center_x + 80), y_max=260),
            center_x=float(center_x),
            center_y=180.0,
        )
        triggered, confidence = pipeline._unsafe_weaving("1", track, 640)
    assert triggered
    assert confidence > 0.0


def test_offline_pipeline_unsafe_weaving_lateral_approach() -> None:
    pipeline = _build_pipeline(
        weaving_direction_changes=99,
        weaving_amplitude_ratio=0.99,
        weaving_net_movement_ratio=0.99,
        weaving_lateral_approach_ratio=0.35,
        weaving_width_growth_ratio=0.60,
        weaving_velocity_sign_changes=2,
    )
    sequence = [
        (540, 120),
        (512, 132),
        (478, 150),
        (448, 170),
        (466, 188),
        (420, 210),
        (380, 238),
        (352, 270),
        (366, 300),
        (318, 338),
        (276, 370),
        (244, 400),
    ]
    triggered = False
    confidence = 0.0
    for center_x, width in sequence:
        track = Track(
            track_id="1",
            bbox=BoundingBox(x_min=int(center_x - (width / 2)), y_min=100, x_max=int(center_x + (width / 2)), y_max=260),
            center_x=float(center_x),
            center_y=180.0,
        )
        triggered, confidence = pipeline._unsafe_weaving("1", track, 640)
    assert triggered
    assert confidence > 0.0


def test_run_offline_pipeline_fails_without_model_artifacts(tmp_path: Path) -> None:
    video_path = tmp_path / "video.mp4"
    _write_video(video_path)
    try:
        run_offline_pipeline(video_path, Path("configs/runtime.yaml"), tmp_path / "models", tmp_path / "output")
    except Exception as exc:  # noqa: BLE001
        assert "agirligi bulunamadi" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Model artefakti eksikken fail-fast bekleniyordu.")


def test_write_annotated_video_creates_mp4(tmp_path: Path) -> None:
    frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(3)]
    output_path = tmp_path / "annotated.mp4"
    write_annotated_video(output_path, frames, fps=12)
    assert output_path.exists()
    assert output_path.stat().st_size > 0
