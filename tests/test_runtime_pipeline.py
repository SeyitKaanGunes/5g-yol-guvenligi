from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from pipeline.runtime.components import (
    BehaviorResult,
    FaceAnchorResult,
    FaceFatigueResult,
    FaceOrientationResult,
    ObjectDetectionResult,
    OCRResult,
    PosePerson,
    SeatbeltClassificationResult,
    VehicleBodyTypeClassifier,
    VehicleBodyTypeResult,
)
from pipeline.runtime.motion_weaving import MotionWeavingResult
import pipeline.runtime.offline_runner as offline_runner
from pipeline.runtime.offline_runner import OfflinePipeline, RuntimeModelCache, run_live_replay_pipeline, run_offline_pipeline, write_annotated_video
from pipeline.runtime.qod import QodScorer
from pipeline.runtime.speed_gates import SpeedGate, SpeedGateMetrics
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


class FakeMotorcycleDetector(FakeVehicleDetector):
    def predict(self, frame):  # noqa: ANN001
        detections = super().predict(frame)
        for detection in detections:
            detection.vehicle_label = "motorcycle"
        return detections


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


class FakeFadingFaceAnchorModel:
    """First call: confident face; later calls: same face at low confidence."""

    def __init__(self) -> None:
        self.index = 0

    def detect_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return []
        width = roi_bbox.x_max - roi_bbox.x_min
        confidence = 0.9 if self.index == 0 else 0.30
        self.index += 1
        return [
            FaceAnchorResult(
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min + int(width * 0.62),
                    y_min=roi_bbox.y_min + 12,
                    x_max=min(roi_bbox.x_max, roi_bbox.x_min + int(width * 0.82)),
                    y_max=min(roi_bbox.y_max, roi_bbox.y_min + 52),
                ),
                confidence=confidence,
            )
        ]


class FakeExitContinuityFaceAnchorModel:
    """First call: face right of center; second call: face shifted left (exit)."""

    def __init__(self) -> None:
        self.index = 0

    def detect_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return []
        boxes = [
            BoundingBox(x_min=502, y_min=105, x_max=539, y_max=145),
            BoundingBox(x_min=470, y_min=105, x_max=505, y_max=145),
        ]
        bbox = boxes[min(self.index, 1)]
        self.index += 1
        return [FaceAnchorResult(bbox=bbox, confidence=0.9)]


def _pose_keypoints(*, wrist_xy, ear_xy=(205.0, 100.0), ear2_xy=(170.0, 100.0)):
    """Build COCO-17 keypoints with right ear/wrist set, others low confidence."""
    kp = np.zeros((17, 3), dtype=float)
    kp[3] = [ear2_xy[0], ear2_xy[1], 0.9]   # left ear
    kp[4] = [ear_xy[0], ear_xy[1], 0.9]     # right ear
    kp[10] = [wrist_xy[0], wrist_xy[1], 0.9]  # right wrist
    return kp


class FakePoseHandToEar:
    """Right wrist next to the right ear -> a calling gesture."""

    def predict_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return []
        kp = _pose_keypoints(wrist_xy=(208.0, 112.0))
        box = BoundingBox(x_min=150, y_min=80, x_max=240, y_max=300)
        return [PosePerson(keypoints=kp, box=box, confidence=0.9)]


class FakePoseHandDown:
    """Right wrist far below the ear (lap) -> not a calling gesture."""

    def predict_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return []
        kp = _pose_keypoints(wrist_xy=(205.0, 260.0))
        box = BoundingBox(x_min=150, y_min=80, x_max=240, y_max=300)
        return [PosePerson(keypoints=kp, box=box, confidence=0.9)]


class FakeLowThreshCigDetector:
    """Returns a cigarette box at a fixed confidence inside any ROI."""

    def __init__(self, confidence: float = 0.5) -> None:
        self.confidence = confidence

    def predict_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return []
        return [
            ObjectDetectionResult(
                label="cigarette",
                confidence=self.confidence,
                bbox=BoundingBox(
                    x_min=roi_bbox.x_min,
                    y_min=roi_bbox.y_min,
                    x_max=min(roi_bbox.x_max, roi_bbox.x_min + 6),
                    y_max=min(roi_bbox.y_max, roi_bbox.y_min + 6),
                ),
            )
        ]


def _pose_person_with_nose():
    kp = np.zeros((17, 3), dtype=float)
    kp[3] = [170.0, 100.0, 0.9]   # left ear
    kp[4] = [205.0, 100.0, 0.9]   # right ear
    kp[0] = [188.0, 108.0, 0.9]   # nose
    return PosePerson(keypoints=kp, box=BoundingBox(x_min=150, y_min=80, x_max=240, y_max=300), confidence=0.9)


def test_smoking_pose_mouth_detects_and_accumulates() -> None:
    pipeline = _build_pipeline(
        pose_estimator=FakePoseHandToEar(),
        pose_cig_detector=FakeLowThreshCigDetector(0.5),
        pose_smoking_settings={"cig_threshold": 0.25, "required_hits": 2, "window_frames": 5},
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    driver = _pose_person_with_nose()
    assert pipeline._smoking_gesture_from_driver(driver, frame) is True
    assert pipeline._update_smoking_pose_evidence("1", True) is False
    assert pipeline._update_smoking_pose_evidence("1", True) is True


def test_smoking_pose_below_threshold_no_hit() -> None:
    pipeline = _build_pipeline(
        pose_estimator=FakePoseHandToEar(),
        pose_cig_detector=FakeLowThreshCigDetector(0.18),
        pose_smoking_settings={"cig_threshold": 0.25, "required_hits": 2, "window_frames": 5},
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    assert pipeline._smoking_gesture_from_driver(_pose_person_with_nose(), frame) is False


def test_smoking_pose_disabled_without_detector() -> None:
    pipeline = _build_pipeline()
    assert pipeline.pose_smoking_enabled is False
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    assert pipeline._smoking_gesture_from_driver(_pose_person_with_nose(), frame) is False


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


class FakeSeatbeltClassifier:
    def __init__(self, labels: list[str | None] | None = None, confidence: float = 0.82) -> None:
        self.labels = labels or ["seatbelt:present"]
        self.confidence = confidence
        self.index = 0
        self.calls: list[BoundingBox] = []

    def predict_roi(self, _frame, roi_bbox):  # noqa: ANN001
        if roi_bbox is None:
            return None
        self.calls.append(roi_bbox)
        label = self.labels[min(self.index, len(self.labels) - 1)]
        self.index += 1
        if label is None:
            return None
        return SeatbeltClassificationResult(
            label=label,
            confidence=self.confidence,
            bbox=roi_bbox,
            scores={label.replace("seatbelt:", ""): self.confidence},
        )


class FakeVehicleTypeClassifier:
    def __init__(self, vehicle_type: str = "sedan", display_label: str = "Sedan") -> None:
        self.vehicle_type = vehicle_type
        self.display_label = display_label
        self.calls = 0

    def predict_vehicle(self, _frame, vehicle_bbox, *, coarse_label, coarse_confidence=None):  # noqa: ANN001
        self.calls += 1
        if vehicle_bbox is None:
            return VehicleBodyTypeResult(
                vehicle_type=coarse_label,
                confidence=coarse_confidence,
                display_label=str(coarse_label).title() if coarse_label else None,
                model_name="yolo-coco",
            )
        return VehicleBodyTypeResult(
            vehicle_type=self.vehicle_type,
            confidence=0.91,
            display_label=self.display_label,
            model_name="test-body-style",
        )


class FakeHelmetDetector:
    def __init__(self, labels: list[str] | None = None, confidence: float = 0.88) -> None:
        self.labels = labels or ["helmet:absent"]
        self.confidence = confidence
        self.index = 0
        self.calls: list[BoundingBox] = []

    def predict_vehicle(self, _frame, vehicle_bbox):  # noqa: ANN001
        if vehicle_bbox is None:
            return []
        self.calls.append(vehicle_bbox)
        label = self.labels[min(self.index, len(self.labels) - 1)]
        self.index += 1
        return [
            ObjectDetectionResult(
                label=label,
                confidence=self.confidence,
                bbox=BoundingBox(
                    x_min=vehicle_bbox.x_min + 20,
                    y_min=vehicle_bbox.y_min + 20,
                    x_max=min(vehicle_bbox.x_max, vehicle_bbox.x_min + 60),
                    y_max=min(vehicle_bbox.y_max, vehicle_bbox.y_min + 60),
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


def _speed_metric_at(image_x: float, *, speed_kmh: float = 18.0) -> SpeedGateMetrics:
    return SpeedGateMetrics(
        valid=True,
        speed_valid=True,
        speed_status="valid",
        calibration_confidence=0.80,
        image_point=(image_x, 200.0),
        image_trail=[],
        world_point_m=(0.0, 0.0),
        heading_deg=None,
        speed_kmh=speed_kmh,
        gate_id=1,
        trajectory_reason=None,
    )


def _weaving_result(*signals: str) -> MotionWeavingResult:
    return MotionWeavingResult(active=True, signals=signals or ("lateral_oscillation",))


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


def test_offline_pipeline_emits_vehicle_body_type(tmp_path: Path) -> None:
    video_path = tmp_path / "video_vehicle_type.mp4"
    _write_video(video_path)
    classifier = FakeVehicleTypeClassifier("sedan", "Sedan")
    pipeline = _build_pipeline(
        vehicle_type_classifier=classifier,
        vehicle_type_run_interval_frames=1,
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
    )
    events, _evidence = pipeline.process_video(video_path)
    assert events
    assert classifier.calls > 0
    assert any(event.vehicle_type == "sedan" for event in events)
    assert any(event.vehicle_type_label == "Sedan" for event in events)
    assert any(event.vehicle_type_model == "test-body-style" for event in events)


def test_vehicle_body_type_parser_sanitizes_model_label() -> None:
    assert VehicleBodyTypeClassifier._body_type_from_label("Ford Edge SUV 2012") == "suv"
    assert VehicleBodyTypeClassifier._body_type_from_label("Volkswagen Golf Hatchback 2012") == "hatchback"
    assert VehicleBodyTypeClassifier._body_type_from_label("Ford F-150 Regular Cab 2012") == "pickup"
    assert VehicleBodyTypeClassifier._body_type_from_label("Chevrolet Sonic Sedan 2012") == "sedan"


def test_vehicle_body_type_scores_aggregate_style_labels() -> None:
    class FakeScores:
        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return [0.40, 0.20, 0.15, 0.10]

    classifier = VehicleBodyTypeClassifier("unused", enabled=False)
    classifier.model = type(
        "Model",
        (),
        {
            "config": type(
                "Config",
                (),
                {
                    "id2label": {
                        0: "Buick Regal GS 2012",
                        1: "Ford Edge SUV 2012",
                        2: "Honda Accord Sedan 2012",
                        3: "Tesla Model S Sedan 2012",
                    },
                },
            )(),
        },
    )()

    body_scores = classifier._body_type_scores(FakeScores())

    assert round(body_scores["sedan"], 2) == 0.25
    assert round(body_scores["suv"], 2) == 0.20
    assert max(body_scores.items(), key=lambda item: item[1])[0] == "sedan"


def test_vehicle_body_type_scores_use_class_id_label_table(tmp_path: Path) -> None:
    class FakeScores:
        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return [0.30, 0.25, 0.20, 0.05]

    labels_path = tmp_path / "vehicle_body_type_labels.csv"
    labels_path.write_text(
        "\n".join(
            [
                "global_class_id,class_name,make,model,model_year,body_type,source,confidence,raw_source",
                "0,Acura Cl 1997,Acura,Cl,1997,coupe,manual_override,1.00,",
                "1,Ford Edge 2005,Ford,Edge,2005,suv,manual_override,1.00,",
                "2,Chevrolet Cavalier 2006,Chevrolet,Cavalier,2006,sedan,manual_override,1.00,",
                "3,Polaris Slingshot 2015,Polaris,Slingshot,2015,motorcycle,manual_override,1.00,",
            ]
        ),
        encoding="utf-8",
    )
    classifier = VehicleBodyTypeClassifier("unused", enabled=False, body_type_labels_path=labels_path)
    classifier.model = type(
        "Model",
        (),
        {
            "config": type(
                "Config",
                (),
                {"id2label": {0: "Acura Cl 1997", 1: "Ford Edge 2005", 2: "Chevrolet Cavalier 2006", 3: "Polaris Slingshot 2015"}},
            )(),
        },
    )()

    body_scores = classifier._body_type_scores(FakeScores())

    assert round(body_scores["coupe"], 2) == 0.30
    assert round(body_scores["suv"], 2) == 0.25
    assert round(body_scores["sedan"], 2) == 0.20
    assert round(body_scores["motorcycle"], 2) == 0.05


def test_vehicle_body_type_uses_coarse_truck_fallback_for_low_confidence() -> None:
    classifier = VehicleBodyTypeClassifier(
        "unused",
        enabled=False,
        coarse_truck_fallback_max_confidence=0.45,
    )

    assert classifier._should_use_coarse_truck_fallback("truck", 0.30)
    assert not classifier._should_use_coarse_truck_fallback("truck", 0.60)
    assert not classifier._should_use_coarse_truck_fallback("car", 0.30)


def test_seatbelt_torso_roi_keeps_shoulder_and_lower_torso_context() -> None:
    pipeline = _build_pipeline(
        seatbelt_classifier=FakeSeatbeltClassifier(),
        seatbelt_roi_expand_ratio=0.0,
        seatbelt_torso_top_ratio=0.0,
        seatbelt_torso_bottom_ratio=2.5,
    )
    driver_roi = BoundingBox(x_min=180, y_min=90, x_max=300, y_max=240)
    face_bbox = BoundingBox(x_min=215, y_min=100, x_max=255, y_max=142)
    vehicle_bbox = BoundingBox(x_min=120, y_min=70, x_max=340, y_max=500)
    roi = pipeline._seatbelt_torso_roi(driver_roi, face_bbox, vehicle_bbox, (520, 640, 3))
    assert roi is not None
    assert roi.x_min == driver_roi.x_min
    assert roi.x_max == driver_roi.x_max
    assert roi.y_min == driver_roi.y_min
    assert roi.y_max == driver_roi.y_min + int(round((driver_roi.y_max - driver_roi.y_min) * 2.5))


def test_seatbelt_smoothing_requires_multiple_hits() -> None:
    pipeline = _build_pipeline(
        seatbelt_classifier=FakeSeatbeltClassifier(),
        seatbelt_required_hits=2,
        seatbelt_window_frames=4,
    )
    bbox = BoundingBox(x_min=10, y_min=20, x_max=80, y_max=120)
    result = SeatbeltClassificationResult(
        label="seatbelt:absent",
        confidence=0.84,
        bbox=bbox,
        scores={"no_seatbelt": 0.84},
    )
    first_label, _first_boxes, first_records, _first_conf = pipeline._update_seatbelt_evidence("1", result)
    second_label, second_boxes, second_records, _second_conf = pipeline._update_seatbelt_evidence("1", result)
    assert first_label == "seatbelt:unknown"
    assert first_records[0].label == "seatbelt:unknown"
    assert second_label == "seatbelt:absent"
    assert second_boxes[0].label == "seatbelt:absent"
    assert second_records[0].label == "seatbelt:absent"


def test_seatbelt_present_confirmation_overrides_absent() -> None:
    pipeline = _build_pipeline(
        seatbelt_classifier=FakeSeatbeltClassifier(),
        seatbelt_required_hits=2,
        seatbelt_window_frames=4,
    )
    bbox = BoundingBox(x_min=10, y_min=20, x_max=80, y_max=120)
    absent = SeatbeltClassificationResult(
        label="seatbelt:absent",
        confidence=0.84,
        bbox=bbox,
        scores={"no_seatbelt": 0.84},
    )
    present = SeatbeltClassificationResult(
        label="seatbelt:present",
        confidence=0.90,
        bbox=bbox,
        scores={"seatbelt": 0.90},
    )
    pipeline._update_seatbelt_evidence("1", absent)
    label, _boxes, _records, _conf = pipeline._update_seatbelt_evidence("1", absent)
    assert label == "seatbelt:absent"

    label, boxes, records, conf = pipeline._update_seatbelt_evidence("1", present)
    assert label == "seatbelt:present"
    assert boxes[0].label == "seatbelt:present"
    assert records[0].label == "seatbelt:present"

    label, boxes, records, conf = pipeline._update_seatbelt_evidence("1", absent)
    assert label == "seatbelt:present"
    assert boxes == []
    assert records == []
    assert conf == 0.0


def test_offline_pipeline_emits_seatbelt_supporting_signal(tmp_path: Path) -> None:
    video_path = tmp_path / "video_seatbelt.mp4"
    _write_video(video_path)
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        seatbelt_classifier=FakeSeatbeltClassifier(["seatbelt:present"]),
        seatbelt_required_hits=2,
        seatbelt_window_frames=4,
        seatbelt_run_interval_frames=1,
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert any("seatbelt:present" in event.derived_labels for event in events)
    assert all(event.behavior_label == "normal" for event in events)
    assert any("seatbelt_classifier" in record.explanation_tags for record in evidence)
    assert any(
        obj.label == "seatbelt:present"
        for record in evidence
        for obj in record.supporting_objects_post_qod
    )


def test_offline_pipeline_runs_helmet_only_for_motorcycle_tracks(tmp_path: Path) -> None:
    video_path = tmp_path / "video_helmet.mp4"
    _write_video(video_path)
    seatbelt_classifier = FakeSeatbeltClassifier(["seatbelt:present"])
    helmet_detector = FakeHelmetDetector(["helmet:absent"])
    pipeline = _build_pipeline(
        vehicle_detector=FakeMotorcycleDetector("motorcycle"),
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        seatbelt_classifier=seatbelt_classifier,
        helmet_detector=helmet_detector,
        helmet_required_hits=2,
        helmet_window_frames=5,
        helmet_run_interval_frames=1,
        sample_every_n_frames=1,
    )
    events, evidence = pipeline.process_video(video_path)
    assert any("helmet:absent" in event.derived_labels for event in events)
    assert all(not any(label.startswith("seatbelt:") for label in event.derived_labels) for event in events)
    assert all(event.behavior_label == "normal" for event in events)
    assert seatbelt_classifier.calls == []
    assert helmet_detector.calls
    assert any("helmet_detector" in record.explanation_tags for record in evidence)
    assert any(
        obj.label == "helmet:absent"
        for record in evidence
        for obj in record.supporting_objects_post_qod
    )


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


def test_phone_and_smoking_confirmations_persist_after_missed_frame() -> None:
    pipeline = _build_pipeline(
        phone_required_hits=2,
        phone_window_frames=3,
        smoking_required_hits=2,
        smoking_window_frames=3,
    )
    bbox = BoundingBox(x_min=10, y_min=20, x_max=80, y_max=120)
    phone_box = ObjectDetectionResult(label="cell phone", confidence=0.90, bbox=bbox)
    smoke_box = ObjectDetectionResult(label="cigarette", confidence=0.90, bbox=bbox)

    phone_hit, _records, _conf = pipeline._update_phone_evidence("1", [phone_box])
    assert phone_hit is False
    phone_hit, _records, _conf = pipeline._update_phone_evidence("1", [phone_box])
    assert phone_hit is True
    phone_hit, records, conf = pipeline._update_phone_evidence("1", [])
    assert phone_hit is True
    assert records == []
    assert conf == 0.0

    smoking_hit, records, _conf = pipeline._update_smoking_evidence("1", [smoke_box])
    assert smoking_hit is False
    assert records == []
    smoking_hit, records, _conf = pipeline._update_smoking_evidence("1", [smoke_box])
    assert smoking_hit is True
    assert records[0].label == "cigarette"
    smoking_hit, records, conf = pipeline._update_smoking_evidence("1", [])
    assert smoking_hit is True
    assert records == []
    assert conf == 0.0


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


def test_cabin_label_specific_stability_overrides_global_gate() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=10, y_min=10, x_max=150, y_max=110)

    strict = _build_pipeline(
        cabin_object_detector=FakeCabinObjectDetector("always"),
        cabin_min_stable_frames=3,
    )
    strict_boxes, strict_records = strict._detect_cabin_supporting_objects(
        track_id="1",
        frame=frame,
        vehicle_bbox=vehicle_bbox,
        face_anchor_bbox=None,
        driver_roi_bbox=None,
        phone_search_roi=None,
        mouth_roi=None,
        phone_boxes=[],
        cigarette_boxes=[],
        seen_label_keys=set(),
    )
    assert strict_boxes == []
    assert strict_records == []

    override = _build_pipeline(
        cabin_object_detector=FakeCabinObjectDetector("always"),
        cabin_min_stable_frames=3,
        cabin_label_min_stable_frames={"cabin:toy": 1},
    )
    boxes, records = override._detect_cabin_supporting_objects(
        track_id="1",
        frame=frame,
        vehicle_bbox=vehicle_bbox,
        face_anchor_bbox=None,
        driver_roi_bbox=None,
        phone_search_roi=None,
        mouth_roi=None,
        phone_boxes=[],
        cigarette_boxes=[],
        seen_label_keys=set(),
    )
    assert [box.label for box in boxes] == ["cabin:toy"]
    assert [record.label for record in records] == ["cabin:toy"]


def test_cabin_cache_reprojects_boxes_to_current_vehicle_bbox() -> None:
    pipeline = _build_pipeline()
    previous_vehicle = BoundingBox(x_min=100, y_min=100, x_max=300, y_max=300)
    current_vehicle = BoundingBox(x_min=200, y_min=130, x_max=500, y_max=430)
    original_box = ObjectDetectionResult(
        label="cabin:toy",
        confidence=0.42,
        bbox=BoundingBox(x_min=150, y_min=220, x_max=210, y_max=260),
    )

    cache = pipeline._make_cabin_cache([original_box], previous_vehicle, expires_at_ms=2000)
    boxes, records = pipeline._project_cabin_cache(cache, current_vehicle)

    assert len(boxes) == 1
    assert boxes[0].bbox == BoundingBox(x_min=275, y_min=310, x_max=365, y_max=370)
    assert records[0].bbox == boxes[0].bbox
    assert boxes[0].bbox != original_box.bbox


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


def test_offline_pipeline_marks_dangerous_driving_from_speed_plus_weaving_only() -> None:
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
        attention_off_center=False,
        fatigue_metrics=None,
        kinematic_metrics=high_confidence_warming_speed,
        supporting_objects=[],
        weaving_result=_weaving_result(),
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
    labels_from_attention_only = pipeline._build_derived_labels(
        behavior_label="normal",
        face_orientation_label="sag",
        attention_off_center=True,
        fatigue_metrics=None,
        kinematic_metrics=valid_speed,
        supporting_objects=[],
    )
    assert "driver_attention_off_center" in labels_from_attention_only
    assert "dangerous_driving" not in labels_from_attention_only

    labels_from_cabin_only = pipeline._build_derived_labels(
        behavior_label="normal",
        face_orientation_label=None,
        attention_off_center=False,
        fatigue_metrics=None,
        kinematic_metrics=valid_speed,
        supporting_objects=[
            ObjectDetectionResult(
                label="cabin:toy",
                confidence=0.42,
                bbox=BoundingBox(x_min=10, y_min=10, x_max=40, y_max=40),
            )
        ],
    )
    assert "cabin_distraction_present" in labels_from_cabin_only
    assert "dangerous_driving" not in labels_from_cabin_only

    labels_with_weaving = pipeline._build_derived_labels(
        behavior_label="normal",
        face_orientation_label="sag",
        attention_off_center=True,
        fatigue_metrics=None,
        kinematic_metrics=valid_speed,
        supporting_objects=[],
        weaving_result=_weaving_result(),
    )
    assert "dangerous_driving" in labels_with_weaving


def test_attention_off_center_requires_sustained_yaw() -> None:
    pipeline = _build_pipeline(attention_min_duration_s=0.7)

    assert pipeline._update_attention_off_center("1", "sag", 1000) is False
    assert pipeline._update_attention_off_center("1", "sag", 1500) is False
    assert pipeline._update_attention_off_center("1", "sag", 1700) is True
    assert pipeline._update_attention_off_center("1", "on", 1800) is False
    assert pipeline._update_attention_off_center("1", "sag", 1900) is False


def test_explanation_tags_add_attention_only_after_sustain_gate() -> None:
    pipeline = _build_pipeline()

    raw_face_tags = pipeline._build_explanation_tags(
        behavior_label="normal",
        qod_reason="none",
        driver_anchor_tags=[],
        face_orientation_label="sag",
        attention_off_center=False,
        fatigue_metrics=None,
        kinematic_metrics=None,
        direct_phone=False,
        direct_cigarette=False,
        inactive_present=False,
    )
    assert "face_dir:sag" in raw_face_tags
    assert "driver_attention_off_center" not in raw_face_tags

    sustained_tags = pipeline._build_explanation_tags(
        behavior_label="normal",
        qod_reason="none",
        driver_anchor_tags=[],
        face_orientation_label="sag",
        attention_off_center=True,
        fatigue_metrics=None,
        kinematic_metrics=None,
        direct_phone=False,
        direct_cigarette=False,
        inactive_present=False,
    )
    assert "driver_attention_off_center" in sustained_tags


def test_dangerous_driving_sustain_gate_requires_duration() -> None:
    pipeline = _build_pipeline(dangerous_min_duration_s=0.7)
    labels = ["normal", "dangerous_driving", "speed_kmh:18.0"]

    assert pipeline._apply_dangerous_sustain_gate("1", labels, 1000) == ["normal", "speed_kmh:18.0"]
    assert pipeline._apply_dangerous_sustain_gate("1", labels, 1500) == ["normal", "speed_kmh:18.0"]
    assert pipeline._apply_dangerous_sustain_gate("1", labels, 1700) == labels
    assert pipeline._apply_dangerous_sustain_gate("1", ["normal"], 1800) == ["normal"]
    assert pipeline._apply_dangerous_sustain_gate("1", labels, 1900) == ["normal", "speed_kmh:18.0"]


def test_explanation_tags_mark_weaving_motion() -> None:
    pipeline = _build_pipeline()

    tags = pipeline._build_explanation_tags(
        behavior_label="normal",
        qod_reason="none",
        driver_anchor_tags=[],
        face_orientation_label=None,
        attention_off_center=False,
        fatigue_metrics=None,
        kinematic_metrics=_speed_metric_at(100.0, speed_kmh=18.0),
        direct_phone=False,
        direct_cigarette=False,
        inactive_present=False,
        weaving_result=_weaving_result("rapid_swerving"),
    )

    assert "trajectory:weaving" in tags
    assert "trajectory:weaving:rapid_swerving" in tags


def test_explanation_tags_do_not_mark_weaving_below_speed_gate() -> None:
    pipeline = _build_pipeline()

    tags = pipeline._build_explanation_tags(
        behavior_label="normal",
        qod_reason="none",
        driver_anchor_tags=[],
        face_orientation_label=None,
        attention_off_center=False,
        fatigue_metrics=None,
        kinematic_metrics=_speed_metric_at(100.0, speed_kmh=8.0),
        direct_phone=False,
        direct_cigarette=False,
        inactive_present=False,
        weaving_result=_weaving_result(),
    )

    assert "trajectory:weaving" not in tags


def test_build_derived_labels_emits_phone_and_smoking_together() -> None:
    pipeline = _build_pipeline()
    # phone_call is the single primary behavior chosen by _final_behavior, but
    # smoking was independently confirmed (pose mouth-ROI cigarette); both must
    # land in derived_labels because the two violations can co-occur.
    labels = pipeline._build_derived_labels(
        behavior_label="phone_call",
        face_orientation_label=None,
        fatigue_metrics=None,
        kinematic_metrics=None,
        supporting_objects=[],
        also_smoking=True,
    )
    assert "phone_call" in labels
    assert "smoking" in labels

    # without the flag only the single primary behavior is present
    labels_phone_only = pipeline._build_derived_labels(
        behavior_label="phone_call",
        face_orientation_label=None,
        fatigue_metrics=None,
        kinematic_metrics=None,
        supporting_objects=[],
    )
    assert labels_phone_only == ["phone_call"]


def test_phone_primary_suppresses_attention_support_label() -> None:
    pipeline = _build_pipeline()

    phone_labels = pipeline._build_derived_labels(
        behavior_label="phone_call",
        face_orientation_label="sag",
        attention_off_center=True,
        fatigue_metrics=None,
        kinematic_metrics=None,
        supporting_objects=[],
    )
    assert "phone_call" in phone_labels
    assert "driver_attention_off_center" not in phone_labels

    smoking_labels = pipeline._build_derived_labels(
        behavior_label="smoking",
        face_orientation_label="sag",
        attention_off_center=True,
        fatigue_metrics=None,
        kinematic_metrics=None,
        supporting_objects=[],
    )
    assert "smoking" in smoking_labels
    assert "driver_attention_off_center" in smoking_labels


def test_phone_primary_suppresses_attention_explanation_tag() -> None:
    pipeline = _build_pipeline()

    tags = pipeline._build_explanation_tags(
        behavior_label="phone_call",
        qod_reason="none",
        driver_anchor_tags=[],
        face_orientation_label="sag",
        attention_off_center=True,
        fatigue_metrics=None,
        kinematic_metrics=None,
        direct_phone=True,
        direct_cigarette=False,
        inactive_present=False,
    )

    assert "face_dir:sag" in tags
    assert "direct_cell_phone" in tags
    assert "driver_attention_off_center" not in tags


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


def test_offline_pipeline_keeps_confirmed_phone_after_driver_anchor_drop(tmp_path: Path) -> None:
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
    assert all(
        event.behavior_label == "phone_call"
        for event, record in zip(events[1:], evidence[1:], strict=False)
        if record.driver_roi_bbox is None
    )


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


def test_offline_pipeline_keeps_face_near_edge_when_iou_gate_would_reject_all() -> None:
    pipeline = _build_pipeline(face_anchor_model=FakeFaceAnchorModel([True, True]))
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    centered_bbox = BoundingBox(x_min=120, y_min=90, x_max=320, y_max=270)
    first_roi, first_face, _conf, _tags, _ratio = pipeline._resolve_driver_anchor("1", frame, centered_bbox)
    assert first_roi is not None
    assert first_face is not None
    exiting_bbox = BoundingBox(x_min=400, y_min=90, x_max=640, y_max=270)
    second_roi, second_face, _conf2, tags, _ratio2 = pipeline._resolve_driver_anchor("1", frame, exiting_bbox)
    assert second_roi is not None
    assert second_face is not None
    assert "driver_face_edge_iou_fallback" in tags


def test_phone_pose_gesture_detects_hand_to_ear_and_accumulates() -> None:
    pipeline = _build_pipeline(
        pose_estimator=FakePoseHandToEar(),
        pose_phone_settings={
            "wrist_ear_ratio": 0.85,
            "raised_margin": 1.0,
            "same_side_only": True,
            "required_hits": 2,
            "window_frames": 12,
        },
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=120, y_min=70, x_max=320, y_max=320)
    hit = pipeline._phone_pose_hit(frame, vehicle_bbox, None)
    assert hit is True
    assert pipeline._update_phone_pose_evidence("1", hit) is False  # 1 hit < required 2
    assert pipeline._update_phone_pose_evidence("1", pipeline._phone_pose_hit(frame, vehicle_bbox, None)) is True


def test_phone_pose_gesture_ignores_hand_down() -> None:
    pipeline = _build_pipeline(
        pose_estimator=FakePoseHandDown(),
        pose_phone_settings={"wrist_ear_ratio": 0.85, "raised_margin": 1.0, "same_side_only": True},
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=120, y_min=70, x_max=320, y_max=320)
    assert pipeline._phone_pose_hit(frame, vehicle_bbox, None) is False


def test_phone_pose_disabled_without_estimator() -> None:
    pipeline = _build_pipeline()
    assert pipeline.pose_phone_enabled is False
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=120, y_min=70, x_max=320, y_max=320)
    assert pipeline._phone_pose_hit(frame, vehicle_bbox, None) is False


def test_offline_pipeline_rescues_low_confidence_face_with_continuity() -> None:
    pipeline = _build_pipeline(face_anchor_model=FakeFadingFaceAnchorModel())
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=120, y_min=90, x_max=320, y_max=270)
    first_roi, first_face, _conf, _tags, _ratio = pipeline._resolve_driver_anchor("1", frame, vehicle_bbox)
    assert first_roi is not None
    assert first_face is not None
    second_roi, second_face, second_conf, tags, _ratio2 = pipeline._resolve_driver_anchor("1", frame, vehicle_bbox)
    assert second_roi is not None
    assert second_face is not None
    assert second_conf == 0.30
    assert "driver_face_rescued_low_confidence" in tags


def test_offline_pipeline_skips_rescue_without_previous_face() -> None:
    pipeline = _build_pipeline(face_anchor_model=FakeFadingFaceAnchorModel())
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    vehicle_bbox = BoundingBox(x_min=120, y_min=90, x_max=320, y_max=270)
    pipeline.face_anchor_model.index = 1
    roi, face, _conf, tags, _ratio = pipeline._resolve_driver_anchor("1", frame, vehicle_bbox)
    assert roi is None
    assert face is None
    assert "driver_face_rescued_low_confidence" not in tags


def test_offline_pipeline_keeps_single_face_via_edge_continuity() -> None:
    pipeline = _build_pipeline(face_anchor_model=FakeExitContinuityFaceAnchorModel())
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    first_roi, first_face, _conf, _tags, _ratio = pipeline._resolve_driver_anchor(
        "1", frame, BoundingBox(x_min=380, y_min=90, x_max=580, y_max=270)
    )
    assert first_roi is not None
    assert first_face is not None
    second_roi, second_face, _conf2, tags, _ratio2 = pipeline._resolve_driver_anchor(
        "1", frame, BoundingBox(x_min=440, y_min=90, x_max=640, y_max=270)
    )
    assert second_roi is not None
    assert second_face is not None
    assert "driver_face_selected_edge_continuity" in tags


def test_offline_pipeline_anchor_validity_trusts_confident_face_on_low_visibility() -> None:
    pipeline = _build_pipeline()
    roi = BoundingBox(x_min=10, y_min=10, x_max=50, y_max=50)
    assert pipeline._anchor_validity(roi, 1.0, None) == (True, None)
    valid, tag = pipeline._anchor_validity(roi, 0.7, 0.9)
    assert valid
    assert tag == "driver_face_low_visibility_override"
    valid, tag = pipeline._anchor_validity(roi, 0.7, 0.3)
    assert not valid
    assert tag is None
    assert pipeline._anchor_validity(None, 1.0, 0.9) == (False, None)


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


def test_pipeline_suppresses_speed_above_configured_sanity_limit(monkeypatch) -> None:
    def fake_speed_update(*_args, **_kwargs) -> SpeedGateMetrics:  # noqa: ANN002, ANN003
        return SpeedGateMetrics(
            valid=True,
            speed_valid=True,
            speed_status="valid",
            calibration_confidence=0.85,
            image_point=(10, 20),
            image_trail=[(10, 20)],
            world_point_m=(0.0, 5.0),
            heading_deg=0.0,
            speed_kmh=42.0,
            gate_id=2,
            trajectory_reason=None,
        )

    monkeypatch.setattr(offline_runner, "update_track_speed_gates", fake_speed_update)
    pipeline = _build_pipeline(
        scene_calibration=offline_runner.SceneCalibration(
            ready=True,
            confidence=0.85,
            reason="ok",
            sampled_frames=8,
            track_point_count=8,
            stripe_count=3,
            track_longitudinal_min_m=0.0,
            track_longitudinal_max_m=9.0,
        ),
        max_valid_speed_kmh=30.0,
    )
    pipeline.speed_gates = [
        SpeedGate(gate_id=0, longitudinal_m=0.0, image_point=(0.0, 0.0)),
        SpeedGate(gate_id=1, longitudinal_m=3.0, image_point=(0.0, 3.0)),
        SpeedGate(gate_id=2, longitudinal_m=6.0, image_point=(0.0, 6.0)),
    ]

    metrics = pipeline._predict_kinematics(
        track_id="1",
        vehicle_bbox=BoundingBox(x_min=0, y_min=0, x_max=20, y_max=20),
        timestamp_ms=1000,
    )

    assert metrics.valid is True
    assert metrics.speed_valid is False
    assert metrics.speed_status == "suppressed_low_reliability"
    assert metrics.speed_kmh is None
    assert metrics.gate_id is None
    assert pipeline.kinematics_state["1"].smoothed_speed_kmh is None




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


def test_runtime_model_cache_reuses_heavy_models_and_scene_calibration(monkeypatch, tmp_path: Path) -> None:
    calls = Counter()
    pipelines: list[object] = []

    class FakeCalibration:
        def to_dict(self) -> dict[str, object]:
            return {"ready": True, "confidence": 0.9, "reason": "test"}

    class FakeQodScorer:
        def __init__(self, _config_path: str) -> None:
            calls["QodScorer"] += 1

    class FakeModel:
        def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            calls[type(self).__name__] += 1

    class FakePipeline:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs
            self.scene_calibration = kwargs["scene_calibration"]
            self.fatigue_metrics = []
            self.trajectory_metrics = []
            self.speed_metrics = []
            self.annotated_frames = []
            pipelines.append(self)

        def process_video(self, *_args, **_kwargs):  # noqa: ANN002, ANN003
            return [], []

    def fake_config(_path: Path) -> dict[str, object]:
        model_path = tmp_path / "model.pt"
        model_path.write_bytes(b"model")
        return {
            "version": "test",
            "tracker_backend": "bytetrack",
            "ocr_backend": "paddleocr_onnx",
            "qod_config": "qod.yaml",
            "pipeline": {
                "sample_every_n_frames": 4,
                "max_analyzed_tracks_per_frame": 1,
                "ocr_stride": 1,
                "low_quality": {"width": 320, "height": 180},
                "high_quality": {"width": 640, "height": 360},
            },
            "vehicle_detector": {"model_path": str(model_path), "score_threshold": 0.1, "class_names": ["car"], "image_size": 320},
            "plate_detector": {"model_path": str(model_path), "score_threshold": 0.1, "image_size": 320},
            "driver_anchor": {
                "model_path": str(model_path),
                "min_confidence": 0.1,
                "image_size": 320,
                "hold_frames": 1,
                "min_vehicle_visible_ratio": 0.0,
                "face_search_top_offset_ratio": 0.0,
                "face_search_height_ratio": 0.5,
                "face_search_side_margin_ratio": 0.0,
                "min_face_area_ratio": 0.0,
                "max_face_center_y_ratio": 1.0,
                "exit_edge_margin_ratio": 0.0,
                "exit_previous_iou_min": 0.0,
                "min_single_face_right_ratio": 0.0,
                "previous_face_keep_iou_min": 0.0,
                "max_face_jump_x_ratio": 1.0,
                "max_face_jump_y_ratio": 1.0,
                "selection_weights": {"right_bias": 0.0, "previous_iou": 0.0, "face_size": 0.0, "upper_position": 0.0},
                "action_zone": {"width_multiplier": 1.0, "height_multiplier": 1.0, "vertical_shift": 0.0},
            },
            "face_orientation": {"face_expand_ratio": 0.2, "yaw_front_threshold_deg": 30.0},
            "fatigue": {
                "model_path": str(model_path),
                "face_expand_ratio": 0.2,
                "min_face_detection_confidence": 0.1,
                "min_face_presence_confidence": 0.1,
                "min_tracking_confidence": 0.1,
                "eye_closed_threshold": 0.5,
                "perclos_window_seconds": 1.0,
                "yellow_perclos_threshold": 0.3,
                "red_perclos_threshold": 0.5,
                "yellow_closure_ms": 600,
                "red_closure_ms": 800,
            },
            "scene_geometry": {"calibration_bootstrap_frames": 2, "min_calibration_confidence": 0.1},
            "kinematics": {
                "trajectory_history_frames": 3,
                "speed_window_frames": 3,
                "contact_point_window_frames": 3,
                "speed_gate_stride_intervals": 3,
                "required_adjacent_intervals": 2,
                "reverse_longitudinal_tolerance_m": 0.15,
                "min_gate_dt_s": 0.2,
                "max_gate_dt_s": 5.0,
                "speed_ema_alpha": 0.35,
                "max_longitudinal_accel_mps2": 4.5,
                "max_lateral_accel_mps2": 2.5,
            },
            "supporting_schedule": {
                "face_orientation_interval_frames": 6,
                "face_orientation_promotion_interval_frames": 2,
                "fatigue_interval_frames": 3,
                "fatigue_promotion_interval_frames": 1,
                "cabin_interval_frames": 8,
                "cabin_promotion_interval_frames": 4,
                "support_promotion_seconds": 1.5,
                "new_track_boost_seconds": 1.0,
                "cabin_cache_ttl_seconds": 2.0,
            },
            "plate_schedule": {
                "lock_window_frames": 4,
                "lock_min_same_text_count": 3,
                "lock_min_avg_confidence": 0.85,
                "lock_min_bbox_iou": 0.6,
                "unlock_min_confidence": 0.7,
                "locked_plate_interval_frames": 2,
                "locked_ocr_interval_frames": 4,
            },
            "phone_detector": {"model_path": str(model_path), "score_threshold": 0.1, "image_size": 320, "class_name": "cell phone", "required_hits": 1, "window_frames": 1},
            "smoking_detector": {"model_path": str(model_path), "score_threshold": 0.1, "image_size": 320, "required_hits": 1, "window_frames": 1, "roi_hold_frames": 0},
            "cabin_object_detector": {"model_path": str(model_path), "prompts": ["toy"], "score_threshold": 0.1, "image_size": 320, "exclusion_iou_threshold": 0.1},
            "ocr_consensus": {
                "allowlist": "",
                "min_text_length": 1,
                "max_text_length": 12,
                "min_confidence": 0.1,
                "bbox_expand_ratio": 0.1,
                "clahe_clip_limit": 2.0,
                "bilateral_diameter": 3,
                "upscale_factor": 1.0,
                "det_model_path": str(model_path),
                "rec_model_path": str(model_path),
                "rec_char_dict_path": str(model_path),
                "window_frames": 3,
            },
            "tracker": {
                "track_high_thresh": 0.5,
                "track_low_thresh": 0.1,
                "new_track_thresh": 0.6,
                "match_thresh": 0.8,
                "track_buffer": 30,
                "max_candidates_per_frame": 1,
                "min_vehicle_area_ratio": 0.0,
                "motion_window_frames": 3,
                "activation_displacement_px": 1.0,
                "activation_velocity_px": 1.0,
                "stationary_displacement_px": 1.0,
                "warmup_hits": 1,
                "lost_ttl_frames": 3,
                "active_hold_stationary_frames": 3,
                "weights": {"motion": 1.0},
            },
            "debug": {"enabled": False, "overlay": {"draw_driver_roi": False, "draw_inset": False}},
            "derived_label_rules": {"dangerous_driving_speed_threshold_kmh": 12.0},
        }

    monkeypatch.setattr(offline_runner, "load_project_env", lambda _root: None)
    monkeypatch.setattr(offline_runner, "load_yaml", fake_config)
    monkeypatch.setattr(offline_runner, "QodScorer", FakeQodScorer)
    monkeypatch.setattr(offline_runner, "DetectorModel", type("DetectorModel", (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "PlateDetectorModel", type("PlateDetectorModel", (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "FaceAnchorModel", type("FaceAnchorModel", (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "PhoneDetectorModel", type("PhoneDetectorModel", (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "LocalSmokingDetectorModel", type("LocalSmokingDetectorModel", (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "YoloWorldCabinObjectModel", type("YoloWorldCabinObjectModel", (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "SixDRepNetFaceOrientationModel", type("SixDRepNetFaceOrientationModel", (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "MediaPipeFaceFatigueModel", type("MediaPipeFaceFatigueModel", (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "PaddleOCROnnxModel", type("PaddleOCROnnxModel", (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "bootstrap_scene_calibration", lambda **_kwargs: calls.update({"bootstrap": 1}) or FakeCalibration())
    monkeypatch.setattr(offline_runner, "OfflinePipeline", FakePipeline)

    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"video")
    cache = RuntimeModelCache(project_root=tmp_path, config_path=Path("runtime.yaml"))

    run_offline_pipeline(video_path, Path("runtime.yaml"), tmp_path / "out1", model_cache=cache, write_annotated=False)
    run_offline_pipeline(video_path, Path("runtime.yaml"), tmp_path / "out2", model_cache=cache, write_annotated=False)

    assert calls["DetectorModel"] == 1
    assert calls["PlateDetectorModel"] == 1
    assert calls["PaddleOCROnnxModel"] == 1
    assert calls["MediaPipeFaceFatigueModel"] == 1
    assert calls["bootstrap"] == 1
    assert len(pipelines) == 2
    assert pipelines[0] is not pipelines[1]
    assert pipelines[0].kwargs["vehicle_detector"] is pipelines[1].kwargs["vehicle_detector"]
    assert pipelines[0].kwargs["scene_calibration"] is pipelines[1].kwargs["scene_calibration"]


def test_live_replay_does_not_block_on_scene_calibration(monkeypatch, tmp_path: Path) -> None:
    calls = Counter()
    pipelines: list[object] = []

    class FakeQodScorer:
        def __init__(self, _config_path: str) -> None:
            pass

    class FakeModel:
        def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            pass

    class FakePipeline:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            self.kwargs = kwargs
            self.scene_calibration = kwargs["scene_calibration"]
            self.fatigue_metrics = []
            self.trajectory_metrics = []
            self.speed_metrics = []
            self.annotated_frames = []
            pipelines.append(self)

        def process_video(self, *_args, **_kwargs):  # noqa: ANN002, ANN003
            return [], []

    base_test = test_runtime_model_cache_reuses_heavy_models_and_scene_calibration
    # Reuse the rich fake config from the blocking cache test by patching the same
    # constructors through a tiny local setup.
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")

    def fake_config(_path: Path) -> dict[str, object]:
        config_path = Path("configs/runtime.yaml")
        config = offline_runner.load_yaml.__wrapped__(config_path) if hasattr(offline_runner.load_yaml, "__wrapped__") else None
        if config is not None:
            return config
        return {
            "version": "test",
            "tracker_backend": "bytetrack",
            "ocr_backend": "paddleocr_onnx",
            "qod_config": "qod.yaml",
            "pipeline": {"sample_every_n_frames": 4, "max_analyzed_tracks_per_frame": 1, "ocr_stride": 1, "low_quality": {"width": 320, "height": 180}, "high_quality": {"width": 640, "height": 360}},
            "vehicle_detector": {"model_path": str(model_path), "score_threshold": 0.1, "class_names": ["car"], "image_size": 320},
            "plate_detector": {"model_path": str(model_path), "score_threshold": 0.1, "image_size": 320},
            "driver_anchor": {"model_path": str(model_path), "min_confidence": 0.1, "image_size": 320, "hold_frames": 1, "min_vehicle_visible_ratio": 0.0, "face_search_top_offset_ratio": 0.0, "face_search_height_ratio": 0.5, "face_search_side_margin_ratio": 0.0, "min_face_area_ratio": 0.0, "max_face_center_y_ratio": 1.0, "exit_edge_margin_ratio": 0.0, "exit_previous_iou_min": 0.0, "min_single_face_right_ratio": 0.0, "previous_face_keep_iou_min": 0.0, "max_face_jump_x_ratio": 1.0, "max_face_jump_y_ratio": 1.0, "selection_weights": {"right_bias": 0.0, "previous_iou": 0.0, "face_size": 0.0, "upper_position": 0.0}, "action_zone": {"width_multiplier": 1.0, "height_multiplier": 1.0, "vertical_shift": 0.0}},
            "face_orientation": {"face_expand_ratio": 0.2, "yaw_front_threshold_deg": 30.0},
            "fatigue": {"model_path": str(model_path), "face_expand_ratio": 0.2, "min_face_detection_confidence": 0.1, "min_face_presence_confidence": 0.1, "min_tracking_confidence": 0.1, "eye_closed_threshold": 0.5, "perclos_window_seconds": 1.0, "yellow_perclos_threshold": 0.3, "red_perclos_threshold": 0.5, "yellow_closure_ms": 600, "red_closure_ms": 800},
            "scene_geometry": {"calibration_bootstrap_frames": 2, "min_calibration_confidence": 0.1},
            "kinematics": {"trajectory_history_frames": 3, "speed_window_frames": 3, "contact_point_window_frames": 3, "speed_gate_stride_intervals": 3, "required_adjacent_intervals": 2, "reverse_longitudinal_tolerance_m": 0.15, "min_gate_dt_s": 0.2, "max_gate_dt_s": 5.0, "speed_ema_alpha": 0.35, "max_longitudinal_accel_mps2": 4.5, "max_lateral_accel_mps2": 2.5},
            "supporting_schedule": {"face_orientation_interval_frames": 6, "face_orientation_promotion_interval_frames": 2, "fatigue_interval_frames": 3, "fatigue_promotion_interval_frames": 1, "cabin_interval_frames": 8, "cabin_promotion_interval_frames": 4, "support_promotion_seconds": 1.5, "new_track_boost_seconds": 1.0, "cabin_cache_ttl_seconds": 2.0},
            "plate_schedule": {"lock_window_frames": 4, "lock_min_same_text_count": 3, "lock_min_avg_confidence": 0.85, "lock_min_bbox_iou": 0.6, "unlock_min_confidence": 0.7, "locked_plate_interval_frames": 2, "locked_ocr_interval_frames": 4},
            "phone_detector": {"model_path": str(model_path), "score_threshold": 0.1, "image_size": 320, "class_name": "cell phone", "required_hits": 1, "window_frames": 1},
            "smoking_detector": {"model_path": str(model_path), "score_threshold": 0.1, "image_size": 320, "required_hits": 1, "window_frames": 1, "roi_hold_frames": 0},
            "cabin_object_detector": {"model_path": str(model_path), "prompts": ["toy"], "score_threshold": 0.1, "image_size": 320, "exclusion_iou_threshold": 0.1},
            "ocr_consensus": {"allowlist": "", "min_text_length": 1, "max_text_length": 12, "min_confidence": 0.1, "bbox_expand_ratio": 0.1, "clahe_clip_limit": 2.0, "bilateral_diameter": 3, "upscale_factor": 1.0, "det_model_path": str(model_path), "rec_model_path": str(model_path), "rec_char_dict_path": str(model_path), "window_frames": 3},
            "tracker": {"track_high_thresh": 0.5, "track_low_thresh": 0.1, "new_track_thresh": 0.6, "match_thresh": 0.8, "track_buffer": 30, "max_candidates_per_frame": 1, "min_vehicle_area_ratio": 0.0, "motion_window_frames": 3, "activation_displacement_px": 1.0, "activation_velocity_px": 1.0, "stationary_displacement_px": 1.0, "warmup_hits": 1, "lost_ttl_frames": 3, "active_hold_stationary_frames": 3, "weights": {"motion": 1.0}},
            "debug": {"enabled": False, "overlay": {"draw_driver_roi": False, "draw_inset": False}},
            "derived_label_rules": {"dangerous_driving_speed_threshold_kmh": 12.0},
        }

    monkeypatch.setattr(offline_runner, "load_project_env", lambda _root: None)
    monkeypatch.setattr(offline_runner, "load_yaml", fake_config)
    monkeypatch.setattr(offline_runner, "QodScorer", FakeQodScorer)
    for name in ["DetectorModel", "PlateDetectorModel", "FaceAnchorModel", "PhoneDetectorModel", "LocalSmokingDetectorModel", "YoloWorldCabinObjectModel", "SixDRepNetFaceOrientationModel", "MediaPipeFaceFatigueModel", "PaddleOCROnnxModel"]:
        monkeypatch.setattr(offline_runner, name, type(name, (FakeModel,), {}))
    monkeypatch.setattr(offline_runner, "bootstrap_scene_calibration", lambda **_kwargs: calls.update({"bootstrap": 1}))
    monkeypatch.setattr(offline_runner, "OfflinePipeline", FakePipeline)

    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"video")
    run_live_replay_pipeline(video_path, Path("runtime.yaml"), tmp_path / "live-out", model_cache=RuntimeModelCache(project_root=tmp_path, config_path=Path("runtime.yaml")))

    assert calls["bootstrap"] == 0
    assert pipelines
    assert pipelines[0].kwargs["scene_calibration"].ready is False
    assert pipelines[0].kwargs["scene_calibration"].reason == "calibration_warming_up"
    assert pipelines[0].kwargs["enable_async_scene_calibration"] is True


def test_live_async_scene_calibration_installs_without_blocking_hot_path(monkeypatch, tmp_path: Path) -> None:
    class FakeLiveCalibration:
        ready = True
        confidence = 0.92
        reason = "ok"
        sampled_frames = 2
        track_point_count = 2
        stripe_count = 2
        track_lateral_min_m = None
        track_lateral_max_m = None
        track_longitudinal_min_m = 0.0
        track_longitudinal_max_m = 9.0
        stripe_direction = None
        frame_shape = (360, 640)

        def to_dict(self) -> dict[str, object]:
            return {"ready": self.ready, "confidence": self.confidence, "reason": self.reason}

        def project_ground_point(self, image_point: tuple[float, float]) -> tuple[float, float]:
            return (0.0, float(image_point[1]) / 10.0)

    class FakeLiveBootstrap:
        instances: list["FakeLiveBootstrap"] = []

        def __init__(self, *, calibration_bootstrap_frames: int, vehicle_mask_expand_px: int = 40) -> None:
            self.calibration_bootstrap_frames = calibration_bootstrap_frames
            self.vehicle_mask_expand_px = vehicle_mask_expand_px
            self.sampled_frames = 0
            FakeLiveBootstrap.instances.append(self)

        def add_sample(self, _frame, visible_tracks) -> None:  # noqa: ANN001
            assert visible_tracks
            self.sampled_frames += 1

        def finalize(self, *, min_calibration_confidence: float, use_globustvp: bool = True):  # noqa: ANN001
            assert min_calibration_confidence == 0.1
            assert use_globustvp is False
            return FakeLiveCalibration()

    def fake_speed_update(*_args, **_kwargs) -> SpeedGateMetrics:  # noqa: ANN002, ANN003
        return SpeedGateMetrics(
            valid=True,
            speed_valid=True,
            speed_status="valid",
            calibration_confidence=0.92,
            image_point=(10, 10),
            image_trail=[(10, 10)],
            world_point_m=(0.0, 1.0),
            heading_deg=0.0,
            speed_kmh=16.0,
            gate_id=1,
            trajectory_reason=None,
        )

    monkeypatch.setattr(offline_runner, "SceneGeometryBootstrapV2", FakeLiveBootstrap)
    monkeypatch.setattr(
        offline_runner,
        "build_speed_gates",
        lambda *_args, **_kwargs: [
            SpeedGate(gate_id=0, longitudinal_m=0.0, image_point=(0.0, 0.0)),
            SpeedGate(gate_id=1, longitudinal_m=3.0, image_point=(0.0, 3.0)),
            SpeedGate(gate_id=2, longitudinal_m=6.0, image_point=(0.0, 6.0)),
        ],
    )
    monkeypatch.setattr(offline_runner, "update_track_speed_gates", fake_speed_update)

    video_path = tmp_path / "live.mp4"
    _write_video(video_path, frame_count=12)
    pipeline = _build_pipeline(
        smoking_detector=FakeSmokingDetector("none"),
        phone_detector=FakePhoneDetector("none"),
        qod_scorer=FakeNoQodScorer(),
        debug_enabled=False,
        enable_async_scene_calibration=True,
        async_scene_calibration_bootstrap_frames=2,
        async_scene_min_calibration_confidence=0.1,
        sample_every_n_frames=1,
    )
    pipeline.process_video(video_path)
    if pipeline._async_scene_worker is not None:
        pipeline._async_scene_worker.join(timeout=1.0)
    pipeline._poll_async_scene_calibration()

    assert len(FakeLiveBootstrap.instances) >= 2
    assert FakeLiveBootstrap.instances[0].sampled_frames >= 2
    assert pipeline.scene_calibration.ready is True
    assert pipeline.speed_gates
    assert pipeline.async_scene_calibration_enabled is False
    assert pipeline.pending_contact_history


def test_write_annotated_video_creates_mp4(tmp_path: Path) -> None:
    frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(3)]
    output_path = tmp_path / "annotated.mp4"
    write_annotated_video(output_path, frames, fps=12)
    assert output_path.exists()
    assert output_path.stat().st_size > 0
