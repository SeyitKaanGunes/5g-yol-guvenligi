from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


BBox = list[float] | None
Point = list[float] | None


@dataclass(slots=True)
class FrameRecord:
    video_id: str
    timestamp_ms: int
    track_id: int | None
    vehicle_bbox: BBox
    vehicle_conf: float | None
    vehicle_class_id: int | None
    vehicle_class: str | None
    vehicle_type: str | None
    vehicle_type_conf: float | None
    vehicle_type_label: str | None
    vehicle_type_raw_label: str | None
    vehicle_type_model: str | None
    vehicle_detections: list[dict[str, Any]]
    rider_detected: bool | None
    rider_bbox: BBox
    rider_conf: float | None
    helmet_status: str | None
    helmet_conf: float | None
    helmet_bbox: BBox
    helmet_label: str | None
    helmet_model: str | None
    approach_state: str | None
    centroid: Point
    bottom_center: Point
    bbox_area: float | None
    plate_bbox: BBox
    plate_text: str | None
    plate_conf: float | None
    plate_readability: float | None
    face_bbox: BBox
    face_conf: float | None
    head_pose_yaw_pitch_roll: list[float | None]
    eye_open_proxy: float | None
    mouth_open_proxy: float | None
    face_visibility_score: float | None
    phone_prob: float | None
    cigarette_prob: float | None
    fatigue_score: float | None
    distraction_score: float | None
    speed_est_kmh: float | None
    speed_conf: float | None
    trajectory_risk_score: float | None
    event_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VideoSummary:
    video_id: str
    final_plate: str | None
    dominant_vehicle_class: str | None
    dominant_vehicle_type: str | None
    dominant_behavior: str | None
    max_phone_prob: float | None
    max_cigarette_prob: float | None
    max_fatigue_score: float | None
    avg_speed_est_kmh: float | None
    max_speed_est_kmh: float | None
    trajectory_anomaly: bool
    confidence_summary: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
