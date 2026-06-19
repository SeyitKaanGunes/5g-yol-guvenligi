from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


VerificationStatus = Literal["verified", "failed"]
QoDStatus = Literal["idle", "pending", "active", "error"]
DetectionType = Literal[
    "vehicle",
    "plate",
    "speed",
    "lane_drift",
    "fatigue",
    "phone_use",
    "smoking",
    "helmet_violation",
    "hazard",
]
DetectionSeverity = Literal["low", "medium", "high", "critical"]


class VerificationRequest(BaseModel):
    phoneNumber: str


class VerificationResult(BaseModel):
    status: VerificationStatus
    verificationId: str
    maskedPhone: str
    verifiedAt: str
    reason: str | None = None


class QoDToggleRequest(BaseModel):
    sessionId: str
    reason: str | None = None


class QoDState(BaseModel):
    status: QoDStatus
    enabled: bool
    profile: str
    latencyMs: int
    bandwidthMbps: int
    updatedAt: str
    message: str | None = None


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class LiveSession(BaseModel):
    id: str
    cameraLabel: str
    regionLabel: str
    streamUrl: str
    protocol: Literal["hls"]
    startedAt: str


class DetectionEvent(BaseModel):
    id: str
    ts: str
    type: DetectionType
    severity: DetectionSeverity
    confidence: float
    label: Literal["vehicle"] = "vehicle"
    bbox: BoundingBox | None = None
    vehicleClass: str | None = None
    vehicleType: str | None = None
    vehicleTypeLabel: str | None = None
    vehicleTypeConfidence: float | None = None
    vehicleTypeRawLabel: str | None = None
    vehicleTypeModel: str | None = None
    riderDetected: bool | None = None
    helmetStatus: str | None = None
    helmetConfidence: float | None = None
    helmetLabel: str | None = None
    helmetModel: str | None = None
    plateText: str | None = None
    speedKmh: int | None = None
    riskScore: float | None = None
    details: str | None = None
    cameraLabel: str | None = None


class DashboardSummary(BaseModel):
    detections24h: int
    riskScore: float
    streamQualityPct: int
    latencyMs: int
    qodState: QoDState
    activeSession: LiveSession | None
