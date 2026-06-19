from __future__ import annotations

import json
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy import DateTime, Float, String, Text, create_engine, delete, inspect, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from .config import BackendSettings
from .schemas import (
    BoundingBox,
    DashboardSummary,
    DetectionEvent,
    LiveSession,
    QoDState,
    VerificationResult,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_now() -> str:
    return utc_now().isoformat()


def mask_phone(phone_number: str) -> str:
    digits = "".join(ch for ch in phone_number if ch.isdigit())
    if len(digits) < 5:
        return digits
    return f"{digits[:3]} ••• •• {digits[-2:]}"


class Base(DeclarativeBase):
    pass


class EventRecord(Base):
    __tablename__ = "events"

    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    type: Mapped[str] = mapped_column(String(32), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    label: Mapped[str] = mapped_column(String(24), nullable=False, default="vehicle")
    bbox_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    vehicle_class: Mapped[str | None] = mapped_column(String(32), nullable=True)
    vehicle_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    vehicle_type_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vehicle_type_conf: Mapped[float | None] = mapped_column(Float, nullable=True)
    vehicle_type_raw_label: Mapped[str | None] = mapped_column(String(160), nullable=True)
    vehicle_type_model: Mapped[str | None] = mapped_column(String(160), nullable=True)
    rider_detected: Mapped[str | None] = mapped_column(String(8), nullable=True)
    helmet_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    helmet_conf: Mapped[float | None] = mapped_column(Float, nullable=True)
    helmet_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    helmet_model: Mapped[str | None] = mapped_column(String(160), nullable=True)
    plate_text: Mapped[str | None] = mapped_column(String(32), nullable=True)
    speed_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    details: Mapped[str | None] = mapped_column(Text, nullable=True)
    camera_label: Mapped[str | None] = mapped_column(String(96), nullable=True)


class EventRepository:
    def __init__(self, database_url: str):
        engine_kwargs: dict[str, Any] = {"future": True}
        if database_url.endswith(":memory:"):
            engine_kwargs["connect_args"] = {"check_same_thread": False}
            engine_kwargs["poolclass"] = StaticPool
        self.engine = create_engine(database_url, **engine_kwargs)
        Base.metadata.create_all(self.engine)
        self._ensure_event_columns()
        self.session_factory = sessionmaker(self.engine, expire_on_commit=False)

    def _ensure_event_columns(self) -> None:
        existing = {column["name"] for column in inspect(self.engine).get_columns("events")}
        migrations = {
            "vehicle_class": "ALTER TABLE events ADD COLUMN vehicle_class VARCHAR(32)",
            "vehicle_type": "ALTER TABLE events ADD COLUMN vehicle_type VARCHAR(32)",
            "vehicle_type_label": "ALTER TABLE events ADD COLUMN vehicle_type_label VARCHAR(64)",
            "vehicle_type_conf": "ALTER TABLE events ADD COLUMN vehicle_type_conf FLOAT",
            "vehicle_type_raw_label": "ALTER TABLE events ADD COLUMN vehicle_type_raw_label VARCHAR(160)",
            "vehicle_type_model": "ALTER TABLE events ADD COLUMN vehicle_type_model VARCHAR(160)",
            "rider_detected": "ALTER TABLE events ADD COLUMN rider_detected VARCHAR(8)",
            "helmet_status": "ALTER TABLE events ADD COLUMN helmet_status VARCHAR(32)",
            "helmet_conf": "ALTER TABLE events ADD COLUMN helmet_conf FLOAT",
            "helmet_label": "ALTER TABLE events ADD COLUMN helmet_label VARCHAR(64)",
            "helmet_model": "ALTER TABLE events ADD COLUMN helmet_model VARCHAR(160)",
        }
        with self.engine.begin() as connection:
            for column_name, statement in migrations.items():
                if column_name not in existing:
                    connection.execute(text(statement))

    def replace_events(self, events: list[DetectionEvent]) -> None:
        with self.session_factory.begin() as session:
            session.execute(delete(EventRecord))
            session.add_all([self._to_record(event) for event in events])

    def list_events(self) -> list[DetectionEvent]:
        with self.session_factory() as session:
            statement = select(EventRecord).order_by(EventRecord.ts.desc())
            rows = session.scalars(statement).all()
        return [self._from_record(row) for row in rows]

    def _to_record(self, event: DetectionEvent) -> EventRecord:
        return EventRecord(
            id=event.id,
            ts=datetime.fromisoformat(event.ts),
            type=event.type,
            severity=event.severity,
            confidence=event.confidence,
            label=event.label,
            bbox_json=json.dumps(event.bbox.model_dump()) if event.bbox else None,
            vehicle_class=event.vehicleClass,
            vehicle_type=event.vehicleType,
            vehicle_type_label=event.vehicleTypeLabel,
            vehicle_type_conf=event.vehicleTypeConfidence,
            vehicle_type_raw_label=event.vehicleTypeRawLabel,
            vehicle_type_model=event.vehicleTypeModel,
            rider_detected=None if event.riderDetected is None else str(bool(event.riderDetected)).lower(),
            helmet_status=event.helmetStatus,
            helmet_conf=event.helmetConfidence,
            helmet_label=event.helmetLabel,
            helmet_model=event.helmetModel,
            plate_text=event.plateText,
            speed_kmh=float(event.speedKmh) if event.speedKmh is not None else None,
            risk_score=event.riskScore,
            details=event.details,
            camera_label=event.cameraLabel,
        )

    def _from_record(self, record: EventRecord) -> DetectionEvent:
        bbox = BoundingBox(**json.loads(record.bbox_json)) if record.bbox_json else None
        return DetectionEvent(
            id=record.id,
            ts=record.ts.astimezone(timezone.utc).isoformat(),
            type=record.type,  # type: ignore[arg-type]
            severity=record.severity,  # type: ignore[arg-type]
            confidence=record.confidence,
            label="vehicle",
            bbox=bbox,
            vehicleClass=record.vehicle_class,
            vehicleType=record.vehicle_type,
            vehicleTypeLabel=record.vehicle_type_label,
            vehicleTypeConfidence=record.vehicle_type_conf,
            vehicleTypeRawLabel=record.vehicle_type_raw_label,
            vehicleTypeModel=record.vehicle_type_model,
            riderDetected=None if record.rider_detected is None else record.rider_detected == "true",
            helmetStatus=record.helmet_status,
            helmetConfidence=record.helmet_conf,
            helmetLabel=record.helmet_label,
            helmetModel=record.helmet_model,
            plateText=record.plate_text,
            speedKmh=int(round(record.speed_kmh)) if record.speed_kmh is not None else None,
            riskScore=record.risk_score,
            details=record.details,
            cameraLabel=record.camera_label,
        )


class QoDStateCache:
    def __init__(self, redis_url: str):
        self._memory: dict[str, str] = {}
        self._redis: Redis | None = None
        if not redis_url:
            return
        try:
            client = Redis.from_url(redis_url, decode_responses=True)
            client.ping()
            self._redis = client
        except RedisError:
            self._redis = None

    def set(self, session_id: str, state: QoDState) -> None:
        payload = state.model_dump_json()
        self._memory[session_id] = payload
        if self._redis is None:
            return
        try:
            self._redis.set(f"qod:{session_id}", payload, ex=3600)
        except RedisError:
            pass

    def get(self, session_id: str) -> QoDState | None:
        if self._redis is not None:
            try:
                payload = self._redis.get(f"qod:{session_id}")
                if payload:
                    self._memory[session_id] = payload
                    return QoDState.model_validate_json(payload)
            except RedisError:
                pass
        payload = self._memory.get(session_id)
        return QoDState.model_validate_json(payload) if payload else None


@dataclass(slots=True)
class StaticStreamGateway:
    settings: BackendSettings

    def build_live_session(self) -> LiveSession:
        started_at = (utc_now() - timedelta(minutes=12)).isoformat()
        return LiveSession(
            id="session-istanbul-001",
            cameraLabel=self.settings.camera_label,
            regionLabel=self.settings.region_label,
            streamUrl=self.settings.sample_stream_url,
            protocol="hls",
            startedAt=started_at,
        )


class RoadSafetyService:
    def __init__(self, settings: BackendSettings):
        self.settings = settings
        self.repository = EventRepository(settings.database_url)
        self.qod_cache = QoDStateCache(settings.redis_url)
        self.stream_gateway = StaticStreamGateway(settings)
        self.live_session = self.stream_gateway.build_live_session()
        history, script = self._build_event_payloads()
        self.repository.replace_events(history)
        self.live_script = script

    def verify_number(self, phone_number: str) -> VerificationResult:
        digits = "".join(ch for ch in phone_number if ch.isdigit())
        if digits.endswith("9999"):
            raise RuntimeError("Doğrulama servisi zaman aşımına uğradı.")
        if digits.endswith("8888"):
            raise RuntimeError("Şebeke bağlantısı kurulamadı.")
        if digits.endswith("0000"):
            return VerificationResult(
                status="failed",
                verificationId=f"NV-{int(utc_now().timestamp())}",
                maskedPhone=mask_phone(digits),
                verifiedAt=iso_now(),
                reason="SIM ile beyan edilen numara eşleşmedi.",
            )

        return VerificationResult(
            status="verified",
            verificationId=f"NV-{int(utc_now().timestamp())}",
            maskedPhone=mask_phone(digits),
            verifiedAt=iso_now(),
        )

    def get_live_session(self) -> LiveSession:
        return self.live_session

    def get_qod_state(self, session_id: str | None = None) -> QoDState:
        active_session = session_id or self.live_session.id
        cached = self.qod_cache.get(active_session)
        if cached is not None:
            return cached
        return QoDState(
            status="idle",
            enabled=False,
            profile="Best Effort",
            latencyMs=24,
            bandwidthMbps=140,
            updatedAt=iso_now(),
        )

    def enable_qod(self, session_id: str, reason: str | None) -> QoDState:
        state = QoDState(
            status="active",
            enabled=True,
            profile="A1 Priority Slice" if reason else "A1",
            latencyMs=12,
            bandwidthMbps=500,
            updatedAt=iso_now(),
            message="Kritik analiz için öncelikli ağ profili etkin.",
        )
        self.qod_cache.set(session_id, state)
        return state

    def disable_qod(self, session_id: str) -> QoDState:
        state = QoDState(
            status="idle",
            enabled=False,
            profile="Best Effort",
            latencyMs=24,
            bandwidthMbps=140,
            updatedAt=iso_now(),
            message="Standart ağ profiline dönüldü.",
        )
        self.qod_cache.set(session_id, state)
        return state

    def get_dashboard(self) -> DashboardSummary:
        events = self.repository.list_events()
        qod_state = self.get_qod_state()
        risk_scores = [event.riskScore for event in events if event.riskScore is not None]
        avg_risk = round(sum(risk_scores) / len(risk_scores), 2) if risk_scores else 0.18
        stream_quality = 98 if qod_state.enabled else 91
        return DashboardSummary(
            detections24h=len(events),
            riskScore=avg_risk,
            streamQualityPct=stream_quality,
            latencyMs=qod_state.latencyMs,
            qodState=qod_state,
            activeSession=self.live_session,
        )

    def get_event_history(self) -> list[DetectionEvent]:
        return self.repository.list_events()

    def get_live_script(self) -> list[DetectionEvent]:
        return [self._restamp_event(event, idx) for idx, event in enumerate(self.live_script)]

    def _build_event_payloads(self) -> tuple[list[DetectionEvent], list[DetectionEvent]]:
        outputs = sorted(self.settings.outputs_dir.glob("video_*.json"))
        if not outputs:
            return [], []

        history: list[DetectionEvent] = []
        script: list[DetectionEvent] = []
        base_time = utc_now()
        for idx, output_path in enumerate(outputs):
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            video_id = payload.get("video_id", output_path.stem)
            summary = payload.get("summary", {})
            frames = payload.get("frames", [])
            camera_label = f"{video_id.upper()} / Analiz Koridoru"
            ts_anchor = base_time - timedelta(minutes=(idx + 1) * 6)
            history.extend(self._summary_events(video_id, summary, frames, camera_label, ts_anchor))
            script.extend(self._live_events(video_id, summary, frames, camera_label))

        history.sort(key=lambda event: event.ts, reverse=True)
        return history, script[:12] if script else history[:6]

    def _summary_events(
        self,
        video_id: str,
        summary: dict[str, Any],
        frames: list[dict[str, Any]],
        camera_label: str,
        ts_anchor: datetime,
    ) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        vehicle_frame = self._best_frame(frames, lambda frame: frame.get("vehicle_bbox") is not None)
        plate_frame = self._best_frame(frames, lambda frame: bool(frame.get("plate_text")))
        speed_frame = self._best_frame(frames, lambda frame: frame.get("speed_est_kmh") is not None)
        trajectory_frame = self._best_frame(
            frames,
            lambda frame: "trajectory_anomaly" in (frame.get("event_flags") or []),
        )
        behavior = summary.get("dominant_behavior")

        if vehicle_frame:
            vehicle_type_label = vehicle_frame.get("vehicle_type_label") or vehicle_frame.get("vehicle_type") or "araç"
            events.append(
                DetectionEvent(
                    id=f"{video_id}-vehicle",
                    ts=ts_anchor.isoformat(),
                    type="vehicle",
                    severity="low",
                    confidence=round(vehicle_frame.get("vehicle_conf") or 0.94, 2),
                    bbox=self._normalized_bbox(vehicle_frame.get("vehicle_bbox")),
                    details=f"{video_id} için birincil araç takibi hazır: {vehicle_type_label}.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields(vehicle_frame),
                )
            )

        motorcycle_match = self._best_vehicle_detection_match(frames, "motorcycle")
        if motorcycle_match:
            motorcycle_frame, motorcycle_detection = motorcycle_match
            events.append(
                DetectionEvent(
                    id=f"{video_id}-motorcycle",
                    ts=(ts_anchor + timedelta(seconds=10)).isoformat(),
                    type="vehicle",
                    severity="low",
                    confidence=round(motorcycle_detection.get("confidence") or 0.88, 2),
                    bbox=self._normalized_bbox(motorcycle_detection.get("bbox")),
                    details=f"{video_id} için motosiklet takibi hazır.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields_from_detection(motorcycle_detection),
                )
            )

        helmet_violation_match = self._best_helmet_violation_match(frames)
        if helmet_violation_match:
            helmet_frame, helmet_detection = helmet_violation_match
            events.append(
                DetectionEvent(
                    id=f"{video_id}-helmet-violation",
                    ts=(ts_anchor + timedelta(seconds=15)).isoformat(),
                    type="helmet_violation",
                    severity="high",
                    confidence=round(helmet_detection.get("helmet_conf") or helmet_detection.get("confidence") or 0.82, 2),
                    bbox=self._normalized_bbox(helmet_detection.get("helmet_bbox") or helmet_detection.get("bbox")),
                    riskScore=0.86,
                    details=f"{video_id} için motosiklet sürücüsünde kask ihlali şüphesi.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields_from_detection(helmet_detection),
                )
            )

        if summary.get("final_plate"):
            events.append(
                DetectionEvent(
                    id=f"{video_id}-plate",
                    ts=(ts_anchor + timedelta(seconds=25)).isoformat(),
                    type="plate",
                    severity="low",
                    confidence=round((summary.get("confidence_summary") or {}).get("plate") or 0.95, 2),
                    bbox=self._normalized_bbox(plate_frame.get("plate_bbox") if plate_frame else None),
                    plateText=summary["final_plate"],
                    details="Plaka doğrulama katmanı yüksek güven ile sonuç verdi.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields(plate_frame),
                )
            )

        if summary.get("max_speed_est_kmh") is not None:
            max_speed = float(summary["max_speed_est_kmh"])
            severity = "medium" if max_speed < 35 else "high"
            events.append(
                DetectionEvent(
                    id=f"{video_id}-speed",
                    ts=(ts_anchor + timedelta(seconds=50)).isoformat(),
                    type="speed",
                    severity=severity,  # type: ignore[arg-type]
                    confidence=round(min(0.99, ((speed_frame or {}).get("speed_conf") or 0.78) + 0.12), 2),
                    bbox=self._normalized_bbox(speed_frame.get("vehicle_bbox") if speed_frame else None),
                    speedKmh=int(round(max_speed)),
                    riskScore=round(min(max_speed / 60.0, 0.95), 2),
                    details="Tahmini hız örneği güncellendi.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields(speed_frame),
                )
            )

        if summary.get("trajectory_anomaly"):
            events.append(
                DetectionEvent(
                    id=f"{video_id}-lane-drift",
                    ts=(ts_anchor + timedelta(seconds=75)).isoformat(),
                    type="lane_drift",
                    severity="high",
                    confidence=0.9,
                    bbox=self._normalized_bbox(trajectory_frame.get("vehicle_bbox") if trajectory_frame else None),
                    riskScore=round(max((trajectory_frame or {}).get("trajectory_risk_score") or 0.62, 0.62), 2),
                    details="Araç izlenen referans doğrultusundan belirgin biçimde sapmıştır.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields(trajectory_frame),
                )
            )

        if behavior == "phone_use":
            behavior_frame = self._best_frame(
                frames,
                lambda frame: "phone_use" in (frame.get("event_flags") or []),
            )
            events.append(
                DetectionEvent(
                    id=f"{video_id}-phone",
                    ts=(ts_anchor + timedelta(seconds=100)).isoformat(),
                    type="phone_use",
                    severity="high",
                    confidence=round(summary.get("max_phone_prob") or 0.84, 2),
                    bbox=self._normalized_bbox(behavior_frame.get("vehicle_bbox") if behavior_frame else None),
                    riskScore=round(min((summary.get("max_phone_prob") or 0.55) + 0.12, 0.95), 2),
                    details="Sürücünün telefon kullanımına ilişkin davranış örneği doğrulandı.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields(behavior_frame),
                )
            )
        elif behavior == "smoking":
            behavior_frame = self._best_frame(
                frames,
                lambda frame: "smoking" in (frame.get("event_flags") or []),
            )
            events.append(
                DetectionEvent(
                    id=f"{video_id}-smoking",
                    ts=(ts_anchor + timedelta(seconds=100)).isoformat(),
                    type="smoking",
                    severity="medium",
                    confidence=round(summary.get("max_cigarette_prob") or 0.78, 2),
                    bbox=self._normalized_bbox(behavior_frame.get("vehicle_bbox") if behavior_frame else None),
                    riskScore=round(min((summary.get("max_cigarette_prob") or 0.5) + 0.1, 0.85), 2),
                    details="Sürücünün sigara kullanımıyla ilişkili davranış örneği gözlendi.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields(behavior_frame),
                )
            )

        return events

    def _live_events(
        self,
        video_id: str,
        summary: dict[str, Any],
        frames: list[dict[str, Any]],
        camera_label: str,
    ) -> list[DetectionEvent]:
        candidates: list[DetectionEvent] = []
        vehicle_frame = self._best_frame(frames, lambda frame: frame.get("vehicle_bbox") is not None)
        plate_frame = self._best_frame(frames, lambda frame: bool(frame.get("plate_text")))
        speed_frame = self._best_frame(
            frames,
            lambda frame: frame.get("speed_est_kmh") is not None and frame.get("vehicle_bbox") is not None,
        )
        drift_frame = self._best_frame(
            frames,
            lambda frame: "trajectory_anomaly" in (frame.get("event_flags") or []),
        )

        if vehicle_frame:
            candidates.append(
                self._frame_to_event(
                    f"{video_id}-live-vehicle",
                    "vehicle",
                    "low",
                    vehicle_frame,
                    camera_label,
                    details="Birincil araç takipte.",
                )
            )
        motorcycle_match = self._best_vehicle_detection_match(frames, "motorcycle")
        if motorcycle_match:
            motorcycle_frame, motorcycle_detection = motorcycle_match
            candidates.append(
                DetectionEvent(
                    id=f"{video_id}-live-motorcycle",
                    ts=iso_now(),
                    type="vehicle",
                    severity="low",
                    confidence=round(motorcycle_detection.get("confidence") or 0.88, 2),
                    bbox=self._normalized_bbox(motorcycle_detection.get("bbox")),
                    details="Motosiklet takipte.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields_from_detection(motorcycle_detection),
                )
            )
        helmet_violation_match = self._best_helmet_violation_match(frames)
        if helmet_violation_match:
            helmet_frame, helmet_detection = helmet_violation_match
            candidates.append(
                DetectionEvent(
                    id=f"{video_id}-live-helmet-violation",
                    ts=iso_now(),
                    type="helmet_violation",
                    severity="high",
                    confidence=round(helmet_detection.get("helmet_conf") or helmet_detection.get("confidence") or 0.82, 2),
                    bbox=self._normalized_bbox(helmet_detection.get("helmet_bbox") or helmet_detection.get("bbox")),
                    riskScore=0.86,
                    details="Motosiklet sürücüsünde kask ihlali şüphesi.",
                    cameraLabel=camera_label,
                    **self._vehicle_fields_from_detection(helmet_detection),
                )
            )
        if plate_frame and summary.get("final_plate"):
            candidates.append(
                self._frame_to_event(
                    f"{video_id}-live-plate",
                    "plate",
                    "low",
                    plate_frame,
                    camera_label,
                    details="Plaka doğrulama katmanı güncellendi.",
                    plate_text=summary["final_plate"],
                )
            )
        if speed_frame and summary.get("max_speed_est_kmh") is not None:
            candidates.append(
                self._frame_to_event(
                    f"{video_id}-live-speed",
                    "speed",
                    "medium",
                    speed_frame,
                    camera_label,
                    details="Hız tahmini örneği güncellendi.",
                    speed_kmh=int(round(speed_frame.get("speed_est_kmh") or summary["max_speed_est_kmh"])),
                    risk_score=round(min((speed_frame.get("speed_est_kmh") or 0.0) / 60.0, 0.9), 2),
                )
            )
        if drift_frame:
            candidates.append(
                self._frame_to_event(
                    f"{video_id}-live-drift",
                    "hazard",
                    "high",
                    drift_frame,
                    camera_label,
                    details="Riskli yön düzeltmesi algılandı.",
                    risk_score=round(max(drift_frame.get("trajectory_risk_score") or 0.62, 0.62), 2),
                )
            )
        if summary.get("dominant_behavior") == "phone_use":
            phone_frame = self._best_frame(
                frames,
                lambda frame: "phone_use" in (frame.get("event_flags") or []),
            )
            if phone_frame:
                candidates.append(
                    self._frame_to_event(
                        f"{video_id}-live-phone",
                        "phone_use",
                        "high",
                        phone_frame,
                        camera_label,
                        details="Telefon kullanımı olayı canlı akışta doğrulandı.",
                        risk_score=round(min((phone_frame.get("phone_prob") or 0.5) + 0.15, 0.95), 2),
                    )
                )
        elif summary.get("dominant_behavior") == "smoking":
            smoking_frame = self._best_frame(
                frames,
                lambda frame: "smoking" in (frame.get("event_flags") or []),
            )
            if smoking_frame:
                candidates.append(
                    self._frame_to_event(
                        f"{video_id}-live-smoking",
                        "smoking",
                        "medium",
                        smoking_frame,
                        camera_label,
                        details="Sigara kullanımıyla ilişkili davranış canlı akışta doğrulandı.",
                        risk_score=round(min((smoking_frame.get("cigarette_prob") or 0.45) + 0.08, 0.85), 2),
                    )
                )
        return [event for event in candidates if event.bbox is not None]

    def _frame_to_event(
        self,
        event_id: str,
        event_type: str,
        severity: str,
        frame: dict[str, Any],
        camera_label: str,
        details: str,
        plate_text: str | None = None,
        speed_kmh: int | None = None,
        risk_score: float | None = None,
    ) -> DetectionEvent:
        confidence = frame.get("vehicle_conf") or frame.get("plate_conf") or 0.88
        return DetectionEvent(
            id=event_id,
            ts=iso_now(),
            type=event_type,  # type: ignore[arg-type]
            severity=severity,  # type: ignore[arg-type]
            confidence=round(float(confidence), 2),
            bbox=self._normalized_bbox(frame.get("vehicle_bbox") or frame.get("plate_bbox")),
            plateText=plate_text or frame.get("plate_text"),
            speedKmh=speed_kmh,
            riskScore=risk_score,
            details=details,
            cameraLabel=camera_label,
            **self._vehicle_fields(frame),
        )

    def _vehicle_fields(self, frame: dict[str, Any] | None) -> dict[str, Any]:
        frame = frame or {}
        return {
            "vehicleClass": frame.get("vehicle_class"),
            "vehicleType": frame.get("vehicle_type"),
            "vehicleTypeLabel": frame.get("vehicle_type_label"),
            "vehicleTypeConfidence": frame.get("vehicle_type_conf"),
            "vehicleTypeRawLabel": frame.get("vehicle_type_raw_label"),
            "vehicleTypeModel": frame.get("vehicle_type_model"),
            "riderDetected": frame.get("rider_detected"),
            "helmetStatus": frame.get("helmet_status"),
            "helmetConfidence": frame.get("helmet_conf"),
            "helmetLabel": frame.get("helmet_label"),
            "helmetModel": frame.get("helmet_model"),
        }

    def _vehicle_fields_from_detection(self, detection: dict[str, Any] | None) -> dict[str, Any]:
        detection = detection or {}
        return {
            "vehicleClass": detection.get("class_name"),
            "vehicleType": detection.get("vehicle_type"),
            "vehicleTypeLabel": detection.get("vehicle_type_label"),
            "vehicleTypeConfidence": detection.get("vehicle_type_conf"),
            "vehicleTypeRawLabel": detection.get("vehicle_type_raw_label"),
            "vehicleTypeModel": detection.get("vehicle_type_model"),
            "riderDetected": detection.get("rider_detected"),
            "helmetStatus": detection.get("helmet_status"),
            "helmetConfidence": detection.get("helmet_conf"),
            "helmetLabel": detection.get("helmet_label"),
            "helmetModel": detection.get("helmet_model"),
        }

    def _best_helmet_violation_match(
        self,
        frames: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for frame in frames:
            for detection in frame.get("vehicle_detections") or []:
                if detection.get("helmet_status") == "no_helmet":
                    matches.append((frame, detection))
            if frame.get("helmet_status") == "no_helmet":
                matches.append((frame, {
                    "bbox": frame.get("vehicle_bbox"),
                    "confidence": frame.get("vehicle_conf"),
                    "class_name": frame.get("vehicle_class"),
                    "vehicle_type": frame.get("vehicle_type"),
                    "vehicle_type_label": frame.get("vehicle_type_label"),
                    "vehicle_type_conf": frame.get("vehicle_type_conf"),
                    "vehicle_type_raw_label": frame.get("vehicle_type_raw_label"),
                    "vehicle_type_model": frame.get("vehicle_type_model"),
                    "rider_detected": frame.get("rider_detected"),
                    "helmet_status": frame.get("helmet_status"),
                    "helmet_conf": frame.get("helmet_conf"),
                    "helmet_bbox": frame.get("helmet_bbox"),
                    "helmet_label": frame.get("helmet_label"),
                    "helmet_model": frame.get("helmet_model"),
                }))
        if not matches:
            return None
        return max(
            matches,
            key=lambda match: (
                match[1].get("helmet_conf") or 0.0,
                match[1].get("confidence") or 0.0,
            ),
        )

    def _best_vehicle_detection_match(
        self,
        frames: list[dict[str, Any]],
        vehicle_type: str,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for frame in frames:
            for detection in frame.get("vehicle_detections") or []:
                if detection.get("class_name") == vehicle_type or detection.get("vehicle_type") == vehicle_type:
                    matches.append((frame, detection))
            if frame.get("vehicle_class") == vehicle_type or frame.get("vehicle_type") == vehicle_type:
                matches.append((frame, {
                    "bbox": frame.get("vehicle_bbox"),
                    "confidence": frame.get("vehicle_conf"),
                    "class_name": frame.get("vehicle_class"),
                    "vehicle_type": frame.get("vehicle_type"),
                    "vehicle_type_label": frame.get("vehicle_type_label"),
                    "vehicle_type_conf": frame.get("vehicle_type_conf"),
                    "vehicle_type_raw_label": frame.get("vehicle_type_raw_label"),
                    "vehicle_type_model": frame.get("vehicle_type_model"),
                    "bbox_area": frame.get("bbox_area"),
                }))
        if not matches:
            return None
        return max(
            matches,
            key=lambda match: (
                match[1].get("confidence") or 0.0,
                match[1].get("bbox_area") or 0.0,
            ),
        )

    def _best_frame(
        self,
        frames: list[dict[str, Any]],
        predicate,
    ) -> dict[str, Any] | None:
        matches = [frame for frame in frames if predicate(frame)]
        if not matches:
            return None
        return max(
            matches,
            key=lambda frame: (
                frame.get("vehicle_conf") or 0.0,
                frame.get("plate_conf") or 0.0,
                frame.get("speed_conf") or 0.0,
                frame.get("trajectory_risk_score") or 0.0,
            ),
        )

    def _normalized_bbox(self, bbox: list[float] | None) -> BoundingBox | None:
        if not bbox:
            return None
        x1, y1, x2, y2 = bbox
        width = max(float(x2 - x1), 1.0)
        height = max(float(y2 - y1), 1.0)
        return BoundingBox(
            x=max(0.0, min(1.0, float(x1) / self.settings.video_width)),
            y=max(0.0, min(1.0, float(y1) / self.settings.video_height)),
            width=max(0.0, min(1.0, width / self.settings.video_width)),
            height=max(0.0, min(1.0, height / self.settings.video_height)),
        )

    def _restamp_event(self, event: DetectionEvent, index: int) -> DetectionEvent:
        payload = event.model_copy(deep=True)
        payload.id = f"{event.id}-{uuid.uuid4().hex[:8]}-{index}"
        payload.ts = iso_now()
        return payload
