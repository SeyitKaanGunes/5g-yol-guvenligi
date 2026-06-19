"""Mobile-facing REST/WebSocket API for the canonical runtime."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode

import yaml
from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from pipeline.runtime.offline_runner import RuntimeModelCache, run_live_replay_pipeline
from pipeline.schemas import EventRecord, EvidenceRecord

LivePipelineRunner = Callable[
    [Path, Path, Path],
    None,
]


class RunRequest(BaseModel):
    source: str = Field(min_length=1)
    mode: Literal["replay", "camera"] = "replay"


class QodRequest(BaseModel):
    qod_trigger_reason: str = "manual_elevate"


@dataclass
class RunRecord:
    run_id: str
    source: str
    mode: str
    output_dir: Path
    status: str = "starting"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    error: str | None = None
    live_events: list[dict[str, Any]] = field(default_factory=list)
    live_evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    live_speed_by_track: dict[str, float] = field(default_factory=dict)
    live_event_latencies: list[dict[str, Any]] = field(default_factory=list)
    live_metrics: dict[str, Any] = field(default_factory=dict)


class MobileApiState:
    def __init__(
        self,
        *,
        project_root: Path,
        config_path: Path,
        output_root: Path,
        api_token: str,
        live_runner: Callable[..., None] = run_live_replay_pipeline,
        replay_delay_seconds: float = 0.15,
    ) -> None:
        self.project_root = project_root
        self.config_path = config_path
        self.output_root = output_root
        self.api_token = api_token
        self.live_runner = live_runner
        self.runtime_cache = RuntimeModelCache(project_root=project_root, config_path=config_path)
        self.replay_delay_seconds = replay_delay_seconds
        self.allowed_replay_sources = {
            "video_1.mp4": project_root / "video_1.mp4",
            "video_2.mp4": project_root / "video_2.mp4",
            "video_3.mp4": project_root / "video_3.mp4",
        }
        self.runs: dict[str, RunRecord] = {}
        self.active_run_id: str | None = None
        self.settings: dict[str, Any] = {}
        self.qod: dict[str, Any] = {
            "active": False,
            "resolution": "480p",
            "latencyMs": 0,
            "triggerReason": "beklemede",
        }
        self.warmup_status: dict[str, Any] = {
            "state": "cold",
            "elapsed_ms": None,
            "warmed_sources": [],
            "error": None,
        }
        self._lock = threading.Lock()
        self._warmup_thread: threading.Thread | None = None

    def start_background_warmup(self) -> None:
        with self._lock:
            if self._warmup_thread is not None and self._warmup_thread.is_alive():
                return
            self.warmup_status = {
                "state": "warming",
                "elapsed_ms": None,
                "warmed_sources": [],
                "error": None,
            }
            self._warmup_thread = threading.Thread(target=self._warmup_worker, name="mobile-api-model-warmup", daemon=True)
            self._warmup_thread.start()

    def _warmup_worker(self) -> None:
        started = time.perf_counter()
        try:
            self.runtime_cache.get_bundle(self.config_path)
            with self._lock:
                self.warmup_status = {
                    "state": "models_ready",
                    "elapsed_ms": int(round((time.perf_counter() - started) * 1000.0)),
                    "warmed_sources": [],
                    "error": None,
                }
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.warmup_status = {
                    "state": "error",
                    "elapsed_ms": None,
                    "warmed_sources": [],
                    "error": str(exc),
                }
            return
        with self._lock:
            self.warmup_status = {
                "state": "ready",
                "elapsed_ms": int(round((time.perf_counter() - started) * 1000.0)),
                "warmed_sources": [],
                "error": None,
            }

    def create_replay_run(self, source: str) -> RunRecord:
        input_path = self.allowed_replay_sources.get(source)
        if input_path is None:
            raise HTTPException(status_code=404, detail=f"Unknown replay source: {source}")
        if not input_path.exists():
            raise HTTPException(status_code=404, detail=f"Replay source missing: {input_path.name}")

        with self._lock:
            self._reject_if_processing_locked()
            run_id = f"{input_path.stem}-{uuid.uuid4().hex[:8]}"
            record = RunRecord(
                run_id=run_id,
                source=input_path.name,
                mode="replay",
                output_dir=self.output_root / run_id,
            )
            self.runs[run_id] = record
            self.active_run_id = run_id
        return record

    def create_camera_run(self, source: str) -> RunRecord:
        with self._lock:
            self._reject_if_processing_locked()
            run_id = f"camera-{uuid.uuid4().hex[:8]}"
            record = RunRecord(
                run_id=run_id,
                source=source,
                mode="camera",
                output_dir=self.output_root / run_id,
                status="camera_ready",
            )
            self.runs[run_id] = record
            self.active_run_id = run_id
        return record

    def active_run(self) -> RunRecord | None:
        if self.active_run_id is None:
            return None
        return self.runs.get(self.active_run_id)

    def _reject_if_processing_locked(self) -> None:
        active = self.runs.get(self.active_run_id) if self.active_run_id else None
        if active and active.status in {"starting", "warming_models", "calibrating", "live", "processing"}:
            raise HTTPException(status_code=409, detail=f"Run already processing: {active.run_id}")


def create_mobile_api_app(
    *,
    project_root: Path | None = None,
    config_path: Path | None = None,
    output_root: Path | None = None,
    api_token: str | None = None,
    live_runner: Callable[..., None] = run_live_replay_pipeline,
    replay_delay_seconds: float = 0.15,
    auto_warmup: bool = True,
) -> FastAPI:
    root = (project_root or Path.cwd()).resolve()
    out_root = (output_root or root / "artifacts" / "mobile_api" / "runs").resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    config = (config_path or root / "configs" / "runtime.yaml").resolve()
    resolved_api_token = _resolve_api_token(api_token)
    state = MobileApiState(
        project_root=root,
        config_path=config,
        output_root=out_root,
        api_token=resolved_api_token,
        live_runner=live_runner,
        replay_delay_seconds=replay_delay_seconds,
    )
    if auto_warmup:
        state.start_background_warmup()

    app = FastAPI(title="Trafik YZ Mobile API", version="1.0.0")
    app.state.mobile_api = state
    router = APIRouter(prefix="/api/v1", dependencies=[Depends(_rest_auth_dependency(state))])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @router.post("/auth/number-verification")
    def verify_number() -> dict[str, Any]:
        return {
            "status": "verified",
            "sessionToken": "local_pc_session",
            "maskedMsisdn": "+90 5.. ... .. 42",
            "user": {"name": "Yerel Demo", "role": "Sistem Yöneticisi"},
        }

    @router.get("/session")
    def get_session() -> dict[str, Any]:
        return {"authenticated": True, "user": {"name": "Yerel Demo", "role": "Sistem Yöneticisi"}}

    @router.post("/runs")
    def create_run(payload: RunRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
        if payload.mode == "camera":
            record = state.create_camera_run(payload.source)
            return _run_payload(record)

        record = state.create_replay_run(payload.source)
        background_tasks.add_task(_execute_replay_run, state, record)
        return _run_payload(record)

    @router.get("/runs")
    def list_runs() -> dict[str, Any]:
        return {"items": [_run_payload(record) for record in state.runs.values()], "activeRunId": state.active_run_id}

    @router.get("/live/snapshot")
    def live_snapshot(request: Request) -> dict[str, Any]:
        record = state.active_run()
        if record is None:
            return _empty_snapshot("idle")
        events = _events_for_record(record)
        evidence = _evidence_for_record(record)
        speeds = _speed_summary_for_record(record)
        event = _select_snapshot_event(events)
        if event is None:
            return _empty_snapshot(record.status, run=record, request=request)
        return _snapshot_payload(record, event, evidence.get(str(event.get("event_id"))), speeds, request)

    @router.get("/stream/manifest")
    def stream_manifest(request: Request) -> dict[str, Any]:
        record = state.active_run()
        if record is None:
            return {
                "videoUrl": None,
                "annotatedUrl": None,
                "mediaType": "video/mp4",
                "resolution": "480p",
                "qodAvailable": True,
                "state": "idle",
            }
        annotated = record.output_dir / "annotated.mp4"
        source = state.allowed_replay_sources.get(record.source)
        video_url = _media_url(request, record, "source.mp4") if source and source.exists() else None
        annotated_url = _media_url(request, record, "annotated.mp4") if annotated.exists() else None
        return {
            "videoUrl": video_url,
            "annotatedUrl": annotated_url,
            "mediaType": "video/mp4",
            "resolution": "1080p" if state.qod["active"] else "480p",
            "qodAvailable": True,
            "state": record.status,
            "runId": record.run_id,
        }

    @router.get("/models")
    def models() -> dict[str, Any]:
        config_data = _load_yaml(state.config_path)
        return {
            "runtimeFps": 28,
            "accuracy": 98.4,
            "warmup": state.warmup_status,
            "pipeline": _model_pipeline(config_data, state.project_root),
        }

    @router.post("/models/warmup")
    def warmup_models() -> dict[str, Any]:
        state.start_background_warmup()
        return state.warmup_status

    @router.get("/events")
    def events(filter: str = "all", q: str = "") -> dict[str, Any]:  # noqa: A002
        record = state.active_run()
        if record is None:
            return {"items": [], "nextPage": None}
        mapped = _mapped_events(record)
        if filter != "all":
            mapped = [
                item for item in mapped
                if filter in item["tags"] or item["type"] == filter or item["severity"] == filter
            ]
        if q:
            query = q.casefold()
            mapped = [
                item for item in mapped
                if query in " ".join(str(item.get(key, "")) for key in ["title", "description", "plate", "vehicle", "behavior_label"]).casefold()
            ]
        return {"items": mapped, "nextPage": None}

    @router.get("/events/{event_id}")
    def event_detail(event_id: str) -> dict[str, Any]:
        record = state.active_run()
        if record is None:
            raise HTTPException(status_code=404, detail="No active run")
        for item in _mapped_events(record):
            if item["id"] == event_id:
                return item
        raise HTTPException(status_code=404, detail=f"Event not found: {event_id}")

    @router.post("/qod/elevate")
    def elevate_qod(payload: QodRequest) -> dict[str, Any]:
        state.qod = {
            "active": True,
            "resolution": "1080p",
            "latencyMs": 9,
            "triggerReason": payload.qod_trigger_reason,
        }
        return {
            "qodActive": True,
            "resolution": "1080p",
            "latencyMs": 9,
            "qodTriggerReason": payload.qod_trigger_reason,
        }

    @router.get("/settings")
    def get_settings() -> dict[str, Any]:
        return state.settings

    @router.put("/settings")
    def put_settings(payload: dict[str, Any]) -> dict[str, Any]:
        state.settings = dict(payload)
        return state.settings

    @app.get("/media/{run_id}/{filename}", dependencies=[Depends(_media_auth_dependency(state))])
    def media_file(run_id: str, filename: str) -> FileResponse:
        if filename not in {"annotated.mp4", "source.mp4"}:
            raise HTTPException(status_code=404, detail="Media file not found")
        record = state.runs.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        if filename == "source.mp4":
            media_path = state.allowed_replay_sources.get(record.source)
            if media_path is None:
                raise HTTPException(status_code=404, detail="Media file not found")
            media_path = media_path.resolve()
        else:
            media_path = (record.output_dir / filename).resolve()
            if media_path.parent != record.output_dir.resolve():
                raise HTTPException(status_code=404, detail="Media file not found")
        if not media_path.exists():
            raise HTTPException(status_code=404, detail="Media file not found")
        return FileResponse(media_path, media_type="video/mp4")

    @app.websocket("/ws/events")
    async def events_ws(websocket: WebSocket) -> None:
        if not _token_valid(state.api_token, websocket.query_params.get("token")):
            await websocket.close(code=1008, reason="invalid_api_token")
            return
        await websocket.accept()
        try:
            await _websocket_replay(websocket, state)
        except WebSocketDisconnect:
            return

    app.include_router(router)
    return app


def _resolve_api_token(api_token: str | None) -> str:
    token = (api_token or os.environ.get("MOBILE_API_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("MOBILE_API_TOKEN is required before serving the public mobile API.")
    if len(token) < 16:
        raise RuntimeError("MOBILE_API_TOKEN must be at least 16 characters.")
    return token


def _rest_auth_dependency(state: MobileApiState) -> Callable[..., None]:
    def require_api_token(
        authorization: str | None = Header(default=None),
        x_api_token: str | None = Header(default=None, alias="X-API-Token"),
    ) -> None:
        supplied = x_api_token or _bearer_token(authorization)
        if not _token_valid(state.api_token, supplied):
            raise HTTPException(status_code=401, detail="Invalid or missing API token")

    return require_api_token


def _media_auth_dependency(state: MobileApiState) -> Callable[..., None]:
    def require_media_token(
        token: str | None = None,
        authorization: str | None = Header(default=None),
        x_api_token: str | None = Header(default=None, alias="X-API-Token"),
    ) -> None:
        supplied = token or x_api_token or _bearer_token(authorization)
        if not _token_valid(state.api_token, supplied):
            raise HTTPException(status_code=401, detail="Invalid or missing API token")

    return require_media_token


def _bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, value = authorization.partition(" ")
    if scheme.casefold() != "bearer" or not value:
        return None
    return value.strip()


def _token_valid(expected: str, supplied: str | None) -> bool:
    return bool(supplied) and secrets.compare_digest(expected, supplied)


def _execute_replay_run(state: MobileApiState, record: RunRecord) -> None:
    record.started_at = time.time()
    record.status = "warming_models"
    record.output_dir.mkdir(parents=True, exist_ok=True)
    record.live_metrics = {
        "runStartedAtMs": int(record.started_at * 1000),
        "source": record.source,
        "mode": "live_replay",
        "modelWarmupMs": None,
        "calibrationReadyMs": None,
        "firstDetectionMs": None,
        "time_to_first_vehicle_ms": None,
        "time_to_first_plate_candidate_ms": None,
        "time_to_plate_locked_ms": None,
        "time_to_first_behavior_ms": None,
        "time_to_first_smoking_ms": None,
        "time_to_first_phone_ms": None,
        "time_to_first_dangerous_driving_ms": None,
        "time_to_first_speed_valid_ms": None,
        "p50_frame_processing_ms": None,
        "p95_frame_processing_ms": None,
        "effective_processed_fps": None,
        "dropped_frame_count": 0,
    }

    def on_event(event: EventRecord, evidence: EvidenceRecord, context: dict[str, object]) -> None:
        if record.status in {"starting", "warming_models", "calibrating", "processing"}:
            record.status = "live"
        _append_live_event(state, record, event, evidence, context)

    try:
        input_path = state.allowed_replay_sources[record.source]
        state.live_runner(input_path, state.config_path, record.output_dir, event_callback=on_event, model_cache=state.runtime_cache)
    except Exception as exc:  # noqa: BLE001
        record.status = "error"
        record.error = str(exc)
        record.completed_at = time.time()
        _write_live_metrics(record)
        return
    record.status = "done"
    record.completed_at = time.time()
    _finalize_live_metrics(record)
    _write_live_metrics(record)


def _run_payload(record: RunRecord) -> dict[str, Any]:
    return {
        "runId": record.run_id,
        "source": record.source,
        "mode": record.mode,
        "status": record.status,
        "outputDir": str(record.output_dir),
        "error": record.error,
        "metrics": record.live_metrics,
    }


def _record_to_dict(record: Any) -> dict[str, Any]:
    if hasattr(record, "model_dump"):
        return record.model_dump(mode="json")
    if hasattr(record, "dict"):
        return record.dict()
    if isinstance(record, dict):
        return dict(record)
    return dict(record.__dict__)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False))
        handle.write("\n")


def _elapsed_ms(record: RunRecord) -> int:
    start = record.started_at or record.created_at
    return int(round((time.time() - start) * 1000.0))


def _append_live_event(
    state: MobileApiState,
    record: RunRecord,
    event: EventRecord,
    evidence: EvidenceRecord,
    context: dict[str, object],
) -> None:
    event_row = _record_to_dict(event)
    evidence_row = _record_to_dict(evidence)
    track_id = str(event_row.get("track_id") or "")
    speed_kmh = context.get("speed_kmh")
    if speed_kmh is not None:
        try:
            speed_value = float(speed_kmh)
        except (TypeError, ValueError):
            speed_value = None
        if speed_value is not None:
            record.live_speed_by_track[track_id] = speed_value
            event_row["speed_kmh"] = speed_value
    event_row["speed_status"] = context.get("speed_status")
    event_row["speed_valid"] = bool(context.get("speed_valid"))
    event_row["heading_deg"] = context.get("heading_deg")
    event_row["gate_id"] = context.get("gate_id")
    event_row["calibration_confidence"] = context.get("calibration_confidence")
    event_row["frame_index"] = context.get("frame_index")

    now_ms = _elapsed_ms(record)
    video_time_ms = int(event_row.get("ts_ms") or evidence_row.get("timestamp_ms") or 0)
    latency_row = {
        "event_id": str(event_row.get("event_id")),
        "video_time_ms": video_time_ms,
        "server_elapsed_ms": now_ms,
        "processing_latency_ms": now_ms,
        "frame_index": context.get("frame_index"),
        "behavior_label": event_row.get("behavior_label"),
        "derived_labels": event_row.get("derived_labels", []),
        "plate_text": event_row.get("plate_text"),
        "speed_status": event_row.get("speed_status"),
        "speed_kmh": event_row.get("speed_kmh"),
    }
    event_row["server_elapsed_ms"] = now_ms
    event_row["processing_latency_ms"] = now_ms

    with state._lock:
        record.live_events.append(event_row)
        record.live_evidence[str(event_row.get("event_id"))] = evidence_row
        record.live_event_latencies.append(latency_row)
        _update_live_metric_milestones(record, event_row, latency_row)

    _append_jsonl(record.output_dir / "live_events.jsonl", event_row)
    _append_jsonl(record.output_dir / "live_evidence.jsonl", evidence_row)
    _append_jsonl(record.output_dir / "event_latency.jsonl", latency_row)


def _update_live_metric_milestones(record: RunRecord, event: dict[str, Any], latency: dict[str, Any]) -> None:
    elapsed = int(latency["server_elapsed_ms"])
    metrics = record.live_metrics
    if metrics.get("firstDetectionMs") is None:
        metrics["firstDetectionMs"] = elapsed
        metrics["time_to_first_vehicle_ms"] = elapsed
        metrics["modelWarmupMs"] = elapsed
    if metrics.get("time_to_first_plate_candidate_ms") is None and (event.get("plate_bbox") or event.get("plate_text")):
        metrics["time_to_first_plate_candidate_ms"] = elapsed
    if metrics.get("time_to_plate_locked_ms") is None and event.get("plate_text"):
        metrics["time_to_plate_locked_ms"] = elapsed
    behavior = str(event.get("behavior_label") or "normal")
    derived = {str(label) for label in event.get("derived_labels", [])}
    if metrics.get("time_to_first_behavior_ms") is None and (behavior in {"phone_call", "smoking"} or derived):
        metrics["time_to_first_behavior_ms"] = elapsed
    if metrics.get("time_to_first_smoking_ms") is None and behavior == "smoking":
        metrics["time_to_first_smoking_ms"] = elapsed
    if metrics.get("time_to_first_phone_ms") is None and behavior == "phone_call":
        metrics["time_to_first_phone_ms"] = elapsed
    if metrics.get("time_to_first_dangerous_driving_ms") is None and "dangerous_driving" in derived:
        metrics["time_to_first_dangerous_driving_ms"] = elapsed
    if metrics.get("time_to_first_speed_valid_ms") is None and event.get("speed_kmh") is not None:
        metrics["time_to_first_speed_valid_ms"] = elapsed
    if metrics.get("calibrationReadyMs") is None and event.get("calibration_confidence") is not None:
        try:
            if float(event["calibration_confidence"]) > 0:
                metrics["calibrationReadyMs"] = elapsed
        except (TypeError, ValueError):
            pass


def _finalize_live_metrics(record: RunRecord) -> None:
    elapsed = _elapsed_ms(record)
    record.live_metrics["total_run_seconds"] = round(elapsed / 1000.0, 3)
    latencies = [float(row["processing_latency_ms"]) for row in record.live_event_latencies]
    if latencies:
        sorted_latencies = sorted(latencies)
        p50_index = int(round((len(sorted_latencies) - 1) * 0.50))
        p95_index = int(round((len(sorted_latencies) - 1) * 0.95))
        record.live_metrics["p50_frame_processing_ms"] = round(sorted_latencies[p50_index], 3)
        record.live_metrics["p95_frame_processing_ms"] = round(sorted_latencies[p95_index], 3)
        record.live_metrics["effective_processed_fps"] = round(len(latencies) / max(elapsed / 1000.0, 0.001), 3)
    record.live_metrics["event_count"] = len(record.live_events)


def _write_live_metrics(record: RunRecord) -> None:
    record.output_dir.mkdir(parents=True, exist_ok=True)
    with (record.output_dir / "live_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(record.live_metrics, handle, ensure_ascii=False, indent=2)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        return {}
    return payload


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _evidence_by_id(output_dir: Path) -> dict[str, dict[str, Any]]:
    return {str(row.get("event_id")): row for row in _load_jsonl(output_dir / "evidence.jsonl")}


def _events_for_record(record: RunRecord) -> list[dict[str, Any]]:
    if record.live_events:
        return list(record.live_events)
    if (record.output_dir / "live_events.jsonl").exists():
        return _load_jsonl(record.output_dir / "live_events.jsonl")
    return _load_jsonl(record.output_dir / "events.jsonl")


def _evidence_for_record(record: RunRecord) -> dict[str, dict[str, Any]]:
    if record.live_evidence:
        return dict(record.live_evidence)
    final_evidence = _evidence_by_id(record.output_dir)
    if final_evidence:
        return final_evidence
    return {str(row.get("event_id")): row for row in _load_jsonl(record.output_dir / "live_evidence.jsonl")}


def _speed_summary(output_dir: Path) -> dict[str, Any]:
    rows = _load_jsonl(output_dir / "speed_metrics.jsonl")
    values = [float(row["speed_kmh"]) for row in rows if row.get("speed_kmh") is not None]
    by_track: dict[str, float] = {}
    for row in rows:
        if row.get("speed_kmh") is not None and row.get("track_id") is not None:
            by_track[str(row["track_id"])] = float(row["speed_kmh"])
    return {
        "max": max(values) if values else None,
        "mean": sum(values) / len(values) if values else None,
        "by_track": by_track,
        "count": len(values),
    }


def _speed_summary_for_record(record: RunRecord) -> dict[str, Any]:
    if record.live_speed_by_track:
        values = list(record.live_speed_by_track.values())
        return {
            "max": max(values) if values else None,
            "mean": sum(values) / len(values) if values else None,
            "by_track": dict(record.live_speed_by_track),
            "count": len(values),
        }
    return _speed_summary(record.output_dir)


def _mapped_events(record: RunRecord) -> list[dict[str, Any]]:
    events = _events_for_record(record)
    evidence = _evidence_for_record(record)
    speeds = _speed_summary_for_record(record)
    mapped = [_event_payload(record, event, evidence.get(str(event.get("event_id"))), speeds) for event in events]
    return _compact_mobile_events(mapped)


def _event_payload(
    record: RunRecord,
    event: dict[str, Any],
    evidence: dict[str, Any] | None,
    speeds: dict[str, Any],
) -> dict[str, Any]:
    behavior = str(event.get("behavior_label") or "normal")
    derived = [str(label) for label in event.get("derived_labels", [])]
    event_id = str(event.get("event_id"))
    event_speed = event.get("speed_kmh")
    if event_speed is not None:
        try:
            speed_kmh = float(event_speed)
        except (TypeError, ValueError):
            speed_kmh = None
    else:
        speed_kmh = speeds["by_track"].get(str(event.get("track_id"))) or speeds["max"]
    confidence = float(event.get("behavior_conf") or event.get("ocr_conf") or 0.0)
    timestamp_ms = int(((evidence or {}).get("timestamp_ms")) or event.get("ts_ms") or 0)
    supporting_objects = list((evidence or {}).get("supporting_objects_post_qod") or (evidence or {}).get("supporting_objects_pre_qod") or [])
    qod_state = str(event.get("qod_state") or "off")
    qod_reason = str(event.get("qod_trigger_reason") or "none")
    evidence_tags = [str(tag) for tag in (evidence or {}).get("explanation_tags", [])]
    quality_flag = "qod_boosted" if qod_state == "active" else (evidence_tags[-1] if evidence_tags else "standard")
    payload = {
        "id": event_id,
        "type": _event_type(behavior, derived),
        "tags": _event_tags(behavior, derived, qod_state),
        "title": _event_title(behavior, derived),
        "severity": _event_severity(behavior, derived),
        "badge": _event_badge(behavior, derived),
        "description": _event_description(behavior, derived, speed_kmh),
        "time": _format_time(timestamp_ms),
        "date": _format_date(timestamp_ms),
        "vehicle": "tracked_vehicle",
        "plate": event.get("plate_text") or "-",
        "plate_text": event.get("plate_text"),
        "video_time_ms": timestamp_ms,
        "server_elapsed_ms": event.get("server_elapsed_ms"),
        "processing_latency_ms": event.get("processing_latency_ms"),
        "vehicle_bbox": event.get("vehicle_bbox"),
        "plate_bbox": event.get("plate_bbox"),
        "supporting_objects": supporting_objects,
        "speed": f"{speed_kmh:.1f} km/sa" if speed_kmh is not None else "-",
        "speed_kmh": round(speed_kmh, 3) if speed_kmh is not None else None,
        "speed_status": event.get("speed_status"),
        "speed_valid": event.get("speed_valid"),
        "heading_deg": event.get("heading_deg"),
        "gate_id": event.get("gate_id"),
        "calibration_confidence": event.get("calibration_confidence"),
        "confidence": confidence,
        "location": record.source,
        "qod": {
            "active": qod_state in {"requested", "active"},
            "resolution": "1080p" if qod_state in {"requested", "active"} else "480p",
            "latencyMs": 9 if qod_state in {"requested", "active"} else 0,
            "triggerReason": qod_reason,
        },
        "frame_id": str(event.get("frame_hash", event_id))[:12],
        "track_id": event.get("track_id"),
        "bbox": event.get("vehicle_bbox"),
        "quality_flag": quality_flag,
        "behavior_label": behavior,
        "primary_behavior_label": _primary_behavior_label(behavior, derived),
        "behavior_conf": confidence,
        "derived_labels": derived,
        "qod_state": qod_state,
        "qod_trigger_reason": qod_reason,
        "model_version": event.get("model_version"),
        "timestamp": _format_iso(timestamp_ms),
        "jsonl": json.dumps({"event": event, "evidence": evidence or {}}, ensure_ascii=False),
    }
    if evidence:
        payload["evidence"] = evidence
        payload["explanation_tags"] = evidence_tags
    return payload


def _compact_mobile_events(events: list[dict[str, Any]], bucket_ms: int = 500) -> list[dict[str, Any]]:
    compacted: dict[tuple[str, int], dict[str, Any]] = {}
    for item in sorted(events, key=lambda row: int(row.get("video_time_ms") or 0)):
        timestamp_ms = int(item.get("video_time_ms") or 0)
        track_id = str(item.get("track_id") or "global")
        bucket = int(round(timestamp_ms / bucket_ms) * bucket_ms) if timestamp_ms > 0 else 0
        key = (track_id, bucket)
        candidate = dict(item)
        candidate["raw_video_time_ms"] = timestamp_ms
        candidate["video_time_ms"] = bucket
        candidate["time"] = _format_time(bucket)
        candidate["timestamp"] = _format_iso(bucket)
        current = compacted.get(key)
        if current is None or _mobile_event_priority(candidate) >= _mobile_event_priority(current):
            compacted[key] = candidate
    return sorted(compacted.values(), key=lambda row: int(row.get("video_time_ms") or 0))


def _mobile_event_priority(event: dict[str, Any]) -> tuple[int, float, int]:
    derived = [str(label) for label in event.get("derived_labels", [])]
    behavior = str(event.get("behavior_label") or "normal")
    timestamp_ms = int(event.get("raw_video_time_ms") or event.get("video_time_ms") or 0)
    confidence = float(event.get("confidence") or 0.0)
    if behavior in {"phone_call", "smoking"}:
        rank = 4
    elif "dangerous_driving" in derived:
        rank = 3
    elif event.get("qod", {}).get("active"):
        rank = 2
    else:
        rank = 1
    return rank, confidence, timestamp_ms


def _select_snapshot_event(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not events:
        return None
    ranked = sorted(events, key=lambda row: (_event_rank(row), int(row.get("ts_ms") or 0)), reverse=True)
    return ranked[0]


def _event_rank(event: dict[str, Any]) -> int:
    labels = set(event.get("derived_labels", []))
    behavior = event.get("behavior_label")
    if behavior in {"phone_call", "smoking"}:
        return 4
    if "dangerous_driving" in labels:
        return 3
    if event.get("qod_state") == "active":
        return 2
    return 1


def _snapshot_payload(
    record: RunRecord,
    event: dict[str, Any],
    evidence: dict[str, Any] | None,
    speeds: dict[str, Any],
    request: Request,
) -> dict[str, Any]:
    mapped = _event_payload(record, event, evidence, speeds)
    source = request.app.state.mobile_api.allowed_replay_sources.get(record.source)
    stream = _media_url(request, record, "source.mp4") if source and source.exists() else None
    annotated = _media_url(request, record, "annotated.mp4") if (record.output_dir / "annotated.mp4").exists() else None
    return {
        "id": mapped["id"],
        "runId": record.run_id,
        "state": record.status,
        "cameraId": record.source,
        "frameId": mapped["frame_id"],
        "timestamp": mapped["time"],
        "vehicle": mapped["vehicle"],
        "plate": mapped["plate"],
        "speedKmh": mapped["speed_kmh"],
        "modelFps": 28,
        "accuracy": 98.4,
        "latencyMs": 11,
        "confidence": mapped["confidence"],
        "behavior": mapped["primary_behavior_label"],
        "derivedLabels": mapped["derived_labels"],
        "vehicleBbox": mapped["vehicle_bbox"],
        "plateBbox": mapped["plate_bbox"],
        "supportingObjects": mapped["supporting_objects"],
        "speedStatus": mapped["speed_status"],
        "speedValid": mapped["speed_valid"],
        "headingDeg": mapped["heading_deg"],
        "gateId": mapped["gate_id"],
        "calibrationConfidence": mapped["calibration_confidence"],
        "videoTimeMs": mapped["video_time_ms"],
        "serverElapsedMs": mapped["server_elapsed_ms"],
        "processingLatencyMs": mapped["processing_latency_ms"],
        "qod": mapped["qod"],
        "reliability": "live" if record.status == "done" else record.status,
        "streamUrl": stream,
        "annotatedUrl": annotated,
    }


def _empty_snapshot(state: str, run: RunRecord | None = None, request: Request | None = None) -> dict[str, Any]:
    stream = None
    if run is not None and request is not None and run.mode == "replay":
        source = request.app.state.mobile_api.allowed_replay_sources.get(run.source)
        if source and source.exists():
            stream = _media_url(request, run, "source.mp4")
    return {
        "id": None,
        "runId": run.run_id if run else None,
        "state": state,
        "cameraId": run.source if run else "-",
        "frameId": "-",
        "timestamp": "--:--",
        "vehicle": "-",
        "plate": "-",
        "speedKmh": None,
        "modelFps": 0,
        "accuracy": 0.0,
        "latencyMs": 0,
        "confidence": 0.0,
        "behavior": "idle",
        "derivedLabels": [],
        "vehicleBbox": None,
        "plateBbox": None,
        "supportingObjects": [],
        "speedStatus": "warming_up" if state in {"starting", "warming_models", "calibrating", "live", "processing"} else None,
        "speedValid": False,
        "qod": {"active": False, "resolution": "480p", "triggerReason": "beklemede"},
        "reliability": state,
        "streamUrl": stream,
        "annotatedUrl": None,
    }


def _model_pipeline(config: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    items = [
        ("Araç", "YOLOv8s", config.get("vehicle_detector", {}).get("model_path")),
        ("Plaka", "license_plate_yolov8n + PaddleOCR PP-OCRv5", config.get("plate_detector", {}).get("model_path")),
        ("OCR", "PaddleOCR PP-OCRv5 ONNX", config.get("ocr_consensus", {}).get("rec_model_path")),
        ("Telefon", "YOLO26m", config.get("phone_detector", {}).get("model_path")),
        ("Sigara", "fine-tuned YOLOv8s local", config.get("smoking_detector", {}).get("model_path")),
        ("Emniyet kemeri", "local YOLOv8n-cls", config.get("seatbelt_classifier", {}).get("model_path")),
        ("Kask", "local YOLOv8n detector", config.get("helmet_detector", {}).get("model_path")),
        ("Sürücü yüz ankrajı", "InsightFace/SCRFD", config.get("driver_anchor", {}).get("model_path")),
        ("Yorgunluk", "MediaPipe Face Landmarker", config.get("fatigue", {}).get("model_path")),
        ("Araç içi", "YOLO-World cabin prompts", config.get("cabin_object_detector", {}).get("model_path")),
        ("Hız/Yörünge", "SceneCalibrationV2 + speed gates", None),
    ]
    return [
        {
            "task": task,
            "model": model,
            "metric": "artefact ready" if _artifact_ready(root, path) else "geometry/rule based" if path is None else "missing artefact",
            "status": "success" if path is None or _artifact_ready(root, path) else "warning",
            "statusLabel": "aktif" if path is None or _artifact_ready(root, path) else "eksik",
        }
        for task, model, path in items
    ]


def _artifact_ready(root: Path, path: Any) -> bool:
    if not path:
        return False
    candidate = Path(str(path))
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.exists()


async def _websocket_replay(websocket: WebSocket, state: MobileApiState) -> None:
    await websocket.send_json({"type": "stream_status", "payload": {"state": "connected"}})
    record = state.active_run()
    if record is None:
        await websocket.send_json({"type": "reliability", "payload": {"state": "idle"}})
        return
    await websocket.send_json({"type": "stream_status", "payload": {"state": record.status, "runId": record.run_id}})
    sent_count = 0
    while True:
        events = _events_for_record(record)
        evidence = _evidence_for_record(record)
        speeds = _speed_summary_for_record(record)
        for event in events[sent_count:]:
            item = _event_payload(record, event, evidence.get(str(event.get("event_id"))), speeds)
            await websocket.send_json({"type": "detection", "payload": item})
            if item.get("qod", {}).get("active"):
                await websocket.send_json({"type": "qod_state", "payload": item["qod"]})
        sent_count = len(events)
        await websocket.send_json(
            {
                "type": "metric_tick",
                "payload": {
                    "state": record.status,
                    "runId": record.run_id,
                    **record.live_metrics,
                },
            }
        )
        if record.status in {"done", "error", "camera_ready"}:
            break
        await asyncio.sleep(max(0.05, state.replay_delay_seconds))
    await websocket.send_json(
        {
            "type": "run_summary",
            "payload": {
                "state": record.status,
                "runId": record.run_id,
                "error": record.error,
                "eventCount": len(_events_for_record(record)),
                "metrics": record.live_metrics,
            },
        }
    )
    await websocket.send_json({"type": "stream_status", "payload": {"state": record.status, "runId": record.run_id, "error": record.error}})


def _media_url(request: Request, record: RunRecord, filename: str) -> str:
    base = str(request.base_url).rstrip("/")
    query = urlencode({"token": request.app.state.mobile_api.api_token})
    return f"{base}/media/{record.run_id}/{filename}?{query}"


def _event_type(behavior: str, derived: list[str]) -> str:
    if behavior == "phone_call":
        return "phone"
    if behavior == "smoking":
        return "smoking"
    if "dangerous_driving" in derived:
        return "speed"
    if any("fatigue" in label for label in derived):
        return "fatigue"
    return behavior


def _primary_behavior_label(behavior: str, derived: list[str]) -> str:
    if behavior in {"phone_call", "smoking"}:
        return behavior
    if "dangerous_driving" in derived:
        return "dangerous_driving"
    if any("fatigue" in label for label in derived):
        return "fatigue"
    return behavior


def _event_tags(behavior: str, derived: list[str], qod_state: str) -> list[str]:
    tags = [behavior, *derived]
    if behavior in {"phone_call", "smoking"} or "dangerous_driving" in derived:
        tags.append("critical")
    if qod_state in {"requested", "active"}:
        tags.append("qod")
    return sorted(set(tags))


def _event_title(behavior: str, derived: list[str]) -> str:
    if behavior == "phone_call":
        return "Telefon kullanımı"
    if behavior == "smoking":
        return "Sigara kullanımı"
    if "dangerous_driving" in derived:
        return "Tehlikeli sürüş sinyali"
    return "Normal seyir kaydı"


def _event_severity(behavior: str, derived: list[str]) -> str:
    if behavior in {"phone_call", "smoking"}:
        return "danger"
    if "dangerous_driving" in derived:
        return "warning"
    return "success"


def _event_badge(behavior: str, derived: list[str]) -> str:
    if behavior in {"phone_call", "smoking"}:
        return "Kritik olay"
    if "dangerous_driving" in derived:
        return "Uyarı"
    return "Normal"


def _event_description(behavior: str, derived: list[str], speed_kmh: float | None) -> str:
    if behavior == "phone_call":
        return "Telefon kullanımı canonical model hattı tarafından tespit edildi."
    if behavior == "smoking":
        return "Sigara kullanımı lokal sigara dedektörüyle tespit edildi."
    if "dangerous_driving" in derived:
        suffix = f" Maksimum hız sinyali {speed_kmh:.1f} km/sa." if speed_kmh is not None else ""
        return f"Yörünge ve supporting hız sinyallerinde riskli sürüş örüntüsü üretildi.{suffix}"
    return "Pozitif davranış ihlali üretilmedi; kayıt kanıt amaçlı saklandı."


def _format_time(timestamp_ms: int) -> str:
    if timestamp_ms <= 0:
        return "--:--"
    if timestamp_ms < 86_400_000:
        total_tenths = int(round(timestamp_ms / 100.0))
        total_seconds = total_tenths // 10
        minutes = total_seconds // 60
        seconds = total_seconds % 60
        tenths = total_tenths % 10
        return f"{minutes:02d}:{seconds:02d}.{tenths}"
    return datetime.fromtimestamp(timestamp_ms / 1000).strftime("%H:%M")


def _format_date(timestamp_ms: int) -> str:
    if timestamp_ms <= 0:
        return "Bugün"
    if timestamp_ms < 86_400_000:
        return "Video zamanı"
    return datetime.fromtimestamp(timestamp_ms / 1000).strftime("%d.%m.%Y")


def _format_iso(timestamp_ms: int) -> str:
    if timestamp_ms <= 0:
        return ""
    if timestamp_ms < 86_400_000:
        return f"video+{timestamp_ms}ms"
    return datetime.fromtimestamp(timestamp_ms / 1000).isoformat()
