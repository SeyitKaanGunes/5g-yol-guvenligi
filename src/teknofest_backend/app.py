from __future__ import annotations

import asyncio

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import BackendSettings, settings
from .schemas import DashboardSummary, DetectionEvent, LiveSession, QoDState, QoDToggleRequest, VerificationRequest, VerificationResult
from .service import RoadSafetyService


def create_app(custom_settings: BackendSettings | None = None) -> FastAPI:
    active_settings = custom_settings or settings
    service = RoadSafetyService(active_settings)

    app = FastAPI(
        title="TEKNOFEST Safety Backend",
        version="0.1.0",
        summary="FastAPI backend for the mobile road-safety demo.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(f"{active_settings.api_prefix}/number-verification", response_model=VerificationResult)
    def verify_number(payload: VerificationRequest) -> VerificationResult:
        try:
            return service.verify_number(payload.phoneNumber)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post(f"{active_settings.api_prefix}/qod/enable", response_model=QoDState)
    def enable_qod(payload: QoDToggleRequest) -> QoDState:
        return service.enable_qod(payload.sessionId, payload.reason)

    @app.post(f"{active_settings.api_prefix}/qod/disable", response_model=QoDState)
    def disable_qod(payload: QoDToggleRequest) -> QoDState:
        return service.disable_qod(payload.sessionId)

    @app.get(f"{active_settings.api_prefix}/dashboard", response_model=DashboardSummary)
    def dashboard() -> DashboardSummary:
        return service.get_dashboard()

    @app.get(f"{active_settings.api_prefix}/live-session", response_model=LiveSession | None)
    def live_session() -> LiveSession | None:
        return service.get_live_session()

    @app.get(f"{active_settings.api_prefix}/events", response_model=list[DetectionEvent])
    def events() -> list[DetectionEvent]:
        return service.get_event_history()

    @app.websocket(f"{active_settings.ws_prefix}/sessions/{{session_id}}/events")
    async def session_events(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        try:
            while True:
                for event in service.get_live_script():
                    if event.cameraLabel is None:
                        event.cameraLabel = service.live_session.cameraLabel
                    await websocket.send_text(event.model_dump_json())
                    await asyncio.sleep(active_settings.ws_interval_ms / 1000.0)
        except WebSocketDisconnect:
            return

    return app


app = create_app()
