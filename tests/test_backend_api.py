from fastapi.testclient import TestClient

from teknofest_backend.app import create_app
from teknofest_backend.config import BackendSettings


def make_settings() -> BackendSettings:
    settings = BackendSettings.from_env()
    settings.database_url = "sqlite+pysqlite:///:memory:"
    settings.redis_url = ""
    return settings


def test_backend_core_endpoints() -> None:
    app = create_app(make_settings())
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    verification = client.post(
        "/api/number-verification",
        json={"phoneNumber": "05325554567"},
    )
    assert verification.status_code == 200
    assert verification.json()["status"] == "verified"

    live_session = client.get("/api/live-session")
    assert live_session.status_code == 200
    assert live_session.json()["protocol"] == "hls"

    dashboard = client.get("/api/dashboard")
    assert dashboard.status_code == 200
    assert dashboard.json()["activeSession"] is not None

    events = client.get("/api/events")
    assert events.status_code == 200
    event_payload = events.json()
    assert len(event_payload) > 0
    motorcycle_events = [
        event
        for event in event_payload
        if event.get("vehicleClass") == "motorcycle" or event.get("vehicleType") == "motorcycle"
    ]
    assert motorcycle_events
    assert {event.get("vehicleTypeModel") for event in motorcycle_events} == {"yolo-coco"}


def test_qod_toggle_roundtrip() -> None:
    app = create_app(make_settings())
    client = TestClient(app)

    enabled = client.post(
        "/api/qod/enable",
        json={"sessionId": "session-istanbul-001", "reason": "vehicle_scan"},
    )
    assert enabled.status_code == 200
    assert enabled.json()["enabled"] is True

    disabled = client.post(
        "/api/qod/disable",
        json={"sessionId": "session-istanbul-001"},
    )
    assert disabled.status_code == 200
    assert disabled.json()["enabled"] is False
