from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from pipeline.mobile_api import MobileApiState, create_mobile_api_app
from pipeline.schemas import EventRecord, EvidenceRecord


API_TOKEN = "test-mobile-api-token"
AUTH_HEADERS = {"X-API-Token": API_TOKEN}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")


def _fake_runner(input_path: Path, _config_path: Path, output_dir: Path, *, event_callback=None, model_cache=None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    event = {
        "event_id": "evt-phone-1",
        "video_or_stream_id": input_path.name,
        "ts_ms": 1780749724952,
        "track_id": "1",
        "vehicle_bbox": {"x_min": 10, "y_min": 20, "x_max": 100, "y_max": 140},
        "plate_bbox": {"x_min": 20, "y_min": 110, "x_max": 80, "y_max": 128},
        "plate_text": "34TC8532",
        "ocr_conf": 0.91,
        "behavior_label": "phone_call",
        "behavior_conf": 0.97,
        "qod_state": "active",
        "qod_trigger_reason": "borderline_behavior",
        "derived_labels": ["phone_call", "driver_distraction"],
        "frame_hash": "abcdef1234567890",
        "model_version": "v1.2.0",
    }
    evidence = {
        "event_id": "evt-phone-1",
        "track_id": "1",
        "timestamp_ms": 1000,
        "frame_hash": "abcdef1234567890",
        "model_version": "v1.2.0",
        "driver_roi_bbox": {"x_min": 40, "y_min": 30, "x_max": 80, "y_max": 90},
        "qod_trigger_reason": "borderline_behavior",
        "derived_labels": ["phone_call", "driver_distraction"],
        "explanation_tags": ["behavior:phone_call", "direct_cell_phone"],
    }
    if event_callback is not None:
        event_callback(
            EventRecord(**event),
            EvidenceRecord(**evidence),
            {
                "frame_index": 4,
                "speed_valid": True,
                "speed_status": "valid",
                "speed_kmh": 7.73,
                "heading_deg": 12.0,
                "gate_id": "gate_2",
                "calibration_confidence": 0.91,
            },
        )
    _write_jsonl(output_dir / "events.jsonl", [event])
    _write_jsonl(output_dir / "evidence.jsonl", [evidence])
    _write_jsonl(
        output_dir / "speed_metrics.jsonl",
        [{"track_id": "1", "speed_kmh": 7.73, "speed_status": "valid", "timestamp_ms": 1000}],
    )
    (output_dir / "scene_geometry.json").write_text("{}", encoding="utf-8")
    (output_dir / "trajectory_metrics.jsonl").write_text("", encoding="utf-8")
    (output_dir / "fatigue_metrics.jsonl").write_text("", encoding="utf-8")


def _write_config(tmp_path: Path) -> Path:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"model")
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        json.dumps(
            {
                "vehicle_detector": {"model_path": str(model_path)},
                "plate_detector": {"model_path": str(model_path)},
                "ocr_consensus": {"rec_model_path": str(model_path)},
                "phone_detector": {"model_path": str(model_path)},
                "smoking_detector": {"model_path": str(model_path)},
                "driver_anchor": {"model_path": str(model_path)},
                "fatigue": {"model_path": str(model_path)},
                "cabin_object_detector": {"model_path": str(model_path)},
            }
        ),
        encoding="utf-8",
    )
    return config_path


def _client(tmp_path: Path) -> TestClient:
    (tmp_path / "video_2.mp4").write_bytes(b"video")
    app = create_mobile_api_app(
        project_root=tmp_path,
        config_path=_write_config(tmp_path),
        output_root=tmp_path / "runs",
        api_token=API_TOKEN,
        live_runner=_fake_runner,
        replay_delay_seconds=0.0,
        auto_warmup=False,
    )
    return TestClient(app)


def _start_run(client: TestClient) -> dict:
    response = client.post("/api/v1/runs", json={"source": "video_2.mp4", "mode": "replay"}, headers=AUTH_HEADERS)
    assert response.status_code == 200
    for _ in range(20):
        runs = client.get("/api/v1/runs", headers=AUTH_HEADERS).json()["items"]
        if runs and runs[0]["status"] == "done":
            return runs[0]
        time.sleep(0.01)
    raise AssertionError("run did not complete")


def test_mobile_api_maps_canonical_outputs_to_frontend_contract(tmp_path: Path) -> None:
    client = _client(tmp_path)

    run = _start_run(client)
    assert run["source"] == "video_2.mp4"

    events = client.get("/api/v1/events", headers=AUTH_HEADERS).json()["items"]
    assert events[0]["id"] == "evt-phone-1"
    assert events[0]["type"] == "phone"
    assert events[0]["behavior_label"] == "phone_call"
    assert events[0]["plate"] == "34TC8532"
    assert events[0]["video_time_ms"] == 1000
    assert events[0]["vehicle_bbox"]["x_min"] == 10
    assert events[0]["speed_kmh"] == 7.73
    assert "direct_cell_phone" in events[0]["explanation_tags"]

    detail = client.get("/api/v1/events/evt-phone-1", headers=AUTH_HEADERS).json()
    assert detail["track_id"] == "1"
    assert detail["bbox"]["x_min"] == 10
    assert "jsonl" in detail

    snapshot = client.get("/api/v1/live/snapshot", headers=AUTH_HEADERS).json()
    assert snapshot["behavior"] == "phone_call"
    assert snapshot["plate"] == "34TC8532"
    assert f"/media/{run['runId']}/source.mp4?token=" in snapshot["streamUrl"]
    assert snapshot["annotatedUrl"] is None
    assert snapshot["vehicleBbox"]["x_min"] == 10
    assert snapshot["speedStatus"] == "valid"

    manifest = client.get("/api/v1/stream/manifest", headers=AUTH_HEADERS).json()
    assert "/source.mp4?token=" in manifest["videoUrl"]
    assert manifest["annotatedUrl"] is None
    assert manifest["mediaType"] == "video/mp4"
    source_response = client.get(f"/media/{run['runId']}/source.mp4?token={API_TOKEN}")
    assert source_response.status_code == 200
    assert source_response.content == b"video"


def test_mobile_api_supports_models_qod_invalid_source_and_camera_mode(tmp_path: Path) -> None:
    client = _client(tmp_path)

    models = client.get("/api/v1/models", headers=AUTH_HEADERS).json()
    assert models["pipeline"]
    assert all(item["status"] == "success" for item in models["pipeline"])

    qod = client.post("/api/v1/qod/elevate", json={"qod_trigger_reason": "manual_demo"}, headers=AUTH_HEADERS).json()
    assert qod["qodActive"] is True
    assert qod["qodTriggerReason"] == "manual_demo"

    invalid = client.post("/api/v1/runs", json={"source": "missing.mp4", "mode": "replay"}, headers=AUTH_HEADERS)
    assert invalid.status_code == 404

    camera = client.post("/api/v1/runs", json={"source": "0", "mode": "camera"}, headers=AUTH_HEADERS).json()
    assert camera["status"] == "camera_ready"


def test_mobile_api_websocket_replays_detection(tmp_path: Path) -> None:
    client = _client(tmp_path)
    _start_run(client)

    with client.websocket_connect(f"/ws/events?token={API_TOKEN}") as websocket:
        messages = [websocket.receive_json() for _ in range(5)]

    assert messages[0]["type"] == "stream_status"
    detections = [item for item in messages if item["type"] == "detection"]
    assert detections
    assert detections[0]["payload"]["id"] == "evt-phone-1"
    done_messages = [item for item in messages if item["type"] == "stream_status" and item["payload"]["state"] == "done"]
    assert done_messages


def test_mobile_api_requires_token_for_rest_media_and_websocket(tmp_path: Path) -> None:
    client = _client(tmp_path)

    assert client.get("/api/v1/models").status_code == 401
    assert client.get("/media/no-run/annotated.mp4").status_code == 401

    with pytest.raises(Exception):
        with client.websocket_connect("/ws/events"):
            pass


def test_mobile_api_rejects_second_processing_run(tmp_path: Path) -> None:
    (tmp_path / "video_2.mp4").write_bytes(b"video")
    config_path = _write_config(tmp_path)
    state = MobileApiState(
        project_root=tmp_path,
        config_path=config_path,
        output_root=tmp_path / "runs",
        api_token=API_TOKEN,
        live_runner=_fake_runner,
    )
    first = state.create_replay_run("video_2.mp4")
    assert first.status == "starting"

    with pytest.raises(HTTPException) as exc_info:
        state.create_replay_run("video_2.mp4")
    assert exc_info.value.status_code == 409
