from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.data.dataset_workflow import _resolve_google_drive_download_url, fetch_dataset, stage_dataset, verify_dataset
from pipeline.exceptions import DatasetValidationError


def test_fetch_manual_dataset_writes_instructions(tmp_path: Path) -> None:
    target_root = tmp_path / "downloads" / "ufpr_alpr"
    fetch_dataset("ufpr-alpr", target_root)
    instructions = target_root / "MANUAL_DOWNLOAD_REQUIRED.txt"
    assert instructions.exists()
    assert "UFPR-ALPR" in instructions.read_text(encoding="utf-8")


def test_stage_manual_dataset_writes_license_tag(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir(parents=True)
    target_root.mkdir(parents=True)
    (target_root / "README.md").write_text("placeholder", encoding="utf-8")
    train_dir = source_root / "train"
    train_dir.mkdir()
    image_path = train_dir / "frame_001.png"
    image_path.write_bytes(b"fake")
    annotation_path = train_dir / "frame_001.json"
    annotation_path.write_text(
        '{"vehicle_bbox":{"x_min":1,"y_min":2,"x_max":30,"y_max":40},"plate_bbox":{"x_min":10,"y_min":20,"x_max":25,"y_max":30},"plate_text":"34ABC123"}',
        encoding="utf-8",
    )

    staged_path = stage_dataset("ufpr-alpr", source_root, target_root)
    assert staged_path == target_root.resolve()
    assert (target_root / "license.tag").exists()
    assert verify_dataset("ufpr-alpr", target_root) == 2


def test_stage_rejects_dirty_target(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir(parents=True)
    target_root.mkdir(parents=True)
    (source_root / "payload.bin").write_bytes(b"x")
    (target_root / "unexpected.bin").write_bytes(b"y")
    with pytest.raises(DatasetValidationError):
        stage_dataset("ufpr-alpr", source_root, target_root)


def test_resolve_google_drive_download_url(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        def __enter__(self):  # noqa: ANN001
            return self

        def __exit__(self, exc_type, exc, tb):  # noqa: ANN001
            return False

        def read(self) -> bytes:
            return (
                b'<form action="https://drive.usercontent.google.com/download" method="get">'
                b'<input type="hidden" name="id" value="abc">'
                b'<input type="hidden" name="confirm" value="t">'
                b'<input type="hidden" name="uuid" value="uuid-1">'
                b"</form>"
            )

    monkeypatch.setattr("pipeline.data.dataset_workflow.urlopen", lambda request, timeout=60: FakeResponse())
    url = _resolve_google_drive_download_url("abc")
    assert url.startswith("https://drive.usercontent.google.com/download?")
    assert "id=abc" in url
    assert "confirm=t" in url
