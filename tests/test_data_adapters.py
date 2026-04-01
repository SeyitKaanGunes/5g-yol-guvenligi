from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.data.bootstrap_behavior import bootstrap_behavior_dataset
from pipeline.data.registry import get_adapter
from pipeline.runtime.components import DetectionResult
from pipeline.schemas import BoundingBox


@pytest.mark.parametrize(
    ("source", "task"),
    [
        ("dmd", "behavior"),
        ("drive-and-act", "behavior"),
        ("open-images-v7", "behavior"),
    ],
)
def test_dataset_adapter_builds_manifest(tmp_path: Path, source: str, task: str) -> None:
    dataset_root = tmp_path / source
    dataset_root.mkdir(parents=True)
    (dataset_root / "license.tag").write_text("custom-research-only", encoding="utf-8")
    record = {
        "sample_id": "sample-1",
        "split": "train",
        "file_path": "image.jpg",
        "frame_ts_ms": 0,
        "restricted": False,
    }
    if task == "behavior":
        record["behavior_label"] = "normal"
    if task == "plate_ocr":
        record["plate_text"] = "34ABC123"
    (dataset_root / "adapter_records.json").write_text(json.dumps([record]), encoding="utf-8")

    adapter = get_adapter(source, dataset_root)
    adapter.validate()
    manifest = adapter.build_manifest_records()
    assert len(manifest) == 1
    assert manifest[0].task == task
    assert manifest[0].license_tag == "custom-research-only"


def test_ufpr_alpr_raw_importer(tmp_path: Path) -> None:
    dataset_root = tmp_path / "ufpr"
    image_dir = dataset_root / "train"
    image_dir.mkdir(parents=True)
    (dataset_root / "license.tag").write_text("custom-research-only", encoding="utf-8")
    image_path = image_dir / "frame_001.png"
    image_path.write_bytes(b"fake")
    annotation = image_dir / "frame_001.json"
    annotation.write_text(
        json.dumps(
            {
                "vehicle_bbox": {"x_min": 1, "y_min": 2, "x_max": 30, "y_max": 40},
                "plate_bbox": {"x_min": 10, "y_min": 20, "x_max": 25, "y_max": 30},
                "plate_text": "34ABC123",
            }
        ),
        encoding="utf-8",
    )
    manifest = get_adapter("ufpr-alpr", dataset_root).build_manifest_records()
    assert len(manifest) == 2
    assert {record.task for record in manifest} == {"plate_det", "plate_ocr"}


def test_ccpd_raw_importer(tmp_path: Path) -> None:
    dataset_root = tmp_path / "ccpd"
    image_dir = dataset_root / "ccpd_base"
    image_dir.mkdir(parents=True)
    split_dir = dataset_root / "split"
    split_dir.mkdir(parents=True)
    (dataset_root / "license.tag").write_text("custom-research-only", encoding="utf-8")
    image_path = image_dir / "025-95_113-154&383_386&473-386&473_177&473_177&383_154&383-0_0_22_27_27_33_16-68-53.jpg"
    image_path.write_bytes(b"fake")
    (split_dir / "train.txt").write_text(f"ccpd_base/{image_path.name}\n", encoding="utf-8")
    (split_dir / "val.txt").write_text("", encoding="utf-8")
    (split_dir / "test.txt").write_text("", encoding="utf-8")
    manifest = get_adapter("ccpd", dataset_root).build_manifest_records()
    assert len(manifest) == 2
    assert manifest[0].plate_bbox is not None
    assert manifest[1].plate_text is not None


def test_ufpr_sr_raw_importer(tmp_path: Path) -> None:
    dataset_root = tmp_path / "ufpr_sr"
    track_dir = dataset_root / "train" / "track_001"
    track_dir.mkdir(parents=True)
    (dataset_root / "license.tag").write_text("custom-research-only", encoding="utf-8")
    (track_dir / "lr_001.png").write_bytes(b"fake")
    annotation = track_dir / "track_001.json"
    annotation.write_text(
        json.dumps(
            {
                "track_id": "track_001",
                "plate_text": "34ABC123",
                "images": [{"path": "train/track_001/lr_001.png", "frame_ts_ms": 10}],
            }
        ),
        encoding="utf-8",
    )
    manifest = get_adapter("ufpr-sr-plates", dataset_root).build_manifest_records()
    assert len(manifest) == 1
    assert manifest[0].task == "plate_ocr"
    assert manifest[0].plate_text == "34ABC123"


class FakeBootstrapDetector:
    def predict(self, frame):  # noqa: ANN001
        height, width = frame.shape[:2]
        bbox = BoundingBox(x_min=10, y_min=20, x_max=width - 10, y_max=height - 20)
        return [DetectionResult(vehicle_bbox=bbox, vehicle_conf=0.9, plate_bbox=None, plate_conf=None)]


def test_bootstrap_behavior_uses_vehicle_roi(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    video_path = tmp_path / "video_1.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(12):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    output_root = tmp_path / "bootstrap_roi"
    manifest_path = bootstrap_behavior_dataset(
        [video_path],
        output_root,
        detector=FakeBootstrapDetector(),
        frame_stride=3,
        clip_length=4,
        clip_step=1,
    )
    manifest = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert manifest
    first_clip = json.loads(Path(manifest[0]["file_path"]).read_text(encoding="utf-8"))
    first_image = Path(first_clip["frames"][0])
    image = cv2.imread(str(first_image))
    assert image.shape[0] < 240
    assert image.shape[1] < 320
