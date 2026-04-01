from __future__ import annotations

import json
from pathlib import Path

import cv2
import torch

from pipeline.data.bootstrap_behavior import bootstrap_behavior_dataset
from pipeline.models import build_tsm_model
from pipeline.runtime.components import DetectionResult
from pipeline.schemas import BoundingBox, ManifestRecord
from pipeline.utils.jsonl import read_jsonl


class _FakeDetector:
    def predict(self, frame):  # noqa: ANN001
        height, width = frame.shape[:2]
        return [
            DetectionResult(
                vehicle_bbox=BoundingBox(
                    x_min=int(width * 0.25),
                    y_min=int(height * 0.20),
                    x_max=int(width * 0.75),
                    y_max=int(height * 0.80),
                ),
                vehicle_conf=0.9,
            )
        ]


def _write_video(path: Path, frame_count: int = 20) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for index in range(frame_count):
        frame = torch.zeros((180, 320, 3), dtype=torch.uint8).numpy()
        cv2.putText(frame, f"f{index}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def test_build_tsm_model_forward_shape() -> None:
    model = build_tsm_model(3, num_segments=8, pretrained=False)
    clip = torch.randn(2, 8, 3, 64, 64)
    logits = model(clip)
    assert logits.shape == (2, 3)


def test_bootstrap_behavior_dataset_writes_clip_manifests(tmp_path: Path) -> None:
    video_path = tmp_path / "video_1.mp4"
    _write_video(video_path)
    manifest_path = bootstrap_behavior_dataset(
        [video_path],
        tmp_path / "behavior_bootstrap",
        detector=_FakeDetector(),
        frame_stride=1,
        clip_length=8,
        clip_step=4,
    )
    records = read_jsonl(manifest_path, ManifestRecord)
    assert records
    clip_payload = json.loads(Path(records[0].file_path).read_text(encoding="utf-8"))
    assert len(clip_payload["frames"]) == 8
    assert all(Path(frame_path).exists() for frame_path in clip_payload["frames"])
