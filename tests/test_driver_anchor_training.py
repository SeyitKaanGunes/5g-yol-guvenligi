from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.training.driver_anchor import build_driver_anchor_yolo_dataset


def test_build_driver_anchor_yolo_dataset(tmp_path: Path) -> None:
    image_path = tmp_path / "vehicle.jpg"
    cv2.imwrite(str(image_path), np.zeros((120, 200, 3), dtype=np.uint8))
    annotation_path = tmp_path / "driver_anchor_annotations.jsonl"
    annotation_path.write_text(
        json.dumps(
            {
                "sample_id": "sample-1",
                "split": "train",
                "vehicle_crop_path": str(image_path),
                "annotations": [
                    {"label": "driver_head", "bbox": {"x_min": 20, "y_min": 10, "x_max": 70, "y_max": 60}},
                    {"label": "front_passenger_head", "bbox": {"x_min": 110, "y_min": 12, "x_max": 160, "y_max": 62}},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    labeled_samples = build_driver_anchor_yolo_dataset([annotation_path], workspace)
    assert labeled_samples == 1
    label_files = list((workspace / "labels" / "train").glob("*.txt"))
    assert len(label_files) == 1
    label_text = label_files[0].read_text(encoding="utf-8")
    assert label_text.count("\n") == 1
    assert label_text.startswith("0 ")
