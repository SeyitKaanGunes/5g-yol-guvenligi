"""Driver-anchor detector egitimi."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2

from pipeline.exceptions import ModelArtifactError
from pipeline.training.common import ensure_dependency, prepare_artifact_dir, write_metrics

DRIVER_ANCHOR_LABEL_TO_INDEX = {
    "driver_head": 0,
    "front_passenger_head": 1,
}


def _to_yolo_bbox(x_min: int, y_min: int, x_max: int, y_max: int, width: int, height: int) -> tuple[float, float, float, float]:
    cx = ((x_min + x_max) / 2) / width
    cy = ((y_min + y_max) / 2) / height
    bw = (x_max - x_min) / width
    bh = (y_max - y_min) / height
    return cx, cy, bw, bh


def build_driver_anchor_yolo_dataset(annotation_paths: list[Path], workspace: Path) -> int:
    images_root = workspace / "images"
    labels_root = workspace / "labels"
    labeled_samples = 0
    for annotation_path in annotation_paths:
        with annotation_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                if not raw_line.strip():
                    continue
                record = json.loads(raw_line)
                annotations = [
                    annotation
                    for annotation in record.get("annotations", [])
                    if annotation.get("label") in DRIVER_ANCHOR_LABEL_TO_INDEX
                ]
                if not annotations:
                    continue
                image_path = Path(str(record["vehicle_crop_path"]))
                image = cv2.imread(str(image_path))
                if image is None:
                    msg = f"Driver-anchor araci goruntusu okunamadi: {image_path}"
                    raise ModelArtifactError(msg)
                split = str(record.get("split", "train"))
                if split not in {"train", "val", "test"}:
                    split = "train"
                target_image_dir = images_root / split
                target_label_dir = labels_root / split
                target_image_dir.mkdir(parents=True, exist_ok=True)
                target_label_dir.mkdir(parents=True, exist_ok=True)
                target_stem = f"{record['sample_id']}_{image_path.stem}"
                target_image_path = target_image_dir / f"{target_stem}{image_path.suffix}"
                shutil.copy2(image_path, target_image_path)
                height, width = image.shape[:2]
                label_lines: list[str] = []
                for annotation in annotations:
                    bbox = annotation.get("bbox")
                    if bbox is None:
                        continue
                    bbox_tuple = _to_yolo_bbox(
                        int(bbox["x_min"]),
                        int(bbox["y_min"]),
                        int(bbox["x_max"]),
                        int(bbox["y_max"]),
                        width,
                        height,
                    )
                    label_lines.append(
                        f"{DRIVER_ANCHOR_LABEL_TO_INDEX[str(annotation['label'])]} "
                        + " ".join(f"{value:.6f}" for value in bbox_tuple)
                    )
                if not label_lines:
                    continue
                (target_label_dir / f"{target_stem}.txt").write_text("\n".join(label_lines), encoding="utf-8")
                labeled_samples += 1
    if labeled_samples == 0:
        joined = ", ".join(str(path) for path in annotation_paths)
        msg = f"Driver-anchor egitimi icin etiketli ornek bulunamadi: {joined}"
        raise ModelArtifactError(msg)
    dataset_yaml = workspace / "dataset.yaml"
    dataset_yaml.write_text(
        "\n".join(
            [
                f"path: {workspace.resolve()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "names:",
                "  0: driver_head",
                "  1: front_passenger_head",
            ]
        ),
        encoding="utf-8",
    )
    return labeled_samples


def train_driver_anchor(config_path: Path, annotation_paths: list[Path]) -> None:
    ensure_dependency("ultralytics")
    ensure_dependency("cv2")

    from ultralytics import YOLO

    config, output_dir = prepare_artifact_dir(config_path)
    workspace = output_dir / "yolo_dataset"
    workspace.mkdir(parents=True, exist_ok=True)
    labeled_samples = build_driver_anchor_yolo_dataset(annotation_paths, workspace)
    model = YOLO(f"{config['model']['variant']}.pt")
    train_result = model.train(
        data=str(workspace / "dataset.yaml"),
        epochs=int(config["training"]["epochs"]),
        imgsz=int(config["training"]["image_size"]),
        batch=int(config["training"]["batch_size"]),
        device=str(config["training"]["device"]),
        project=str(output_dir),
        name="train",
        exist_ok=True,
        patience=int(config["training"]["patience"]),
    )
    best_weight = Path(train_result.save_dir) / "weights" / "best.pt"
    shutil.copy2(best_weight, output_dir / "best.pt")
    write_metrics(
        output_dir,
        {
            "task": "driver_anchor",
            "save_dir": str(train_result.save_dir),
            "labeled_samples": labeled_samples,
        },
    )
