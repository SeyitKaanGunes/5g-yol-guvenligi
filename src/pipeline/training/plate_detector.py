"""YOLO tabanli plate detector egitimi."""

from __future__ import annotations

import shutil
from pathlib import Path

from pipeline.training.common import ensure_dependency, load_manifest, prepare_artifact_dir, write_metrics


def _to_yolo_bbox(x_min: int, y_min: int, x_max: int, y_max: int, width: int, height: int) -> tuple[float, float, float, float]:
    cx = ((x_min + x_max) / 2) / width
    cy = ((y_min + y_max) / 2) / height
    bw = (x_max - x_min) / width
    bh = (y_max - y_min) / height
    return cx, cy, bw, bh


def train_plate_detector(config_path: Path, manifest_paths: list[Path]) -> None:
    ensure_dependency("ultralytics")
    ensure_dependency("cv2")

    import cv2
    from ultralytics import YOLO

    config, output_dir = prepare_artifact_dir(config_path)
    records = [record for record in load_manifest(manifest_paths, "plate_det") if not record.restricted]

    workspace = output_dir / "yolo_dataset"
    images_dir = workspace / "images" / "train"
    labels_dir = workspace / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for record in records:
        if record.plate_bbox is None and record.vehicle_bbox is None:
            continue
        image_path = Path(record.file_path)
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        target_image = images_dir / image_path.name
        shutil.copy2(image_path, target_image)
        label_lines: list[str] = []
        if record.vehicle_bbox is not None:
            bbox = _to_yolo_bbox(
                record.vehicle_bbox.x_min,
                record.vehicle_bbox.y_min,
                record.vehicle_bbox.x_max,
                record.vehicle_bbox.y_max,
                width,
                height,
            )
            label_lines.append("0 " + " ".join(f"{value:.6f}" for value in bbox))
        if record.plate_bbox is not None:
            bbox = _to_yolo_bbox(
                record.plate_bbox.x_min,
                record.plate_bbox.y_min,
                record.plate_bbox.x_max,
                record.plate_bbox.y_max,
                width,
                height,
            )
            label_lines.append("1 " + " ".join(f"{value:.6f}" for value in bbox))
        (labels_dir / f"{image_path.stem}.txt").write_text("\n".join(label_lines), encoding="utf-8")

    dataset_yaml = workspace / "dataset.yaml"
    dataset_yaml.write_text(
        "\n".join(
            [
                f"path: {workspace.resolve()}",
                "train: images/train",
                "val: images/train",
                "names:",
                "  0: vehicle",
                "  1: plate",
            ]
        ),
        encoding="utf-8",
    )

    model = YOLO(f"{config['model']['variant']}.pt")
    train_result = model.train(
        data=str(dataset_yaml),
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
    write_metrics(output_dir, {"task": "plate_detector", "save_dir": str(train_result.save_dir)})
