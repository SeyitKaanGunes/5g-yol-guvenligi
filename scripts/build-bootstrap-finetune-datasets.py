from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

from _bootstrap import bootstrap

bootstrap()

from pipeline.config import load_yaml
from pipeline.runtime.components import DetectorModel, PlateDetectorModel
from pipeline.schemas import BoundingBox


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True))
            handle.write("\n")


def _stable_split(key: str, val_percent: int = 20) -> str:
    bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "val" if bucket < val_percent else "train"


def _clip_bbox(bbox: BoundingBox, width: int, height: int) -> BoundingBox | None:
    x_min = max(0, min(width - 1, int(bbox.x_min)))
    y_min = max(0, min(height - 1, int(bbox.y_min)))
    x_max = max(0, min(width, int(bbox.x_max)))
    y_max = max(0, min(height, int(bbox.y_max)))
    if x_max <= x_min or y_max <= y_min:
        return None
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _relative_bbox(absolute: BoundingBox, crop_bbox: BoundingBox) -> BoundingBox | None:
    crop_width = crop_bbox.x_max - crop_bbox.x_min
    crop_height = crop_bbox.y_max - crop_bbox.y_min
    return _clip_bbox(
        BoundingBox(
            x_min=absolute.x_min - crop_bbox.x_min,
            y_min=absolute.y_min - crop_bbox.y_min,
            x_max=absolute.x_max - crop_bbox.x_min,
            y_max=absolute.y_max - crop_bbox.y_min,
        ),
        crop_width,
        crop_height,
    )


def _yolo_line(class_id: int, bbox: BoundingBox, width: int, height: int) -> str:
    center_x = ((bbox.x_min + bbox.x_max) / 2.0) / float(width)
    center_y = ((bbox.y_min + bbox.y_max) / 2.0) / float(height)
    box_width = (bbox.x_max - bbox.x_min) / float(width)
    box_height = (bbox.y_max - bbox.y_min) / float(height)
    return f"{class_id} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"


def _prepare_dataset_dirs(root: Path) -> None:
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)


def _write_dataset_yaml(root: Path, class_name: str) -> None:
    (root / "dataset.yaml").write_text(
        "\n".join(
            [
                f"path: {root.resolve()}",
                "train: images/train",
                "val: images/val",
                "names:",
                f"  0: {class_name}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _write_dataset_summary(root: Path, records: list[dict[str, Any]], task: str) -> None:
    split_counts = Counter(str(record["split"]) for record in records)
    positive_counts = Counter(
        str(record["split"]) for record in records if int(record.get("box_count", 0)) > 0
    )
    source_counts = Counter(str(record["source_video"]) for record in records)
    summary = {
        "task": task,
        "sample_count": len(records),
        "split_counts": dict(sorted(split_counts.items())),
        "positive_counts": dict(sorted(positive_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "pseudo_labeled": True,
    }
    (root / "dataset_stats.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def build_phone_dataset(
    *,
    project_root: Path,
    output_root: Path,
    videos: list[Path],
    detections_root: Path,
    negative_stride: int,
) -> dict[str, Any]:
    dataset_root = output_root / "phone"
    _prepare_dataset_dirs(dataset_root)
    records: list[dict[str, Any]] = []
    record_index = 0

    for video_path in videos:
        detections_path = detections_root / video_path.stem / "detections.jsonl"
        if not detections_path.exists():
            raise FileNotFoundError(f"Phone teacher detections missing: {detections_path}")
        detection_rows = _read_jsonl(detections_path)
        rows_by_frame = {int(row["frame_index"]): row for row in detection_rows}
        capture = cv2.VideoCapture(str(video_path))
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            row = rows_by_frame.get(frame_index)
            if row is None:
                frame_index += 1
                continue
            frame_height, frame_width = frame.shape[:2]
            for track in row.get("tracks", []):
                roi_payload = track.get("phone_roi_bbox")
                if roi_payload is None:
                    continue
                roi_bbox = _clip_bbox(BoundingBox.model_validate(roi_payload), frame_width, frame_height)
                if roi_bbox is None:
                    continue
                phone_boxes = [
                    box for box in track.get("phone_boxes", [])
                    if float(box.get("confidence", 0.0)) >= 0.40
                ]
                if not phone_boxes and (record_index % max(1, negative_stride)) != 0:
                    record_index += 1
                    continue
                crop = frame[roi_bbox.y_min:roi_bbox.y_max, roi_bbox.x_min:roi_bbox.x_max]
                if crop.size == 0 or min(crop.shape[:2]) < 24:
                    continue
                key = f"phone:{video_path.name}:{frame_index}:{track.get('track_id', '0')}"
                split = _stable_split(key)
                sample_name = f"{video_path.stem}_{frame_index:06d}_{track.get('track_id', '0')}"
                image_path = dataset_root / "images" / split / f"{sample_name}.jpg"
                label_path = dataset_root / "labels" / split / f"{sample_name}.txt"
                cv2.imwrite(str(image_path), crop)
                label_lines: list[str] = []
                teacher_boxes: list[dict[str, Any]] = []
                for phone_box in phone_boxes:
                    absolute_bbox = BoundingBox.model_validate(phone_box["bbox"])
                    relative_bbox = _relative_bbox(absolute_bbox, roi_bbox)
                    if relative_bbox is None:
                        continue
                    label_lines.append(
                        _yolo_line(0, relative_bbox, crop.shape[1], crop.shape[0])
                    )
                    teacher_boxes.append(
                        {
                            "bbox": relative_bbox.model_dump(),
                            "confidence": float(phone_box["confidence"]),
                        }
                    )
                label_path.write_text("\n".join(label_lines), encoding="utf-8")
                records.append(
                    {
                        "sample_id": sample_name,
                        "task": "phone_detector",
                        "split": split,
                        "source_video": video_path.name,
                        "source_frame_index": frame_index,
                        "source_frame_shape": [frame_height, frame_width],
                        "crop_bbox": roi_bbox.model_dump(),
                        "image_path": str(image_path.resolve()),
                        "label_path": str(label_path.resolve()),
                        "box_count": len(label_lines),
                        "teacher_model": "artifacts/models/phone_detector/ultralytics/yolo26m.pt",
                        "teacher_threshold": 0.40,
                        "teacher_boxes": teacher_boxes,
                        "provenance": "committee_example_video_local_pseudo_label",
                    }
                )
                record_index += 1
            frame_index += 1
        capture.release()

    if not any(record["box_count"] for record in records):
        raise RuntimeError("Phone dataset has no positive pseudo labels.")
    _write_jsonl(dataset_root / "manifest.jsonl", records)
    _write_dataset_yaml(dataset_root, "cell_phone")
    _write_dataset_summary(dataset_root, records, "phone_detector")
    return {"root": str(dataset_root.resolve()), "samples": len(records)}


def build_plate_dataset(
    *,
    project_root: Path,
    output_root: Path,
    videos: list[Path],
    config_path: Path,
    sample_every_n_frames: int,
) -> dict[str, Any]:
    dataset_root = output_root / "plate"
    _prepare_dataset_dirs(dataset_root)
    config = load_yaml(config_path)
    vehicle_config = config["vehicle_detector"]
    plate_config = config["plate_detector"]
    vehicle_detector = DetectorModel(
        model_path=str(vehicle_config["model_path"]),
        score_threshold=float(vehicle_config["score_threshold"]),
        class_names=list(vehicle_config["class_names"]),
        image_size=int(vehicle_config["image_size"]),
    )
    plate_model_path = Path(str(plate_config["model_path"]))
    if not plate_model_path.is_absolute():
        plate_model_path = project_root / plate_model_path
    plate_detector = PlateDetectorModel(
        model_path=plate_model_path,
        score_threshold=float(plate_config["score_threshold"]),
        image_size=int(plate_config["image_size"]),
    )

    records: list[dict[str, Any]] = []
    for video_path in videos:
        capture = cv2.VideoCapture(str(video_path))
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % max(1, sample_every_n_frames) != 0:
                frame_index += 1
                continue
            frame_height, frame_width = frame.shape[:2]
            vehicle_detections = sorted(
                vehicle_detector.predict(frame),
                key=lambda item: float(item.vehicle_conf),
                reverse=True,
            )[:2]
            for vehicle_index, vehicle_detection in enumerate(vehicle_detections):
                vehicle_bbox = _clip_bbox(
                    vehicle_detection.vehicle_bbox,
                    frame_width,
                    frame_height,
                )
                if vehicle_bbox is None:
                    continue
                plate_detection = plate_detector.predict_vehicle(frame, vehicle_bbox)
                if plate_detection is None or float(plate_detection.confidence) < 0.25:
                    continue
                relative_plate_bbox = _relative_bbox(plate_detection.bbox, vehicle_bbox)
                if relative_plate_bbox is None:
                    continue
                crop = frame[
                    vehicle_bbox.y_min:vehicle_bbox.y_max,
                    vehicle_bbox.x_min:vehicle_bbox.x_max,
                ]
                if crop.size == 0 or min(crop.shape[:2]) < 48:
                    continue
                key = f"plate:{video_path.name}:{frame_index}:{vehicle_index}"
                split = _stable_split(key)
                sample_name = f"{video_path.stem}_{frame_index:06d}_{vehicle_index}"
                image_path = dataset_root / "images" / split / f"{sample_name}.jpg"
                label_path = dataset_root / "labels" / split / f"{sample_name}.txt"
                cv2.imwrite(str(image_path), crop)
                label_path.write_text(
                    _yolo_line(0, relative_plate_bbox, crop.shape[1], crop.shape[0]),
                    encoding="utf-8",
                )
                records.append(
                    {
                        "sample_id": sample_name,
                        "task": "plate_detector",
                        "split": split,
                        "source_video": video_path.name,
                        "source_frame_index": frame_index,
                        "source_frame_shape": [frame_height, frame_width],
                        "crop_bbox": vehicle_bbox.model_dump(),
                        "image_path": str(image_path.resolve()),
                        "label_path": str(label_path.resolve()),
                        "box_count": 1,
                        "teacher_model": str(plate_model_path.resolve()),
                        "teacher_threshold": 0.25,
                        "teacher_boxes": [
                            {
                                "bbox": relative_plate_bbox.model_dump(),
                                "confidence": float(plate_detection.confidence),
                            }
                        ],
                        "vehicle_teacher_confidence": float(vehicle_detection.vehicle_conf),
                        "provenance": "committee_example_video_local_pseudo_label",
                    }
                )
            frame_index += 1
        capture.release()

    if not records:
        raise RuntimeError("Plate dataset has no positive pseudo labels.")
    _write_jsonl(dataset_root / "manifest.jsonl", records)
    _write_dataset_yaml(dataset_root, "license_plate")
    _write_dataset_summary(dataset_root, records, "plate_detector")
    return {"root": str(dataset_root.resolve()), "samples": len(records)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--output-root", default="data/bootstrap_finetune_v1")
    parser.add_argument(
        "--phone-detections-root",
        default="artifacts/eval/phone_yolo26m_v2_thr040",
    )
    parser.add_argument("--phone-negative-stride", type=int, default=3)
    parser.add_argument("--plate-sample-every-n-frames", type=int, default=6)
    parser.add_argument(
        "videos",
        nargs="*",
        default=["video_1.mp4", "video_2.mp4", "video_3.mp4"],
    )
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    output_root = (project_root / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    videos = [(project_root / video).resolve() for video in args.videos]
    missing_videos = [str(video) for video in videos if not video.exists()]
    if missing_videos:
        raise FileNotFoundError(f"Missing videos: {missing_videos}")

    config_path = (project_root / args.config).resolve()
    phone_summary = build_phone_dataset(
        project_root=project_root,
        output_root=output_root,
        videos=videos,
        detections_root=(project_root / args.phone_detections_root).resolve(),
        negative_stride=int(args.phone_negative_stride),
    )
    plate_summary = build_plate_dataset(
        project_root=project_root,
        output_root=output_root,
        videos=videos,
        config_path=config_path,
        sample_every_n_frames=int(args.plate_sample_every_n_frames),
    )
    summary = {
        "output_root": str(output_root),
        "phone": phone_summary,
        "plate": plate_summary,
        "warning": (
            "These are pseudo-labeled bootstrap datasets. They document transfer learning "
            "experiments but do not replace independently human-labeled validation data."
        ),
    }
    (output_root / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_root / "PROVENANCE.md").write_text(
        "\n".join(
            [
                "# Bootstrap Fine-Tune Dataset Provenance",
                "",
                "- Sources: local committee-provided example videos.",
                "- Phone labels: YOLO26m teacher detections inside driver phone ROI.",
                "- Plate labels: current canonical plate detector detections inside vehicle crops.",
                "- Usage: local transfer-learning/bootstrap experiment only.",
                "- Distribution: do not redistribute source videos or generated crops.",
                "- Limitation: pseudo labels inherit teacher errors and are not independent ground truth.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
