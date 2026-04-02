from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image


def _hash_bucket(name: str) -> str:
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()
    return "val" if int(digest[:2], 16) % 5 == 0 else "train"


def _xywh_to_yolo(x: float, y: float, w: float, h: float, image_width: int, image_height: int) -> tuple[float, float, float, float]:
    cx = x / float(image_width)
    cy = y / float(image_height)
    bw = w / float(image_width)
    bh = h / float(image_height)
    return cx, cy, bw, bh


def _case_crop_name(source_kind: str, video_name: str, frame_index: int, case_id: str) -> str:
    if source_kind == "direct-face":
        return f"{video_name}_{frame_index:06d}_direct-face_mouth_roi.png"
    return f"{video_name}_{frame_index:06d}_{case_id}_mouth_roi.png"


def export_dataset(
    benchmark_root: Path,
    output_root: Path,
    *,
    positive_confidence_min: float,
) -> dict[str, object]:
    sources = [
        ("direct-face", "cig", True),
        ("direct-face", "no_cig", False),
        ("vehicle-face", "video_1", True),
        ("vehicle-face", "video_2", False),
        ("vehicle-face", "video_3", False),
    ]

    images_root = output_root / "images"
    labels_root = output_root / "labels"
    for split in ("train", "val"):
        (images_root / split).mkdir(parents=True, exist_ok=True)
        (labels_root / split).mkdir(parents=True, exist_ok=True)

    summary = {
        "positive_confidence_min": positive_confidence_min,
        "sources": {},
        "splits": {
            "train": {"images": 0, "positives": 0, "negatives": 0},
            "val": {"images": 0, "positives": 0, "negatives": 0},
        },
    }

    for source_kind, video_name, expected_positive in sources:
        source_dir = benchmark_root / source_kind / video_name
        detections_path = source_dir / "detections.jsonl"
        crop_dir = source_dir / "_tmp"
        source_summary = {"images": 0, "positives": 0, "negatives": 0, "skipped": 0}
        if not detections_path.exists() or not crop_dir.exists():
            summary["sources"][f"{source_kind}/{video_name}"] = source_summary
            continue

        for line in detections_path.read_text(encoding="utf-8").splitlines():
            payload = json.loads(line)
            frame_index = int(payload["frame_index"])
            case_id = str(payload["case_id"])
            crop_name = _case_crop_name(source_kind, video_name, frame_index, case_id)
            crop_path = crop_dir / crop_name
            if not crop_path.exists():
                source_summary["skipped"] += 1
                continue

            mouth_strategy = payload["strategies"]["mouth_roi"]
            predictions = list(mouth_strategy.get("positive_predictions", []))
            predictions = [
                prediction
                for prediction in predictions
                if float(prediction.get("confidence", 0.0)) >= positive_confidence_min
            ]
            if predictions:
                predictions = [max(predictions, key=lambda item: float(item["confidence"]))]

            if expected_positive and not predictions:
                source_summary["skipped"] += 1
                continue
            if (not expected_positive) and predictions:
                source_summary["skipped"] += 1
                continue

            split = _hash_bucket(crop_name)
            target_image = images_root / split / crop_name
            target_label = labels_root / split / f"{Path(crop_name).stem}.txt"
            shutil.copy2(crop_path, target_image)

            image_width, image_height = Image.open(crop_path).size
            label_lines: list[str] = []
            for prediction in predictions:
                x = float(prediction["x"])
                y = float(prediction["y"])
                width = float(prediction["width"])
                height = float(prediction["height"])
                cx, cy, bw, bh = _xywh_to_yolo(x, y, width, height, image_width, image_height)
                label_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            target_label.write_text("\n".join(label_lines), encoding="utf-8")

            source_summary["images"] += 1
            source_summary["positives" if predictions else "negatives"] += 1
            summary["splits"][split]["images"] += 1
            summary["splits"][split]["positives" if predictions else "negatives"] += 1

        summary["sources"][f"{source_kind}/{video_name}"] = source_summary

    dataset_yaml = output_root / "dataset.yaml"
    dataset_yaml.write_text(
        "\n".join(
            [
                f"path: {output_root.resolve()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: cigarette",
            ]
        ),
        encoding="utf-8",
    )
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark-root",
        default="artifacts/eval/roboflow_cigarette_ab_v3",
    )
    parser.add_argument(
        "--output-root",
        default="tmp/cigarette_yolo26_dataset_v1",
    )
    parser.add_argument("--positive-confidence-min", type=float, default=0.55)
    args = parser.parse_args()

    summary = export_dataset(
        Path(args.benchmark_root),
        Path(args.output_root),
        positive_confidence_min=float(args.positive_confidence_min),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
