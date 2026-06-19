from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from _bootstrap import bootstrap

bootstrap()

from pipeline.runtime.components import VehicleBodyTypeClassifier  # noqa: E402
from pipeline.schemas import BoundingBox  # noqa: E402


DATASET = "amir-kazemi/aidovecl-vehicle-detection-classification-localization"
CONFIG = "default"
SPLIT = "validation"
DATASET_API = "https://datasets-server.huggingface.co/rows"

CANONICAL_EXPECTED = {
    "bus": "bus",
    "coupe": "coupe",
    "minibus": "bus",
    "minivan": "minivan",
    "pickup": "pickup",
    "sedan": "sedan",
    "suv": "suv",
    "truck": "truck",
    "van": "van",
}

COARSE_HINT = {
    "bus": "bus",
    "coupe": "car",
    "minibus": "bus",
    "minivan": "car",
    "pickup": "truck",
    "sedan": "car",
    "suv": "truck",
    "truck": "truck",
    "van": "truck",
}


def fetch_json(url: str, *, timeout: float = 60.0) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "5g-guvenlik-body-type-eval/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def fetch_rows(*, offset: int, length: int) -> dict[str, Any]:
    params = urllib.parse.urlencode(
        {
            "dataset": DATASET,
            "config": CONFIG,
            "split": SPLIT,
            "offset": str(offset),
            "length": str(length),
        }
    )
    return fetch_json(f"{DATASET_API}?{params}")


def load_dataset_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total: int | None = None
    offset = 0
    while total is None or offset < total:
        payload = fetch_rows(offset=offset, length=100)
        total = int(payload["num_rows_total"])
        page = payload["rows"]
        rows.extend(page)
        offset += len(page)
        if not page:
            break
    return rows


def select_balanced_rows(rows: list[dict[str, Any]], samples_per_class: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    per_class: dict[str, int] = defaultdict(int)
    for item in rows:
        category = item["row"]["objects"][0]["category"]
        if category not in CANONICAL_EXPECTED:
            continue
        if per_class[category] >= samples_per_class:
            continue
        selected.append(item)
        per_class[category] += 1
    return selected


def download_image(src: str, cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    request = urllib.request.Request(src, headers={"User-Agent": "5g-guvenlik-body-type-eval/0.1"})
    with urllib.request.urlopen(request, timeout=90.0) as response:
        cache_path.write_bytes(response.read())
    return cache_path


def bbox_from_xywh(raw_bbox: list[float], *, width: int, height: int) -> BoundingBox:
    x, y, w, h = raw_bbox
    x_min = max(0, int(round(x)))
    y_min = max(0, int(round(y)))
    x_max = min(width, int(round(x + w)))
    y_max = min(height, int(round(y + h)))
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def load_frame(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_idx",
        "source_category",
        "expected_type",
        "coarse_hint",
        "predicted_type",
        "predicted_label",
        "confidence",
        "model_name",
        "correct",
        "is_generated",
        "image_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def confusion_matrix(records: list[dict[str, Any]]) -> tuple[list[str], dict[str, dict[str, int]]]:
    labels = sorted({str(record["expected_type"]) for record in records} | {str(record["predicted_type"]) for record in records})
    matrix = {expected: {predicted: 0 for predicted in labels} for expected in labels}
    for record in records:
        matrix[str(record["expected_type"])][str(record["predicted_type"])] += 1
    return labels, matrix


def write_matrix_csv(path: Path, labels: list[str], matrix: dict[str, dict[str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["expected\\predicted", *labels])
        for expected in labels:
            writer.writerow([expected, *[matrix[expected][predicted] for predicted in labels]])


def write_report(path: Path, summary: dict[str, Any], labels: list[str], matrix: dict[str, dict[str, int]]) -> None:
    lines = [
        "# Vehicle Body-Type Dataset Evaluation",
        "",
        f"- Dataset: `{DATASET}`",
        f"- Split: `{SPLIT}`",
        f"- Samples: {summary['samples']}",
        f"- Accuracy: {summary['correct']}/{summary['samples']} ({summary['accuracy']:.1%})",
        f"- Body-classifier subset accuracy: {summary['body_correct']}/{summary['body_samples']} ({summary['body_accuracy']:.1%})",
        "",
        "## Per Class",
        "",
        "| Expected | Count | Correct | Accuracy | Predicted distribution |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for expected, stats in sorted(summary["per_class"].items()):
        distribution = ", ".join(f"{label}:{count}" for label, count in sorted(stats["predicted"].items()))
        lines.append(
            f"| {expected} | {stats['count']} | {stats['correct']} | {stats['accuracy']:.1%} | `{distribution}` |"
        )
    lines.extend(
        [
            "",
            "## Confusion Matrix",
            "",
            "| Expected \\ Predicted | " + " | ".join(labels) + " |",
            "| --- | " + " | ".join("---:" for _ in labels) + " |",
        ]
    )
    for expected in labels:
        lines.append("| " + expected + " | " + " | ".join(str(matrix[expected][predicted]) for predicted in labels) + " |")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `minibus` is normalized to `bus` because the runtime has a coarse bus fallback, not a separate minibus body type.",
            "- `body-classifier subset` excludes bus/minibus fallback rows and measures only Jordo23 body-type aggregation.",
            "- Images are real dataset samples fetched from Hugging Face Dataset Viewer; cached files are stored under the output directory.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(samples_per_class: int, output_dir: Path) -> dict[str, Any]:
    rows = select_balanced_rows(load_dataset_rows(), samples_per_class)
    classifier = VehicleBodyTypeClassifier(
        "Jordo23/vehicle-classifier",
        enabled=True,
        classify_vehicle_labels={"car", "truck"},
        min_confidence=0.05,
        body_type_labels_path=Path("configs/vehicle_body_type_labels.csv"),
        coarse_truck_fallback_max_confidence=0.45,
    )
    records: list[dict[str, Any]] = []
    for item in rows:
        row = item["row"]
        row_idx = int(item["row_idx"])
        image_info = row["image"]
        obj = row["objects"][0]
        source_category = str(obj["category"])
        expected_type = CANONICAL_EXPECTED[source_category]
        coarse_hint = COARSE_HINT[source_category]
        image_path = download_image(
            str(image_info["src"]),
            output_dir / "images" / source_category / f"row_{row_idx:04d}.jpg",
        )
        frame = load_frame(image_path)
        height, width = frame.shape[:2]
        bbox = bbox_from_xywh(obj["bbox"], width=width, height=height)
        result = classifier.predict_vehicle(frame, bbox, coarse_label=coarse_hint, coarse_confidence=1.0)
        predicted_type = result.vehicle_type or "none"
        records.append(
            {
                "row_idx": row_idx,
                "source_category": source_category,
                "expected_type": expected_type,
                "coarse_hint": coarse_hint,
                "predicted_type": predicted_type,
                "predicted_label": result.display_label or "",
                "confidence": "" if result.confidence is None else f"{float(result.confidence):.6f}",
                "model_name": result.model_name or "",
                "correct": predicted_type == expected_type,
                "is_generated": bool(row["is_generated"]),
                "image_path": str(image_path),
            }
        )
    correct = sum(1 for record in records if record["correct"])
    body_records = [record for record in records if record["coarse_hint"] in {"car", "truck"}]
    body_correct = sum(1 for record in body_records if record["correct"])
    per_class: dict[str, Any] = {}
    for expected in sorted({str(record["expected_type"]) for record in records}):
        class_records = [record for record in records if record["expected_type"] == expected]
        class_correct = sum(1 for record in class_records if record["correct"])
        per_class[expected] = {
            "count": len(class_records),
            "correct": class_correct,
            "accuracy": class_correct / len(class_records) if class_records else 0.0,
            "predicted": dict(Counter(str(record["predicted_type"]) for record in class_records)),
        }
    summary = {
        "dataset": DATASET,
        "config": CONFIG,
        "split": SPLIT,
        "samples_per_class": samples_per_class,
        "samples": len(records),
        "correct": correct,
        "accuracy": correct / len(records) if records else 0.0,
        "body_samples": len(body_records),
        "body_correct": body_correct,
        "body_accuracy": body_correct / len(body_records) if body_records else 0.0,
        "per_class": per_class,
    }
    labels, matrix = confusion_matrix(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "records.csv", records)
    write_matrix_csv(output_dir / "confusion_matrix.csv", labels, matrix)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output_dir / "report.md", summary, labels, matrix)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate vehicle body-type classifier on AIDOVECL validation data.")
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_vehicle_body_type_dataset_eval"))
    args = parser.parse_args()
    summary = evaluate(args.samples_per_class, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
