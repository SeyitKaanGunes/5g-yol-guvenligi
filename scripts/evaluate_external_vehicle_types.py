from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import requests
import yaml

from teknofest_cv.config import PipelineConfig
from teknofest_cv.vehicle import VehicleTracker
from teknofest_cv.vehicle_type import VehicleTypeClassifier


DATASET_SERVER = "https://datasets-server.huggingface.co"
DRBIMMER_DATASET = "DrBimmer/vehicle-classification"
DRBIMMER_CONFIG = "default"
DRBIMMER_SPLIT = "validation"
DRBIMMER_TARGET_LABELS = ["Bus", "Car", "Motorcycle", "Truck", "Van"]

EXPECTED_TYPE_FAMILIES = {
    "Bus": {"bus"},
    "Car": {"car", "sedan", "suv", "hatchback", "wagon", "coupe", "convertible", "roadster", "minivan", "van"},
    "Motorcycle": {"motorcycle"},
    "Truck": {"truck", "pickup"},
    "Van": {"van", "minivan", "car", "truck"},
}

EXPECTED_COARSE_CLASSES = {
    "Bus": {"bus"},
    "Car": {"car"},
    "Motorcycle": {"motorcycle"},
    "Truck": {"truck"},
    "Van": {"car", "truck"},
}


@dataclass(slots=True)
class EvalRecord:
    source: str
    row_idx: int | None
    image_path: str
    expected_label: str
    expected_group: str
    detected_class: str | None
    detected_conf: float | None
    detected_type: str | None
    detected_type_label: str | None
    detected_type_conf: float | None
    detected_type_raw_label: str | None
    detected_type_model: str | None
    coarse_ok: bool
    type_ok: bool
    bbox: list[float] | None


def get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=45)
    response.raise_for_status()
    return response.json()


def fetch_drbimmer_rows() -> tuple[list[str], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    labels: list[str] | None = None
    offset = 0
    while True:
        payload = get_json(
            f"{DATASET_SERVER}/rows",
            {
                "dataset": DRBIMMER_DATASET,
                "config": DRBIMMER_CONFIG,
                "split": DRBIMMER_SPLIT,
                "offset": offset,
                "length": 100,
            },
        )
        if labels is None:
            label_feature = next(feature for feature in payload["features"] if feature["name"] == "label")
            labels = label_feature["type"]["names"]
        rows.extend(payload["rows"])
        offset += len(payload["rows"])
        if offset >= int(payload["num_rows_total"]) or not payload["rows"]:
            break
    return labels or [], rows


def download_image(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    path.write_bytes(response.content)


def select_drbimmer_samples(
    labels: list[str],
    rows: list[dict[str, Any]],
    samples_per_label: int,
    output_dir: Path,
) -> list[tuple[str, int, Path]]:
    selected: list[tuple[str, int, Path]] = []
    counts: Counter[str] = Counter()
    target_set = set(DRBIMMER_TARGET_LABELS)
    for item in rows:
        row = item["row"]
        label_name = labels[int(row["label"])]
        if label_name not in target_set or counts[label_name] >= samples_per_label:
            continue
        image_path = output_dir / "images" / "drbimmer" / label_name.lower() / f"row_{item['row_idx']:04d}.jpg"
        download_image(row["image"]["src"], image_path)
        selected.append((label_name, int(item["row_idx"]), image_path))
        counts[label_name] += 1
    return selected


def evaluate_image(
    tracker: VehicleTracker,
    classifier: VehicleTypeClassifier,
    image_path: Path,
    expected_label: str,
    row_idx: int | None,
    source: str,
) -> EvalRecord:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    tracker.reset()
    detection = tracker.detect(frame)
    detected_class = detection.class_name if detection else None
    detected_conf = round(detection.confidence, 4) if detection else None
    bbox = detection.bbox if detection else None
    type_result = classifier.classify(
        frame,
        bbox,
        detected_class,
        detection.confidence if detection else None,
    )
    detected_type = type_result.vehicle_type
    coarse_ok = detected_class in EXPECTED_COARSE_CLASSES.get(expected_label, set())
    type_ok = detected_type in EXPECTED_TYPE_FAMILIES.get(expected_label, set())

    return EvalRecord(
        source=source,
        row_idx=row_idx,
        image_path=str(image_path),
        expected_label=expected_label,
        expected_group=expected_label.lower(),
        detected_class=detected_class,
        detected_conf=detected_conf,
        detected_type=detected_type,
        detected_type_label=type_result.display_label,
        detected_type_conf=round(type_result.confidence, 4) if type_result.confidence is not None else None,
        detected_type_raw_label=type_result.raw_label,
        detected_type_model=type_result.model_name,
        coarse_ok=coarse_ok,
        type_ok=type_ok,
        bbox=bbox,
    )


def summarize(records: list[EvalRecord]) -> dict[str, Any]:
    by_label: dict[str, list[EvalRecord]] = defaultdict(list)
    for record in records:
        by_label[record.expected_label].append(record)
    per_label = {}
    for label, items in sorted(by_label.items()):
        per_label[label] = {
            "count": len(items),
            "coarse_correct": sum(item.coarse_ok for item in items),
            "type_correct": sum(item.type_ok for item in items),
            "detected_classes": dict(Counter(item.detected_class or "none" for item in items)),
            "detected_types": dict(Counter(item.detected_type or "none" for item in items)),
        }
    return {
        "count": len(records),
        "coarse_correct": sum(item.coarse_ok for item in records),
        "type_correct": sum(item.type_ok for item in records),
        "coarse_accuracy": round(sum(item.coarse_ok for item in records) / max(len(records), 1), 4),
        "type_accuracy": round(sum(item.type_ok for item in records) / max(len(records), 1), 4),
        "per_label": per_label,
    }


def write_report(output_dir: Path, records: list[EvalRecord], summary: dict[str, Any]) -> None:
    lines = [
        "# External Vehicle Type Evaluation",
        "",
        "This report uses real external images, not mock data. The main dataset is the Hugging Face-hosted `DrBimmer/vehicle-classification` validation split. Kaggle `kaggleashwin/vehicle-type-recognition` was attempted through `kagglehub`, but the 159 MB download was too slow in this environment and was stopped after confirming access.",
        "",
        "## Summary",
        "",
        f"- Samples: {summary['count']}",
        f"- Coarse class accuracy: {summary['coarse_correct']}/{summary['count']} ({summary['coarse_accuracy']:.1%})",
        f"- Vehicle type/family accuracy: {summary['type_correct']}/{summary['count']} ({summary['type_accuracy']:.1%})",
        "",
        "## Per Label",
        "",
        "| Expected | Count | Coarse OK | Type OK | Detected classes | Detected types |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for label, item in summary["per_label"].items():
        lines.append(
            f"| {label} | {item['count']} | {item['coarse_correct']} | {item['type_correct']} | "
            f"`{item['detected_classes']}` | `{item['detected_types']}` |"
        )

    failures = [record for record in records if not record.coarse_ok or not record.type_ok]
    lines.extend(["", "## Failures / Review Items", ""])
    if failures:
        lines.append("| Expected | Class | Type | Type label | Image |")
        lines.append("| --- | --- | --- | --- | --- |")
        for record in failures[:30]:
            lines.append(
                f"| {record.expected_label} | {record.detected_class} | {record.detected_type} | "
                f"{record.detected_type_raw_label} | `{record.image_path}` |"
            )
    else:
        lines.append("No failures in the sampled set.")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "external_vehicle_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default_pipeline.yaml")
    parser.add_argument("--output-dir", default="outputs_external_vehicle_eval")
    parser.add_argument("--samples-per-label", type=int, default=20)
    parser.add_argument("--vehicle-confidence", type=float)
    parser.add_argument("--min-area-ratio", type=float)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    with open(args.config, encoding="utf-8") as handle:
        config_payload = yaml.safe_load(handle)
    if args.vehicle_confidence is not None:
        config_payload.setdefault("vehicle", {})["confidence"] = args.vehicle_confidence
    if args.min_area_ratio is not None:
        config_payload.setdefault("vehicle", {})["min_area_ratio"] = args.min_area_ratio
    config = PipelineConfig(config_payload)
    tracker = VehicleTracker(config.section("vehicle"))
    classifier = VehicleTypeClassifier(config.section("vehicle_type"))

    labels, rows = fetch_drbimmer_rows()
    selected = select_drbimmer_samples(labels, rows, args.samples_per_label, output_dir)
    records = [
        evaluate_image(
            tracker,
            classifier,
            image_path=image_path,
            expected_label=label,
            row_idx=row_idx,
            source=DRBIMMER_DATASET,
        )
        for label, row_idx, image_path in selected
    ]
    summary = summarize(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "external_vehicle_eval.json").write_text(
        json.dumps(
            {
                "dataset": DRBIMMER_DATASET,
                "split": DRBIMMER_SPLIT,
                "samples_per_label": args.samples_per_label,
                "summary": summary,
                "records": [asdict(record) for record in records],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(output_dir, records, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
