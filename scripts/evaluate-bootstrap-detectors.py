from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


def _iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (
        max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        + max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def _read_labels(label_path: Path, width: int, height: int) -> list[list[float]]:
    boxes: list[list[float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _, cx, cy, box_width, box_height = map(float, line.split())
        boxes.append(
            [
                (cx - box_width / 2) * width,
                (cy - box_height / 2) * height,
                (cx + box_width / 2) * width,
                (cy + box_height / 2) * height,
            ]
        )
    return boxes


def _draw_panel(
    image: np.ndarray,
    ground_truth: list[list[float]],
    predictions: list[dict[str, Any]],
    title: str,
) -> np.ndarray:
    drawn = image.copy()
    for x1, y1, x2, y2 in ground_truth:
        cv2.rectangle(drawn, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    for prediction in predictions:
        x1, y1, x2, y2 = prediction["bbox"]
        cv2.rectangle(drawn, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 2)
        cv2.putText(
            drawn,
            f"{prediction['confidence']:.2f}",
            (int(x1), max(16, int(y1) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        drawn,
        title,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    canvas = np.zeros((240, 360, 3), dtype=np.uint8)
    scale = min(360 / drawn.shape[1], 210 / drawn.shape[0])
    resized = cv2.resize(
        drawn,
        (max(1, int(drawn.shape[1] * scale)), max(1, int(drawn.shape[0] * scale))),
    )
    x_offset = (canvas.shape[1] - resized.shape[1]) // 2
    y_offset = (canvas.shape[0] - resized.shape[0]) // 2
    canvas[
        y_offset : y_offset + resized.shape[0],
        x_offset : x_offset + resized.shape[1],
    ] = resized
    return canvas


def evaluate_task(
    *,
    task_name: str,
    model_path: Path,
    dataset_root: Path,
    output_root: Path,
    image_size: int,
    confidence: float,
) -> dict[str, Any]:
    image_root = dataset_root / "images" / "val"
    label_root = dataset_root / "labels" / "val"
    image_paths = sorted(path for path in image_root.iterdir() if path.is_file())
    if not image_paths:
        raise RuntimeError(f"No validation images found: {image_root}")

    model = YOLO(str(model_path))
    records: list[dict[str, Any]] = []
    panels: list[np.ndarray] = []
    latency_ms: list[float] = []
    image_tp = image_fp = image_fn = image_tn = 0
    matched_iou: list[float] = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        height, width = image.shape[:2]
        ground_truth = _read_labels(label_root / f"{image_path.stem}.txt", width, height)

        started = time.perf_counter()
        result = model.predict(
            source=image,
            imgsz=image_size,
            conf=confidence,
            device=0,
            verbose=False,
        )[0]
        latency_ms.append((time.perf_counter() - started) * 1000.0)

        predictions: list[dict[str, Any]] = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            scores = result.boxes.conf.detach().cpu().numpy()
            for box, score in zip(boxes, scores, strict=True):
                predictions.append(
                    {
                        "bbox": [round(float(value), 3) for value in box.tolist()],
                        "confidence": round(float(score), 6),
                    }
                )

        has_ground_truth = bool(ground_truth)
        has_prediction = bool(predictions)
        if has_ground_truth and has_prediction:
            image_tp += 1
        elif has_ground_truth:
            image_fn += 1
        elif has_prediction:
            image_fp += 1
        else:
            image_tn += 1

        best_iou = 0.0
        for ground_truth_box in ground_truth:
            for prediction in predictions:
                best_iou = max(best_iou, _iou(ground_truth_box, prediction["bbox"]))
        if ground_truth and predictions:
            matched_iou.append(best_iou)

        record = {
            "task": task_name,
            "image": str(image_path.resolve()),
            "ground_truth_count": len(ground_truth),
            "prediction_count": len(predictions),
            "best_iou": round(best_iou, 6),
            "predictions": predictions,
        }
        records.append(record)
        if len(panels) < 8:
            panels.append(
                _draw_panel(
                    image,
                    ground_truth,
                    predictions,
                    f"{task_name}: GT green / pred orange",
                )
            )

    task_output = output_root / task_name
    task_output.mkdir(parents=True, exist_ok=True)
    with (task_output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")

    if panels:
        rows = [
            np.hstack(panels[index : index + 4])
            for index in range(0, len(panels), 4)
        ]
        cv2.imwrite(str(task_output / "prediction_contact_sheet.jpg"), np.vstack(rows))

    warm_latency = latency_ms[1:] if len(latency_ms) > 1 else latency_ms
    summary = {
        "task": task_name,
        "model_path": str(model_path.resolve()),
        "dataset_root": str(dataset_root.resolve()),
        "confidence_threshold": confidence,
        "validation_images": len(image_paths),
        "image_level": {
            "true_positive": image_tp,
            "false_positive": image_fp,
            "false_negative": image_fn,
            "true_negative": image_tn,
        },
        "mean_best_iou_when_both_present": (
            round(float(np.mean(matched_iou)), 6) if matched_iou else None
        ),
        "latency_ms": {
            "first_inference": round(latency_ms[0], 3),
            "warm_mean": round(float(np.mean(warm_latency)), 3),
            "warm_p95": round(float(np.percentile(warm_latency, 95)), 3),
        },
        "limitation": (
            "This is a smoke evaluation on pseudo-labeled validation frames from the "
            "same source videos. It verifies executable weights and internal consistency, "
            "not independent real-world accuracy."
        ),
    }
    (task_output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data/bootstrap_finetune_v1")
    parser.add_argument(
        "--training-root",
        default="artifacts/training/phone_plate_bootstrap_v2",
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    dataset_root = (project_root / args.dataset_root).resolve()
    training_root = (project_root / args.training_root).resolve()
    output_root = training_root / "evaluation"
    phone_summary = evaluate_task(
        task_name="phone_detector",
        model_path=training_root / "phone_detector" / "phone_detector_bootstrap_best.pt",
        dataset_root=dataset_root / "phone",
        output_root=output_root,
        image_size=512,
        confidence=float(args.confidence),
    )
    plate_summary = evaluate_task(
        task_name="plate_detector",
        model_path=training_root / "plate_detector" / "plate_detector_bootstrap_best.pt",
        dataset_root=dataset_root / "plate",
        output_root=output_root,
        image_size=640,
        confidence=float(args.confidence),
    )
    summary = {
        "status": "completed",
        "phone": phone_summary,
        "plate": plate_summary,
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
