from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_text(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"
    return (result.stdout or result.stderr).strip()


def _collect_environment(project_root: Path) -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    environment = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if cuda_available else None,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "gpu_memory_bytes": (
            int(torch.cuda.get_device_properties(0).total_memory)
            if cuda_available
            else None
        ),
        "nvidia_smi": _run_text(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,power.limit",
                "--format=csv,noheader",
            ]
        ),
        "git_commit": _run_text(["git", "rev-parse", "HEAD"]),
        "git_status": _run_text(["git", "status", "--short"]),
        "project_root": str(project_root),
    }
    return environment


def _read_best_metrics(results_csv: Path) -> dict[str, Any]:
    if not results_csv.exists():
        return {}
    with results_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}

    metric_key = next(
        (
            key
            for key in rows[0]
            if key and "mAP50-95" in key
        ),
        None,
    )
    if metric_key is None:
        best_row = rows[-1]
    else:
        best_row = max(rows, key=lambda row: float(row.get(metric_key) or 0.0))

    metrics: dict[str, Any] = {}
    for key, value in best_row.items():
        clean_key = (key or "").strip()
        clean_value = (value or "").strip()
        if not clean_key:
            continue
        try:
            metrics[clean_key] = float(clean_value)
        except ValueError:
            metrics[clean_key] = clean_value
    return metrics


def _dataset_snapshot(dataset_root: Path) -> dict[str, Any]:
    manifest_path = dataset_root / "manifest.jsonl"
    stats_path = dataset_root / "dataset_stats.json"
    dataset_yaml = dataset_root / "dataset.yaml"
    return {
        "root": str(dataset_root.resolve()),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
        "dataset_yaml": str(dataset_yaml.resolve()),
        "dataset_yaml_sha256": _sha256(dataset_yaml),
        "stats": json.loads(stats_path.read_text(encoding="utf-8")),
    }


def train_task(
    *,
    task_name: str,
    dataset_root: Path,
    output_root: Path,
    base_model: Path,
    epochs: int,
    image_size: int,
    batch_size: int,
    device: str,
    workers: int,
    seed: int,
    learning_rate: float,
) -> dict[str, Any]:
    task_root = output_root / task_name
    task_root.mkdir(parents=True, exist_ok=True)
    dataset_snapshot = _dataset_snapshot(dataset_root)
    config = {
        "task_name": task_name,
        "base_model": str(base_model.resolve()),
        "base_model_sha256": _sha256(base_model),
        "dataset": dataset_snapshot,
        "epochs": epochs,
        "image_size": image_size,
        "batch_size": batch_size,
        "device": device,
        "workers": workers,
        "seed": seed,
        "optimizer": "AdamW",
        "learning_rate": learning_rate,
        "amp": True,
        "deterministic": True,
        "patience": epochs,
        "pseudo_label_training": True,
    }
    (task_root / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    start = time.perf_counter()
    model = YOLO(str(base_model))
    result = model.train(
        data=str((dataset_root / "dataset.yaml").resolve()),
        epochs=int(epochs),
        imgsz=int(image_size),
        batch=int(batch_size),
        device=device,
        workers=int(workers),
        project=str(task_root.resolve()),
        name="train",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=float(learning_rate),
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=1.0,
        patience=int(config["patience"]),
        seed=int(seed),
        deterministic=True,
        amp=True,
        cache=False,
        plots=True,
        save=True,
        save_period=1,
        close_mosaic=min(3, max(0, epochs - 1)),
        verbose=True,
    )
    elapsed_seconds = time.perf_counter() - start
    save_dir = Path(result.save_dir)
    weights_dir = save_dir / "weights"
    best_path = weights_dir / "best.pt"
    last_path = weights_dir / "last.pt"
    if not best_path.exists():
        raise FileNotFoundError(f"Training did not produce best.pt: {best_path}")

    exported_best = task_root / f"{task_name}_bootstrap_best.pt"
    exported_last = task_root / f"{task_name}_bootstrap_last.pt"
    shutil.copy2(best_path, exported_best)
    if last_path.exists():
        shutil.copy2(last_path, exported_last)

    results_csv = save_dir / "results.csv"
    best_metrics = _read_best_metrics(results_csv)
    summary = {
        "task": task_name,
        "status": "completed",
        "started_from_pretrained": True,
        "pseudo_label_training": True,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "save_dir": str(save_dir.resolve()),
        "best_weight": str(exported_best.resolve()),
        "best_weight_sha256": _sha256(exported_best),
        "last_weight": str(exported_last.resolve()) if exported_last.exists() else None,
        "last_weight_sha256": (
            _sha256(exported_last) if exported_last.exists() else None
        ),
        "best_epoch_metrics": best_metrics,
        "dataset": dataset_snapshot,
    }
    (task_root / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data/bootstrap_finetune_v1")
    parser.add_argument(
        "--output-root",
        default="artifacts/training/phone_plate_bootstrap_v2",
    )
    parser.add_argument(
        "--phone-base-model",
        default="artifacts/models/phone_detector/ultralytics/yolo26m.pt",
    )
    parser.add_argument(
        "--plate-base-model",
        default="artifacts/models/plate_detector/ready/license_plate_yolov8n.pt",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--phone-image-size", type=int, default=512)
    parser.add_argument("--plate-image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    dataset_root = (project_root / args.dataset_root).resolve()
    output_root = (project_root / args.output_root).resolve()
    phone_base_model = (project_root / args.phone_base_model).resolve()
    plate_base_model = (project_root / args.plate_base_model).resolve()
    for model_path in (phone_base_model, plate_base_model):
        if not model_path.exists():
            raise FileNotFoundError(f"Base model missing: {model_path}")
    output_root.mkdir(parents=True, exist_ok=True)

    environment = _collect_environment(project_root)
    (output_root / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_root / "pip_freeze.txt").write_text(
        _run_text([sys.executable, "-m", "pip", "freeze"]) + "\n",
        encoding="utf-8",
    )
    command_snapshot = {
        "argv": sys.argv,
        "working_directory": str(project_root),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_root / "run_command.json").write_text(
        json.dumps(command_snapshot, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    phone_summary = train_task(
        task_name="phone_detector",
        dataset_root=dataset_root / "phone",
        output_root=output_root,
        base_model=phone_base_model,
        epochs=int(args.epochs),
        image_size=int(args.phone_image_size),
        batch_size=int(args.batch_size),
        device=str(args.device),
        workers=int(args.workers),
        seed=int(args.seed),
        learning_rate=float(args.learning_rate),
    )
    plate_summary = train_task(
        task_name="plate_detector",
        dataset_root=dataset_root / "plate",
        output_root=output_root,
        base_model=plate_base_model,
        epochs=int(args.epochs),
        image_size=int(args.plate_image_size),
        batch_size=int(args.batch_size),
        device=str(args.device),
        workers=int(args.workers),
        seed=int(args.seed),
        learning_rate=float(args.learning_rate),
    )
    final_summary = {
        "experiment": output_root.name,
        "status": "completed",
        "phone": phone_summary,
        "plate": plate_summary,
        "important_limitation": (
            "The training datasets are pseudo-labeled from existing teacher models. "
            "These experiments are valid transfer-learning/distillation runs, but "
            "independent human-labeled validation is required before canonical promotion."
        ),
    }
    (output_root / "training_summary.json").write_text(
        json.dumps(final_summary, ensure_ascii=True, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_root / "SUMMARY.md").write_text(
        "\n".join(
            [
                f"# Phone + Plate Bootstrap Fine-Tune: {output_root.name}",
                "",
                "Two task-specific transfer-learning experiments were completed.",
                "",
                f"- Phone elapsed: `{phone_summary['elapsed_seconds']}s`",
                (
                    "- Phone internal mAP50 / mAP50-95: "
                    f"`{phone_summary['best_epoch_metrics'].get('metrics/mAP50(B)')}` / "
                    f"`{phone_summary['best_epoch_metrics'].get('metrics/mAP50-95(B)')}`"
                ),
                f"- Phone best weight: `{phone_summary['best_weight']}`",
                f"- Plate elapsed: `{plate_summary['elapsed_seconds']}s`",
                (
                    "- Plate internal mAP50 / mAP50-95: "
                    f"`{plate_summary['best_epoch_metrics'].get('metrics/mAP50(B)')}` / "
                    f"`{plate_summary['best_epoch_metrics'].get('metrics/mAP50-95(B)')}`"
                ),
                f"- Plate best weight: `{plate_summary['best_weight']}`",
                "",
                "Important: training labels were generated by existing teacher models.",
                "Canonical promotion requires comparison against the existing detectors and",
                "independent human-labeled validation from newly recorded videos.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(final_summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
