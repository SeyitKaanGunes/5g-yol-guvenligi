from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "notebooks"


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP_CELL = r"""
from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path

DRIVE_BASE = Path("/content/drive/MyDrive/5G_AI_TRAINING")
DRIVE_BASE.mkdir(parents=True, exist_ok=True)

import subprocess
gpu_text = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    capture_output=True,
    text=True,
    check=True,
).stdout.strip()
print("GPU:", gpu_text)
if "T4" not in gpu_text:
    print("UYARI: Notebook T4 icin ayarlandi; mevcut GPU farkli ama CUDA ise calisabilir.")
"""


DEPENDENCY_CELL = r"""
%pip install -q --upgrade "ultralytics==8.4.30" "roboflow==1.2.16" "onnx==1.17.0"

import importlib.metadata as metadata
import torch

assert torch.cuda.is_available(), "GPU bulunamadi. Colab: Runtime > Change runtime type > T4 GPU secin."
print("torch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("ultralytics:", metadata.version("ultralytics"))
print("roboflow:", metadata.version("roboflow"))
print("onnx:", metadata.version("onnx"))
"""


COMMON_IMPORTS_CELL = r"""
from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from roboflow import Roboflow
from ultralytics import YOLO

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

CONTENT_ROOT = Path("/content")
RAW_ROOT = CONTENT_ROOT / "datasets_raw"
WORK_ROOT = CONTENT_ROOT / "training_work"
RAW_ROOT.mkdir(parents=True, exist_ok=True)
WORK_ROOT.mkdir(parents=True, exist_ok=True)

try:
    from google.colab import userdata
    ROBOFLOW_API_KEY = userdata.get("ROBOFLOW_API_KEY")
except Exception:
    ROBOFLOW_API_KEY = None

if not ROBOFLOW_API_KEY:
    ROBOFLOW_API_KEY = getpass.getpass(
        "Roboflow private API key (ekranda gorunmez): "
    ).strip()
assert ROBOFLOW_API_KEY, "Roboflow API key gerekli."

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
print("Ortam hazir.")
"""


COMMON_DATASET_UTILS_CELL = r'''
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_class_name(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def locate_export_root(path: Path) -> Path:
    candidates = [path] + [item.parent for item in path.rglob("data.yaml")]
    for candidate in candidates:
        if (candidate / "data.yaml").exists() and any(
            (candidate / split / "images").exists()
            for split in ("train", "valid", "val", "test")
        ):
            return candidate.resolve()
    raise FileNotFoundError(f"Roboflow YOLO export root bulunamadi: {path}")


def dataset_names(export_root: Path) -> dict[int, str]:
    payload = yaml.safe_load((export_root / "data.yaml").read_text(encoding="utf-8"))
    names = payload.get("names")
    if isinstance(names, list):
        return {index: str(value) for index, value in enumerate(names)}
    if isinstance(names, dict):
        return {int(index): str(value) for index, value in names.items()}
    raise ValueError(f"data.yaml names alani gecersiz: {export_root}")


def split_images_dir(export_root: Path, split: str) -> Path | None:
    candidates = {
        "train": ("train",),
        "valid": ("valid", "val"),
        "test": ("test",),
    }[split]
    for candidate in candidates:
        path = export_root / candidate / "images"
        if path.exists():
            return path
    return None


def corresponding_label_path(image_path: Path) -> Path:
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def download_dataset(spec: dict) -> Path:
    destination = RAW_ROOT / spec["key"]
    marker = destination / ".download_complete.json"
    if marker.exists():
        root = locate_export_root(destination)
        print(f"Mevcut indirme kullaniliyor: {spec['key']} -> {root}")
        return root

    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    print(f"Indiriliyor: {spec['workspace']}/{spec['project']}/{spec['version']}")
    project = rf.workspace(spec["workspace"]).project(spec["project"])
    dataset = project.version(spec["version"]).download(
        "yolov8",
        location=str(destination),
        overwrite=True,
    )
    root = locate_export_root(Path(dataset.location))
    marker.write_text(
        json.dumps(
            {
                "downloaded_at_utc": utc_now(),
                "workspace": spec["workspace"],
                "project": spec["project"],
                "version": spec["version"],
                "export_root": str(root),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


def choose_images(paths: list[Path], limit: int | None) -> list[Path]:
    if limit is None or len(paths) <= limit:
        return paths
    return sorted(
        paths,
        key=lambda path: hashlib.sha256(str(path).encode("utf-8")).hexdigest(),
    )[:limit]


def merge_yolo_sources(
    *,
    specs: list[dict],
    downloaded_roots: dict[str, Path],
    output_root: Path,
    target_class_name: str,
) -> dict:
    if output_root.exists():
        shutil.rmtree(output_root)
    for split in ("train", "valid", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest_path = output_root / "dataset_manifest.jsonl"
    seen_hashes: set[str] = set()
    stats = {
        "created_at_utc": utc_now(),
        "target_class": target_class_name,
        "splits": defaultdict(lambda: {"images": 0, "boxes": 0, "negative_images": 0}),
        "sources": defaultdict(lambda: {"images": 0, "boxes": 0}),
        "skipped_duplicates": 0,
        "skipped_without_target": 0,
    }

    with manifest_path.open("w", encoding="utf-8") as manifest:
        # Test/valid are processed first so exact duplicates cannot leak into train.
        for split in ("test", "valid", "train"):
            for spec in specs:
                export_root = downloaded_roots[spec["key"]]
                names = dataset_names(export_root)
                explicit_target_ids = spec.get("target_class_ids")
                if explicit_target_ids is not None:
                    target_ids = {int(class_id) for class_id in explicit_target_ids}
                    missing_ids = target_ids.difference(names)
                    if missing_ids:
                        raise ValueError(
                            f"{spec['key']} hedef class ID bulunamadi: "
                            f"{sorted(missing_ids)}. Siniflar: {names}"
                        )
                else:
                    aliases = {
                        normalized_class_name(alias)
                        for alias in spec["target_aliases"]
                    }
                    target_ids = {
                        class_id
                        for class_id, class_name in names.items()
                        if normalized_class_name(class_name) in aliases
                    }
                if not target_ids:
                    raise ValueError(
                        f"{spec['key']} hedef sinifi bulunamadi. Siniflar: {names}"
                    )

                images_dir = split_images_dir(export_root, split)
                if images_dir is None:
                    if split == "test":
                        print(f"UYARI: {spec['key']} test split icermiyor.")
                        continue
                    raise FileNotFoundError(f"{spec['key']} {split} split icermiyor.")

                images = sorted(
                    path
                    for path in images_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                )
                train_limit = spec.get("max_train_images") if split == "train" else None
                images = choose_images(images, train_limit)

                for image_path in images:
                    image_hash = sha256_file(image_path)
                    if image_hash in seen_hashes:
                        stats["skipped_duplicates"] += 1
                        continue
                    seen_hashes.add(image_hash)

                    label_path = corresponding_label_path(image_path)
                    kept_labels: list[str] = []
                    if label_path.exists():
                        for line in label_path.read_text(encoding="utf-8").splitlines():
                            parts = line.strip().split()
                            if len(parts) != 5:
                                continue
                            class_id = int(float(parts[0]))
                            coords = [float(value) for value in parts[1:]]
                            if class_id not in target_ids:
                                continue
                            if not all(0.0 <= value <= 1.0 for value in coords):
                                raise ValueError(f"YOLO koordinati aralik disi: {label_path}")
                            kept_labels.append("0 " + " ".join(f"{value:.8f}" for value in coords))

                    if not kept_labels and not spec.get("include_negatives", True):
                        stats["skipped_without_target"] += 1
                        continue

                    safe_stem = "".join(
                        character if character.isalnum() else "_"
                        for character in image_path.stem
                    )[:80]
                    filename = (
                        f"{spec['key']}__{safe_stem}__{image_hash[:10]}"
                        f"{image_path.suffix.lower()}"
                    )
                    target_image = output_root / "images" / split / filename
                    target_label = output_root / "labels" / split / f"{Path(filename).stem}.txt"
                    shutil.copy2(image_path, target_image)
                    target_label.write_text(
                        "\n".join(kept_labels) + ("\n" if kept_labels else ""),
                        encoding="utf-8",
                    )

                    record = {
                        "split": split,
                        "source_key": spec["key"],
                        "source_url": spec["url"],
                        "source_image": str(image_path),
                        "output_image": str(target_image),
                        "sha256": image_hash,
                        "box_count": len(kept_labels),
                        "license": spec["license"],
                    }
                    manifest.write(json.dumps(record, ensure_ascii=True) + "\n")
                    stats["splits"][split]["images"] += 1
                    stats["splits"][split]["boxes"] += len(kept_labels)
                    if not kept_labels:
                        stats["splits"][split]["negative_images"] += 1
                    stats["sources"][spec["key"]]["images"] += 1
                    stats["sources"][spec["key"]]["boxes"] += len(kept_labels)

    stats["splits"] = dict(stats["splits"])
    stats["sources"] = dict(stats["sources"])
    yaml_payload = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/valid",
        "test": "images/test",
        "names": {0: target_class_name},
    }
    (output_root / "data.yaml").write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False),
        encoding="utf-8",
    )
    (output_root / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    (output_root / "dataset_sources.json").write_text(
        json.dumps(specs, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    return stats


def audit_dataset(dataset_root: Path, artifact_root: Path, title: str) -> dict:
    stats = json.loads((dataset_root / "dataset_stats.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    sampled_images: list[tuple[Path, Path, str]] = []

    for split in ("train", "valid", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        images = sorted(path for path in image_dir.iterdir() if path.is_file())
        if not images:
            errors.append(f"{split}: image yok")
            continue
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                errors.append(f"label eksik: {image_path}")
                continue
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5 or parts[0] != "0":
                    errors.append(f"label formati bozuk: {label_path}")
                    break
                values = [float(value) for value in parts[1:]]
                if not all(0.0 <= value <= 1.0 for value in values):
                    errors.append(f"koordinat bozuk: {label_path}")
                    break
        picks = choose_images(images, min(4, len(images)))
        sampled_images.extend(
            (path, label_dir / f"{path.stem}.txt", split) for path in picks
        )

    if errors:
        raise RuntimeError("Dataset audit basarisiz:\n" + "\n".join(errors[:20]))

    artifact_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dataset_root / "dataset_stats.json", artifact_root / "dataset_stats.json")
    shutil.copy2(dataset_root / "dataset_sources.json", artifact_root / "dataset_sources.json")
    shutil.copy2(dataset_root / "dataset_manifest.jsonl", artifact_root / "dataset_manifest.jsonl")
    shutil.copy2(dataset_root / "data.yaml", artifact_root / "data.yaml")

    split_names = ["train", "valid", "test"]
    image_counts = [stats["splits"].get(split, {}).get("images", 0) for split in split_names]
    box_counts = [stats["splits"].get(split, {}).get("boxes", 0) for split in split_names]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(split_names, image_counts, color="#216869")
    axes[0].set_title("Image count")
    axes[1].bar(split_names, box_counts, color="#d95d39")
    axes[1].set_title("Bounding-box count")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(artifact_root / "dataset_distribution.png", dpi=180)
    plt.show()

    panels: list[np.ndarray] = []
    for image_path, label_path, split in sampled_images[:12]:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        for line in label_path.read_text(encoding="utf-8").splitlines():
            _, cx, cy, box_width, box_height = map(float, line.split())
            x1 = int((cx - box_width / 2) * width)
            y1 = int((cy - box_height / 2) * height)
            x2 = int((cx + box_width / 2) * width)
            y2 = int((cy + box_height / 2) * height)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            split,
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        canvas = np.zeros((240, 320, 3), dtype=np.uint8)
        scale = min(320 / image.shape[1], 220 / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
        )
        x_offset = (canvas.shape[1] - resized.shape[1]) // 2
        y_offset = (canvas.shape[0] - resized.shape[0]) // 2
        canvas[
            y_offset : y_offset + resized.shape[0],
            x_offset : x_offset + resized.shape[1],
        ] = resized
        panels.append(canvas)

    if panels:
        while len(panels) % 4:
            panels.append(np.zeros_like(panels[0]))
        rows = [
            np.hstack(panels[index : index + 4])
            for index in range(0, len(panels), 4)
        ]
        contact_sheet = np.vstack(rows)
        cv2.imwrite(str(artifact_root / "dataset_label_samples.jpg"), contact_sheet)
        display(Image.open(artifact_root / "dataset_label_samples.jpg"))

    print(json.dumps(stats, indent=2))
    return stats


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def capture_environment(run_root: Path, extra: dict) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    nvidia_smi = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    pip_freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    environment = {
        "captured_at_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        **extra,
    }
    (run_root / "environment.json").write_text(
        json.dumps(environment, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    (run_root / "nvidia_smi.txt").write_text(nvidia_smi, encoding="utf-8")
    (run_root / "pip_freeze.txt").write_text(pip_freeze, encoding="utf-8")


def run_training(
    *,
    run_root: Path,
    stage_name: str,
    model_path: str | Path,
    data_yaml: Path,
    train_args: dict,
    resume: bool,
) -> Path:
    stage_root = run_root / "runs" / stage_name
    last_weight = stage_root / "weights" / "last.pt"
    log_path = run_root / f"{stage_name}_training_console.log"
    if resume:
        if not last_weight.exists():
            raise FileNotFoundError(f"Resume checkpoint bulunamadi: {last_weight}")
        model = YOLO(str(last_weight))
        with log_path.open("a", encoding="utf-8") as log_handle:
            tee = Tee(sys.stdout, log_handle)
            with redirect_stdout(tee), redirect_stderr(tee):
                result = model.train(resume=True)
    else:
        if stage_root.exists():
            raise FileExistsError(
                f"Run zaten var: {stage_root}. Kesilen egitim icin RESUME=True yapin; "
                "yeni deney icin RUN_NAME degistirin."
            )
        model = YOLO(str(model_path))
        args = {
            "data": str(data_yaml),
            "project": str(run_root / "runs"),
            "name": stage_name,
            "exist_ok": False,
            **train_args,
        }
        (run_root / f"{stage_name}_training_config.json").write_text(
            json.dumps(
                {
                    "model": str(model_path),
                    "data": str(data_yaml),
                    **train_args,
                },
                indent=2,
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )
        with log_path.open("w", encoding="utf-8") as log_handle:
            tee = Tee(sys.stdout, log_handle)
            with redirect_stdout(tee), redirect_stderr(tee):
                result = model.train(**args)
    save_dir = Path(result.save_dir)
    best_weight = save_dir / "weights" / "best.pt"
    if not best_weight.exists():
        raise FileNotFoundError(f"best.pt uretilmedi: {best_weight}")
    return best_weight


def metrics_payload(metrics) -> dict:
    return {
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "speed_ms": {key: float(value) for key, value in metrics.speed.items()},
        "results_dict": {
            key: float(value) if hasattr(value, "__float__") else value
            for key, value in metrics.results_dict.items()
        },
    }


def evaluate_export_and_report(
    *,
    run_root: Path,
    best_weight: Path,
    data_yaml: Path,
    image_size: int,
    task_title: str,
    dataset_description: str,
    sources: list[dict],
) -> dict:
    model = YOLO(str(best_weight))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=image_size,
        batch=8,
        device=0,
        workers=2,
        plots=True,
        project=str(run_root / "evaluation"),
        name="test",
        exist_ok=False,
    )
    payload = metrics_payload(metrics)

    test_images = sorted(
        path
        for path in (data_yaml.parent / "images" / "test").iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    prediction_source = test_images[: min(100, len(test_images))]
    if prediction_source:
        model.predict(
            source=[str(path) for path in prediction_source],
            imgsz=image_size,
            conf=0.25,
            device=0,
            save=True,
            save_txt=True,
            save_conf=True,
            project=str(run_root / "predictions"),
            name="test_samples",
            exist_ok=False,
            verbose=False,
        )

    benchmark_images = prediction_source[: min(50, len(prediction_source))]
    latencies: list[float] = []
    for image_path in benchmark_images:
        started = time.perf_counter()
        model.predict(
            source=str(image_path),
            imgsz=image_size,
            conf=0.25,
            device=0,
            verbose=False,
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    payload["inference_benchmark"] = {
        "images": len(latencies),
        "first_ms": round(latencies[0], 3) if latencies else None,
        "warm_mean_ms": round(statistics.mean(warm_latencies), 3)
        if warm_latencies
        else None,
        "warm_p50_ms": round(float(np.percentile(warm_latencies, 50)), 3)
        if warm_latencies
        else None,
        "warm_p95_ms": round(float(np.percentile(warm_latencies, 95)), 3)
        if warm_latencies
        else None,
    }

    export_dir = run_root / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    copied_best = export_dir / f"{run_root.name}_best.pt"
    shutil.copy2(best_weight, copied_best)
    onnx_path = Path(
        model.export(
            format="onnx",
            imgsz=image_size,
            opset=17,
            simplify=False,
            dynamic=False,
            half=False,
        )
    )
    copied_onnx = export_dir / f"{run_root.name}.onnx"
    shutil.copy2(onnx_path, copied_onnx)

    import onnx
    onnx_model = onnx.load(str(copied_onnx))
    onnx.checker.check_model(onnx_model)
    payload["exports"] = {
        "pytorch": str(copied_best),
        "pytorch_sha256": sha256_file(copied_best),
        "onnx": str(copied_onnx),
        "onnx_sha256": sha256_file(copied_onnx),
        "onnx_checker": "passed",
    }
    (run_root / "final_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    source_lines = "\n".join(
        f"- {source['title']}: {source['url']} ({source['license']})"
        for source in sources
    )
    model_card = f"""# {task_title}

## Purpose
{dataset_description}

## Training
- Base model: YOLOv8s pretrained weights
- Framework: Ultralytics 8.4.30
- Device: {torch.cuda.get_device_name(0)}
- Image size: {image_size}
- Seed: {SEED}

## Independent Test Split Metrics
- Precision: {payload['precision']:.4f}
- Recall: {payload['recall']:.4f}
- mAP@50: {payload['map50']:.4f}
- mAP@50-95: {payload['map50_95']:.4f}

## Dataset Sources
{source_lines}

## Limitations
The metrics are measured on the public datasets' held-out test splits. Final
competition performance must also be measured on independently recorded,
human-reviewed footage with different camera angles, lighting and vehicle types.
"""
    (run_root / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")

    results_csv_candidates = sorted(
        (run_root / "runs").rglob("results.csv"),
        key=lambda path: path.stat().st_mtime,
    )
    if results_csv_candidates:
        frame = pd.read_csv(results_csv_candidates[-1])
        frame.columns = [column.strip() for column in frame.columns]
        figure, axes = plt.subplots(1, 2, figsize=(12, 4))
        for key in ("train/box_loss", "val/box_loss", "train/cls_loss", "val/cls_loss"):
            if key in frame.columns:
                axes[0].plot(frame["epoch"], frame[key], label=key)
        axes[0].set_title("Training and validation losses")
        axes[0].legend(fontsize=7)
        for key in ("metrics/mAP50(B)", "metrics/mAP50-95(B)"):
            if key in frame.columns:
                axes[1].plot(frame["epoch"], frame[key], label=key)
        axes[1].set_title("Detection metrics")
        axes[1].legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(run_root / "report_training_curves.png", dpi=180)
        plt.show()
    return payload


def build_artifact_manifest(run_root: Path) -> Path:
    manifest_path = run_root / "SHA256SUMS.txt"
    initial_files = sorted(
        path
        for path in run_root.rglob("*")
        if path.is_file()
        and path.name not in {"SHA256SUMS.txt", "artifact_inventory.json"}
    )
    inventory = {
        "generated_at_utc": utc_now(),
        "file_count_before_manifest": len(initial_files),
        "total_bytes_before_manifest": sum(
            path.stat().st_size for path in initial_files
        ),
        "extensions": dict(
            Counter(path.suffix.lower() for path in initial_files)
        ),
    }
    inventory_path = run_root / "artifact_inventory.json"
    inventory_path.write_text(
        json.dumps(inventory, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    files = sorted(
        path
        for path in run_root.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS.txt"
    )
    lines = [
        f"{sha256_file(path)}  {path.relative_to(run_root).as_posix()}"
        for path in files
    ]
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path


def archive_and_download(run_root: Path) -> Path:
    build_artifact_manifest(run_root)
    archive_root = run_root.parent / "download_archives"
    archive_root.mkdir(parents=True, exist_ok=True)
    archive_path = archive_root / f"{run_root.name}_all_artifacts.zip"
    if archive_path.exists():
        archive_path.unlink()
    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for path in sorted(run_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(run_root.parent))
    print(f"Drive arsivi: {archive_path}")
    print(f"Arsiv boyutu: {archive_path.stat().st_size / (1024 ** 2):.1f} MiB")

    from google.colab import files
    files.download(str(archive_path))
    return archive_path
'''


PHONE_CONFIG_CELL = r'''
RUN_NAME = "phone_yolov8s_public_v1"
RESUME = False  # Oturum kesildiyse True yapin. Tamamlanmis run icin RUN_NAME degistirin.
RUN_ROOT = DRIVE_BASE / RUN_NAME
RUN_ROOT.mkdir(parents=True, exist_ok=True)

PHONE_SOURCES = [
    {
        "key": "driver_phone_dms_v1",
        "title": "Driver-phone-detection-1",
        "workspace": "dms-qqzz6",
        "project": "driver-phone-detection-1-bunb9",
        "version": 1,
        "url": "https://universe.roboflow.com/dms-qqzz6/driver-phone-detection-1-bunb9/dataset/1",
        "license": "CC BY 4.0",
        "target_aliases": ["cell phone", "cell-phone", "phone"],
        "include_negatives": True,
    },
    {
        "key": "phone_general_vimal_v1",
        "title": "Phone Detection",
        "workspace": "vimal-i5mlw",
        "project": "phone-detection-1cmgw-isqnn",
        "version": 1,
        "url": "https://universe.roboflow.com/vimal-i5mlw/phone-detection-1cmgw-isqnn/dataset/1",
        "license": "CC BY 4.0",
        "target_aliases": ["Mobile-phone", "mobile phone", "cell phone", "phone"],
        "include_negatives": True,
    },
]

capture_environment(
    RUN_ROOT,
    {
        "run_name": RUN_NAME,
        "task": "phone_detection",
        "dataset_sources": PHONE_SOURCES,
    },
)
'''


PHONE_DATA_CELL = r'''
downloaded = {spec["key"]: download_dataset(spec) for spec in PHONE_SOURCES}
PHONE_DATASET_ROOT = WORK_ROOT / "phone_public_v1"
phone_stats = merge_yolo_sources(
    specs=PHONE_SOURCES,
    downloaded_roots=downloaded,
    output_root=PHONE_DATASET_ROOT,
    target_class_name="cell_phone",
)
audit_dataset(
    PHONE_DATASET_ROOT,
    RUN_ROOT / "dataset_audit",
    "Phone detection public dataset",
)
'''


PHONE_TRAIN_CELL = r'''
PHONE_TRAIN_ARGS = {
    "epochs": 60,
    "time": 2.8,  # hours; overrides epochs if the time budget is reached
    "imgsz": 640,
    "batch": 16,
    "device": 0,
    "workers": 2,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "cos_lr": True,
    "patience": 12,
    "amp": True,
    "seed": SEED,
    "deterministic": True,
    "cache": False,
    "plots": True,
    "save": True,
    "save_period": 5,
    "val": True,
    "close_mosaic": 5,
    "degrees": 5.0,
    "translate": 0.10,
    "scale": 0.40,
    "shear": 2.0,
    "perspective": 0.0003,
    "fliplr": 0.5,
    "flipud": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.60,
    "hsv_v": 0.35,
}

phone_best = run_training(
    run_root=RUN_ROOT,
    stage_name="train",
    model_path="yolov8s.pt",
    data_yaml=PHONE_DATASET_ROOT / "data.yaml",
    train_args=PHONE_TRAIN_ARGS,
    resume=RESUME,
)
print("Best phone weight:", phone_best)
'''


PHONE_EVAL_CELL = r'''
phone_metrics = evaluate_export_and_report(
    run_root=RUN_ROOT,
    best_weight=phone_best,
    data_yaml=PHONE_DATASET_ROOT / "data.yaml",
    image_size=640,
    task_title="Driver-Oriented Cell Phone Detector",
    dataset_description=(
        "YOLOv8s transfer learning with a driver-phone dataset and a general "
        "mobile-phone detection dataset. Roboflow is used only for downloading "
        "the open datasets; training and inference artifacts are local."
    ),
    sources=PHONE_SOURCES,
)
print(json.dumps(phone_metrics, indent=2))
'''


PLATE_CONFIG_CELL = r'''
RUN_NAME = "plate_yolov8s_global_tr_v1"
START_STAGE = 1
# 1: global+Turkish stage followed by Turkish adaptation.
# 2: stage 1 already completed; start directly from Turkish adaptation.
RESUME_STAGE1 = False
RESUME_STAGE2 = False
RUN_ROOT = DRIVE_BASE / RUN_NAME
RUN_ROOT.mkdir(parents=True, exist_ok=True)

PLATE_SOURCES = [
    {
        "key": "plate_global_rf_v4",
        "title": "License Plate Recognition",
        "workspace": "roboflow-universe-projects",
        "project": "license-plate-recognition-rxg4e",
        "version": 4,
        "url": "https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/4",
        "license": "CC BY 4.0",
        "target_aliases": [
            "License_Plate",
            "license plate",
            "license-plate",
            "license_plate",
        ],
        "include_negatives": True,
        # v4 export contains augmented derivatives. This cap keeps the T4 run
        # under four hours while retaining all validation and test images.
        "max_train_images": 8500,
    },
    {
        "key": "plate_turkish_v1",
        "title": "Turkish Number Plates",
        "workspace": "plakatanima-vnt3k",
        "project": "turkish-number-plates",
        "version": 1,
        "url": "https://universe.roboflow.com/plakatanima-vnt3k/turkish-number-plates/dataset/1",
        "license": "CC BY 4.0",
        # This Roboflow export declares its only class name as the literal "0".
        # Select the class by ID rather than guessing an alternate display name.
        "target_class_ids": [0],
        "target_aliases": ["license_plate", "license plate", "license-plate"],
        "include_negatives": True,
    },
]

capture_environment(
    RUN_ROOT,
    {
        "run_name": RUN_NAME,
        "task": "license_plate_detection",
        "dataset_sources": PLATE_SOURCES,
        "start_stage": START_STAGE,
    },
)
'''


PLATE_DATA_CELL = r'''
downloaded = {spec["key"]: download_dataset(spec) for spec in PLATE_SOURCES}

PLATE_COMBINED_ROOT = WORK_ROOT / "plate_global_tr_v1"
plate_combined_stats = merge_yolo_sources(
    specs=PLATE_SOURCES,
    downloaded_roots=downloaded,
    output_root=PLATE_COMBINED_ROOT,
    target_class_name="license_plate",
)
audit_dataset(
    PLATE_COMBINED_ROOT,
    RUN_ROOT / "dataset_audit_combined",
    "Global + Turkish license plate dataset",
)

TURKISH_SOURCE = [spec for spec in PLATE_SOURCES if spec["key"] == "plate_turkish_v1"]
PLATE_TURKISH_ROOT = WORK_ROOT / "plate_turkish_v1"
plate_turkish_stats = merge_yolo_sources(
    specs=TURKISH_SOURCE,
    downloaded_roots=downloaded,
    output_root=PLATE_TURKISH_ROOT,
    target_class_name="license_plate",
)
audit_dataset(
    PLATE_TURKISH_ROOT,
    RUN_ROOT / "dataset_audit_turkish",
    "Turkish license plate adaptation dataset",
)
'''


PLATE_STAGE1_CELL = r'''
PLATE_STAGE1_ARGS = {
    "epochs": 40,
    "time": 2.25,
    "imgsz": 640,
    "batch": 16,
    "device": 0,
    "workers": 2,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "cos_lr": True,
    "patience": 10,
    "amp": True,
    "seed": SEED,
    "deterministic": True,
    "cache": False,
    "plots": True,
    "save": True,
    "save_period": 5,
    "val": True,
    "close_mosaic": 5,
    "degrees": 5.0,
    "translate": 0.10,
    "scale": 0.45,
    "shear": 3.0,
    "perspective": 0.0005,
    "fliplr": 0.5,
    "flipud": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.60,
    "hsv_v": 0.35,
}

stage1_best_existing = RUN_ROOT / "runs" / "stage1_global_tr" / "weights" / "best.pt"
if START_STAGE == 1:
    plate_stage1_best = run_training(
        run_root=RUN_ROOT,
        stage_name="stage1_global_tr",
        model_path="yolov8s.pt",
        data_yaml=PLATE_COMBINED_ROOT / "data.yaml",
        train_args=PLATE_STAGE1_ARGS,
        resume=RESUME_STAGE1,
    )
elif START_STAGE == 2:
    if not stage1_best_existing.exists():
        raise FileNotFoundError(
            f"START_STAGE=2 fakat stage1 best.pt bulunamadi: {stage1_best_existing}"
        )
    plate_stage1_best = stage1_best_existing
else:
    raise ValueError("START_STAGE yalniz 1 veya 2 olabilir.")
print("Stage 1 best:", plate_stage1_best)
'''


PLATE_STAGE2_CELL = r'''
PLATE_STAGE2_ARGS = {
    "epochs": 15,
    "time": 0.65,
    "imgsz": 768,
    "batch": 8,
    "device": 0,
    "workers": 2,
    "optimizer": "AdamW",
    "lr0": 0.0003,
    "lrf": 0.05,
    "cos_lr": True,
    "patience": 7,
    "amp": True,
    "seed": SEED,
    "deterministic": True,
    "cache": False,
    "plots": True,
    "save": True,
    "save_period": 3,
    "val": True,
    "close_mosaic": 3,
    "degrees": 3.0,
    "translate": 0.08,
    "scale": 0.30,
    "shear": 2.0,
    "perspective": 0.0003,
    "fliplr": 0.5,
    "flipud": 0.0,
    "hsv_h": 0.010,
    "hsv_s": 0.45,
    "hsv_v": 0.30,
}

plate_final_best = run_training(
    run_root=RUN_ROOT,
    stage_name="stage2_turkish_768",
    model_path=plate_stage1_best,
    data_yaml=PLATE_TURKISH_ROOT / "data.yaml",
    train_args=PLATE_STAGE2_ARGS,
    resume=RESUME_STAGE2,
)
print("Final Turkish-adapted plate weight:", plate_final_best)
'''


PLATE_EVAL_CELL = r'''
plate_metrics = evaluate_export_and_report(
    run_root=RUN_ROOT,
    best_weight=plate_final_best,
    data_yaml=PLATE_TURKISH_ROOT / "data.yaml",
    image_size=768,
    task_title="Turkish-Adapted License Plate Detector",
    dataset_description=(
        "Two-stage YOLOv8s transfer learning. Stage 1 uses a global license-plate "
        "dataset combined with Turkish plates. Stage 2 adapts the best checkpoint "
        "on the Turkish-only split at 768 px."
    ),
    sources=PLATE_SOURCES,
)
print(json.dumps(plate_metrics, indent=2))
'''


PACKAGE_CELL = r'''
archive_path = archive_and_download(RUN_ROOT)
print("Tamamlandi. Tum artefaktlar Google Drive'da ve ZIP indirmesi baslatildi.")
'''


def build_phone_notebook() -> dict:
    return notebook(
        [
            markdown(
                """
                # T4-1: Sürücü Odaklı Telefon Dedektörü Eğitimi

                Bu notebook iki açık **CC BY 4.0** veri kümesini birleştirerek
                `YOLOv8s` telefon dedektörünü Google Colab T4 üzerinde fine-tune eder.

                - Driver-phone-detection-1: 1.000 sürücü bağlamlı görüntü.
                - Phone Detection: 4.312 genel telefon görüntüsü.
                - Roboflow yalnız veri indirmek için kullanılır; eğitim yerel Colab GPU'sundadır.
                - Maksimum eğitim süresi `2.8 saat`; tüm akış 4 saatlik oturuma sığacak şekilde ayarlanmıştır.
                - Çıktılar anlık olarak Google Drive'a yazılır.
                - Son hücre tüm artefaktları tek ZIP olarak bilgisayara indirmeyi başlatır.

                **Başlamadan önce:** Runtime > Change runtime type > **T4 GPU** seçin.
                Colab Secrets içinde `ROBOFLOW_API_KEY` tanımlayabilir veya istendiğinde
                anahtarı gizli giriş alanına yazabilirsiniz.
                """
            ),
            code(SETUP_CELL),
            code(DEPENDENCY_CELL),
            code(COMMON_IMPORTS_CELL),
            code(COMMON_DATASET_UTILS_CELL),
            code(PHONE_CONFIG_CELL),
            code(PHONE_DATA_CELL),
            markdown("## Eğitim"),
            code(PHONE_TRAIN_CELL),
            markdown("## Bağımsız test split değerlendirmesi ve export"),
            code(PHONE_EVAL_CELL),
            markdown("## Artefakt manifesti, Google Drive yedeği ve PC indirmesi"),
            code(PACKAGE_CELL),
        ]
    )


def build_plate_notebook() -> dict:
    return notebook(
        [
            markdown(
                """
                # T4-2: Global + Türk Plaka Dedektörü Eğitimi

                Bu notebook `YOLOv8s` plaka dedektörünü iki aşamada eğitir:

                1. Global License Plate Recognition + Turkish Number Plates birleşimi, 640 px.
                2. En iyi ağırlığın yalnız Türk plaka verisinde 768 px adaptasyonu.

                Her iki veri kaynağı **CC BY 4.0** lisanslıdır. Global eğitim örnekleri
                T4 dört saat sınırına uyacak biçimde deterministik olarak sınırlandırılır;
                validation ve test splitleri tam tutulur.

                - Stage 1 maksimum `2.25 saat`.
                - Stage 2 maksimum `0.65 saat`.
                - Çıktılar anlık olarak Google Drive'a yazılır.
                - Son hücre tüm artefaktları tek ZIP olarak bilgisayara indirmeyi başlatır.

                **Başlamadan önce:** Runtime > Change runtime type > **T4 GPU** seçin.
                Colab Secrets içinde `ROBOFLOW_API_KEY` tanımlayabilir veya istendiğinde
                anahtarı gizli giriş alanına yazabilirsiniz.
                """
            ),
            code(SETUP_CELL),
            code(DEPENDENCY_CELL),
            code(COMMON_IMPORTS_CELL),
            code(COMMON_DATASET_UTILS_CELL),
            code(PLATE_CONFIG_CELL),
            code(PLATE_DATA_CELL),
            markdown("## Stage 1: Global + Türk plaka eğitimi"),
            code(PLATE_STAGE1_CELL),
            markdown("## Stage 2: Türk plaka adaptasyonu"),
            code(PLATE_STAGE2_CELL),
            markdown("## Türk test split değerlendirmesi ve export"),
            code(PLATE_EVAL_CELL),
            markdown("## Artefakt manifesti, Google Drive yedeği ve PC indirmesi"),
            code(PACKAGE_CELL),
        ]
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        OUTPUT_DIR / "train_phone_detector_colab_t4.ipynb": build_phone_notebook(),
        OUTPUT_DIR / "train_plate_detector_colab_t4.ipynb": build_plate_notebook(),
    }
    for path, payload in outputs.items():
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(path)


if __name__ == "__main__":
    main()
