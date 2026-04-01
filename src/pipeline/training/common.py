"""Ortak egitim yardimcilari."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pipeline.config import load_yaml
from pipeline.exceptions import DependencyMissingError, ModelArtifactError
from pipeline.schemas import ManifestRecord
from pipeline.utils.jsonl import read_jsonl


def ensure_dependency(module_name: str) -> None:
    try:
        __import__(module_name)
    except ModuleNotFoundError as exc:
        msg = f"Zorunlu bagimlilik eksik: {module_name}"
        raise DependencyMissingError(msg) from exc


def load_manifest(path: Path | Sequence[Path], task: str | None = None) -> list[ManifestRecord]:
    manifest_paths = [path] if isinstance(path, Path) else list(path)
    records: list[ManifestRecord] = []
    for manifest_path in manifest_paths:
        records.extend(read_jsonl(manifest_path, ManifestRecord))
    if task is not None:
        records = [record for record in records if record.task == task]
    if not records:
        joined_paths = ", ".join(str(manifest_path) for manifest_path in manifest_paths)
        msg = f"Manifest bos veya gorev icin kayit yok: {joined_paths}"
        raise ModelArtifactError(msg)
    return records


def prepare_artifact_dir(config_path: Path) -> tuple[dict[str, Any], Path]:
    config = load_yaml(config_path)
    output_dir = Path(config["artifacts"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.snapshot.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    return config, output_dir


def write_metrics(output_dir: Path, metrics: dict[str, Any]) -> None:
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
