from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from _bootstrap import bootstrap

bootstrap()

from pipeline.runtime.offline_runner import RuntimeModelCache, run_live_replay_pipeline


DEFAULT_SOURCES = ["video_1.mp4", "video_2.mp4", "video_3.mp4"]


def _record_to_dict(record: Any) -> dict[str, Any]:
    if hasattr(record, "model_dump"):
        return record.model_dump(mode="json")
    if hasattr(record, "dict"):
        return record.dict()
    return dict(record)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _first_ms(metrics: dict[str, Any], key: str, elapsed_ms: int) -> None:
    if metrics.get(key) is None:
        metrics[key] = elapsed_ms


def _run_source(project_root: Path, config_path: Path, output_root: Path, cache: RuntimeModelCache, source_name: str) -> dict[str, Any]:
    input_path = project_root / source_name
    output_dir = output_root / source_name.replace(".mp4", "")
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("*"):
        if stale.is_file():
            stale.unlink()

    metrics: dict[str, Any] = {
        "source": source_name,
        "time_to_first_event_ms": None,
        "time_to_first_plate_ms": None,
        "time_to_first_behavior_ms": None,
        "time_to_calibration_ready_ms": None,
        "time_to_first_smoking_ms": None,
        "time_to_first_phone_ms": None,
        "time_to_first_speed_valid_ms": None,
        "time_to_first_dangerous_driving_ms": None,
        "event_count": 0,
    }
    elapsed_values: list[int] = []
    started = time.perf_counter()

    def on_event(event: Any, _evidence: Any, context: dict[str, object]) -> None:
        event_row = _record_to_dict(event)
        elapsed_ms = int(round((time.perf_counter() - started) * 1000.0))
        elapsed_values.append(elapsed_ms)
        metrics["event_count"] += 1
        _first_ms(metrics, "time_to_first_event_ms", elapsed_ms)
        if event_row.get("plate_bbox") or event_row.get("plate_text"):
            _first_ms(metrics, "time_to_first_plate_ms", elapsed_ms)
        behavior = str(event_row.get("behavior_label") or "normal")
        derived = {str(label) for label in event_row.get("derived_labels", [])}
        if behavior in {"phone_call", "smoking"} or derived - {"normal"}:
            _first_ms(metrics, "time_to_first_behavior_ms", elapsed_ms)
        if behavior == "smoking":
            _first_ms(metrics, "time_to_first_smoking_ms", elapsed_ms)
        if behavior == "phone_call":
            _first_ms(metrics, "time_to_first_phone_ms", elapsed_ms)
        calibration_confidence = context.get("calibration_confidence")
        if calibration_confidence is not None:
            try:
                if float(calibration_confidence) > 0.0:
                    _first_ms(metrics, "time_to_calibration_ready_ms", elapsed_ms)
            except (TypeError, ValueError):
                pass
        if context.get("speed_kmh") is not None:
            _first_ms(metrics, "time_to_first_speed_valid_ms", elapsed_ms)
        if "dangerous_driving" in derived:
            _first_ms(metrics, "time_to_first_dangerous_driving_ms", elapsed_ms)

    run_live_replay_pipeline(input_path, config_path, output_dir, event_callback=on_event, model_cache=cache)
    total_seconds = time.perf_counter() - started
    metrics["total_run_seconds"] = round(total_seconds, 3)
    metrics["effective_event_fps"] = round(metrics["event_count"] / max(total_seconds, 0.001), 3)
    if elapsed_values:
        ordered = sorted(elapsed_values)
        metrics["p50_event_elapsed_ms"] = ordered[int(round((len(ordered) - 1) * 0.50))]
        metrics["p95_event_elapsed_ms"] = ordered[int(round((len(ordered) - 1) * 0.95))]

    events = _load_jsonl(output_dir / "events.jsonl")
    speed_rows = _load_jsonl(output_dir / "speed_metrics.jsonl")
    scene_geometry = {}
    scene_geometry_path = output_dir / "scene_geometry.json"
    if scene_geometry_path.exists():
        scene_geometry = json.loads(scene_geometry_path.read_text(encoding="utf-8"))
    valid_speeds = [float(row["speed_kmh"]) for row in speed_rows if row.get("speed_kmh") is not None]
    suppressed = Counter(str(row.get("speed_status") or row.get("suppressed_reason") or "unknown") for row in speed_rows if row.get("speed_kmh") is None)
    behaviors = Counter(str(row.get("behavior_label") or "normal") for row in events)
    derived = Counter(str(label) for row in events for label in row.get("derived_labels", []))
    plates = Counter(str(row.get("plate_text")) for row in events if row.get("plate_text"))
    metrics["quality"] = {
        "behavior_counts": dict(behaviors),
        "derived_label_counts": dict(derived),
        "dominant_plate": plates.most_common(1)[0][0] if plates else None,
        "dominant_plate_count": plates.most_common(1)[0][1] if plates else 0,
        "speed_valid_count": len(valid_speeds),
        "speed_mean_kmh": round(statistics.mean(valid_speeds), 3) if valid_speeds else None,
        "speed_max_kmh": round(max(valid_speeds), 3) if valid_speeds else None,
        "speed_suppressed_status_counts": dict(suppressed),
        "scene_geometry_ready": bool(scene_geometry.get("ready")),
        "scene_geometry_reason": scene_geometry.get("reason"),
        "scene_geometry_confidence": scene_geometry.get("confidence"),
    }
    with (output_dir / "live_camera_like_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    return metrics


def _write_summary(output_root: Path, warmup_ms: int, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Live Camera-Like Replay Async Calibration v1",
        "",
        "Bu ölçüm canlı kamera koşulunu taklit eder: model cache server/process içinde önceden ısıtılır, video/source-specific calibration prewarm yapılmaz; scene calibration canlı frame buffer üzerinden arka planda denenir.",
        "",
        f"Model-only warmup: `{warmup_ms}` ms",
        "",
        "| video | first event | first plate | first behavior | calibration ready | first speed | first dangerous | total | events | behavior | speed quality |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        quality = row.get("quality", {})
        behavior_text = ", ".join(f"{key}:{value}" for key, value in quality.get("behavior_counts", {}).items()) or "-"
        if quality.get("speed_valid_count"):
            speed_text = f"{quality.get('speed_mean_kmh')}/{quality.get('speed_max_kmh')} km/h"
        else:
            suppress = ", ".join(f"{key}:{value}" for key, value in quality.get("speed_suppressed_status_counts", {}).items()) or "no speed rows"
            speed_text = f"suppressed ({suppress})"
        lines.append(
            "| {source} | {event} | {plate} | {behavior} | {calibration} | {speed} | {danger} | {total} | {count} | {behavior_text} | {speed_text} |".format(
                source=row["source"],
                event=_fmt_ms(row.get("time_to_first_event_ms")),
                plate=_fmt_ms(row.get("time_to_first_plate_ms")),
                behavior=_fmt_ms(row.get("time_to_first_behavior_ms")),
                calibration=_fmt_ms(row.get("time_to_calibration_ready_ms")),
                speed=_fmt_ms(row.get("time_to_first_speed_valid_ms")),
                danger=_fmt_ms(row.get("time_to_first_dangerous_driving_ms")),
                total=f"{row.get('total_run_seconds')}s",
                count=row.get("event_count") or 0,
                behavior_text=behavior_text,
                speed_text=speed_text,
            )
        )
    lines.extend(
        [
            "",
            "## Yorum",
            "",
            "- Bu koşulda ilk model sinyalleri source calibration beklemez; canlı kamera için gerçekçi olan hızlanma budur.",
            "- Speed/trajectory güçlü scene calibration hazır olana kadar fail-closed kalır; calibration hazır olursa aynı canlı run içinde speed ve dangerous_driving üretimi açılır.",
            "- Sabit kamera senaryosunda arka plan calibration gerçekçi yoldur; hareketli/elde kamera için yanlış hız üretmektense suppress doğru davranıştır.",
        ]
    )
    (output_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt_ms(value: Any) -> str:
    if value is None:
        return "-"
    return f"{round(float(value) / 1000.0, 2)}s"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model-warm live replay with async scene calibration.")
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--output-root", default="artifacts/eval/live_camera_like_replay_async_v1")
    parser.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES)
    args = parser.parse_args()

    project_root = Path.cwd()
    config_path = (project_root / args.config).resolve()
    output_root = (project_root / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cache = RuntimeModelCache(project_root=project_root, config_path=config_path)
    warmup_started = time.perf_counter()
    cache.warmup_models(config_path)
    warmup_ms = int(round((time.perf_counter() - warmup_started) * 1000.0))
    rows = [_run_source(project_root, config_path, output_root, cache, source) for source in args.sources]
    with (output_root / "live_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"model_warmup_ms": warmup_ms, "items": rows}, handle, ensure_ascii=False, indent=2)
    _write_summary(output_root, warmup_ms, rows)
    print(output_root / "summary.md")


if __name__ == "__main__":
    main()
