from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from _bootstrap import bootstrap

bootstrap()

from pipeline.runtime.offline_runner import run_live_replay_pipeline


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


def _reset_run_dir(run_dir: Path, output_root: Path) -> None:
    resolved_run = run_dir.resolve()
    resolved_root = output_root.resolve()
    if not str(resolved_run).startswith(str(resolved_root)):
        raise RuntimeError(f"Refusing to reset path outside output root: {resolved_run}")
    shutil.rmtree(resolved_run, ignore_errors=True)
    resolved_run.mkdir(parents=True, exist_ok=True)


def _first_ms(metrics: dict[str, Any], key: str, elapsed_ms: int) -> None:
    if metrics.get(key) is None:
        metrics[key] = elapsed_ms


def _summarize_video(project_root: Path, config_path: Path, output_root: Path, source_name: str) -> dict[str, Any]:
    input_path = project_root / source_name
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    run_dir = output_root / source_name.replace(".mp4", "")
    _reset_run_dir(run_dir, output_root)

    metrics: dict[str, Any] = {
        "source": source_name,
        "time_to_first_vehicle_ms": None,
        "time_to_first_plate_candidate_ms": None,
        "time_to_plate_locked_ms": None,
        "time_to_first_behavior_ms": None,
        "time_to_first_smoking_ms": None,
        "time_to_first_phone_ms": None,
        "time_to_first_dangerous_driving_ms": None,
        "time_to_first_speed_valid_ms": None,
        "event_count": 0,
        "p50_event_elapsed_ms": None,
        "p95_event_elapsed_ms": None,
        "total_run_seconds": None,
    }
    event_elapsed: list[int] = []
    start = time.perf_counter()

    def on_event(event: Any, _evidence: Any, context: dict[str, object]) -> None:
        event_row = _record_to_dict(event)
        elapsed_ms = int(round((time.perf_counter() - start) * 1000.0))
        event_elapsed.append(elapsed_ms)
        metrics["event_count"] = int(metrics["event_count"]) + 1
        _first_ms(metrics, "time_to_first_vehicle_ms", elapsed_ms)
        if event_row.get("plate_bbox") or event_row.get("plate_text"):
            _first_ms(metrics, "time_to_first_plate_candidate_ms", elapsed_ms)
        if event_row.get("plate_text"):
            _first_ms(metrics, "time_to_plate_locked_ms", elapsed_ms)
        behavior = str(event_row.get("behavior_label") or "normal")
        derived = {str(label) for label in event_row.get("derived_labels", [])}
        if behavior in {"phone_call", "smoking"} or derived:
            _first_ms(metrics, "time_to_first_behavior_ms", elapsed_ms)
        if behavior == "smoking":
            _first_ms(metrics, "time_to_first_smoking_ms", elapsed_ms)
        if behavior == "phone_call":
            _first_ms(metrics, "time_to_first_phone_ms", elapsed_ms)
        if "dangerous_driving" in derived:
            _first_ms(metrics, "time_to_first_dangerous_driving_ms", elapsed_ms)
        if context.get("speed_kmh") is not None:
            _first_ms(metrics, "time_to_first_speed_valid_ms", elapsed_ms)

    run_live_replay_pipeline(input_path, config_path, run_dir, event_callback=on_event)
    total_seconds = time.perf_counter() - start
    metrics["total_run_seconds"] = round(total_seconds, 3)
    if event_elapsed:
        sorted_elapsed = sorted(event_elapsed)
        metrics["p50_event_elapsed_ms"] = sorted_elapsed[int(round((len(sorted_elapsed) - 1) * 0.50))]
        metrics["p95_event_elapsed_ms"] = sorted_elapsed[int(round((len(sorted_elapsed) - 1) * 0.95))]
        metrics["effective_event_fps"] = round(len(event_elapsed) / max(total_seconds, 0.001), 3)
    else:
        metrics["effective_event_fps"] = 0.0

    events = _load_jsonl(run_dir / "events.jsonl")
    speeds = [float(row["speed_kmh"]) for row in _load_jsonl(run_dir / "speed_metrics.jsonl") if row.get("speed_kmh") is not None]
    behaviors = Counter(str(row.get("behavior_label") or "normal") for row in events)
    derived = Counter(label for row in events for label in row.get("derived_labels", []))
    plates = Counter(str(row.get("plate_text")) for row in events if row.get("plate_text"))
    metrics["quality"] = {
        "behavior_counts": dict(behaviors),
        "derived_label_counts": dict(derived),
        "dominant_plate": plates.most_common(1)[0][0] if plates else None,
        "dominant_plate_count": plates.most_common(1)[0][1] if plates else 0,
        "speed_count": len(speeds),
        "speed_mean_kmh": round(statistics.mean(speeds), 3) if speeds else None,
        "speed_max_kmh": round(max(speeds), 3) if speeds else None,
    }
    with (run_dir / "live_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    return metrics


def _source_worker(project_root: str, config_path: str, output_root: str, source_name: str, queue: mp.Queue) -> None:
    try:
        row = _summarize_video(Path(project_root), Path(config_path), Path(output_root), source_name)
    except Exception as exc:  # noqa: BLE001
        queue.put({"source": source_name, "error": str(exc), "event_count": 0})
    else:
        queue.put(row)


def _summarize_video_with_timeout(
    project_root: Path,
    config_path: Path,
    output_root: Path,
    source_name: str,
    max_seconds: float,
    reuse_existing: bool,
) -> dict[str, Any]:
    existing_metrics = output_root / source_name.replace(".mp4", "") / "live_metrics.json"
    if reuse_existing and existing_metrics.exists():
        with existing_metrics.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    queue: mp.Queue = mp.Queue()
    process = mp.Process(
        target=_source_worker,
        args=(str(project_root), str(config_path), str(output_root), source_name, queue),
        daemon=True,
    )
    process.start()
    process.join(max_seconds)
    if process.is_alive():
        process.terminate()
        process.join(10)
        if process.is_alive():
            process.kill()
            process.join(10)
        return {
            "source": source_name,
            "error": f"timeout_after_{max_seconds:g}s",
            "time_to_first_vehicle_ms": None,
            "time_to_first_plate_candidate_ms": None,
            "time_to_first_behavior_ms": None,
            "time_to_first_speed_valid_ms": None,
            "total_run_seconds": max_seconds,
            "event_count": 0,
            "quality": {},
        }
    if not queue.empty():
        return queue.get()
    return {
        "source": source_name,
        "error": f"process_exit_{process.exitcode}",
        "event_count": 0,
        "quality": {},
    }


def _write_summary(output_root: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Live Replay Latency v1",
        "",
        "Bu rapor mobil demo path'i icin annotationsiz live callback akisini olcer; batch annotated video bekleme suresi dahil degildir.",
        "",
        "| video | first vehicle ms | first plate ms | first behavior ms | first speed ms | total s | events | dominant plate | behavior summary | speed mean/max |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in rows:
        quality = row.get("quality", {})
        behavior_summary = ", ".join(f"{key}:{value}" for key, value in quality.get("behavior_counts", {}).items()) or "-"
        if row.get("error"):
            behavior_summary = f"ERROR: {row['error']}"
        speed_mean = quality.get("speed_mean_kmh")
        speed_max = quality.get("speed_max_kmh")
        speed_text = "-" if speed_mean is None else f"{speed_mean}/{speed_max}"
        lines.append(
            "| {source} | {vehicle} | {plate} | {behavior} | {speed_first} | {total} | {events} | {plate_text} | {behavior_summary} | {speed_text} |".format(
                source=row["source"],
                vehicle=row.get("time_to_first_vehicle_ms") or "-",
                plate=row.get("time_to_first_plate_candidate_ms") or "-",
                behavior=row.get("time_to_first_behavior_ms") or "-",
                speed_first=row.get("time_to_first_speed_valid_ms") or "-",
                total=row.get("total_run_seconds") or "-",
                events=row.get("event_count") or 0,
                plate_text=quality.get("dominant_plate") or "-",
                behavior_summary=behavior_summary,
                speed_text=speed_text,
            )
        )
    lines.extend(
        [
            "",
            "## Yorum",
            "",
            "- Mobil demo artik `annotated.mp4` beklemez; video kaynak olarak acilir ve olaylar callback geldikce WS/polling ile guncellenir.",
            "- Hizin gec gelmesi veya suppress kalmasi fail-closed speed policy kapsamindadir; telefon, sigara ve plaka sinyalleri hizdan bagimsiz erken yayinlanabilir.",
            "- Bu script kamera yerine deterministik video replay kullanir; gercek kamera turunda ayni frame/event cekirdegi kullanilacaktir.",
        ]
    )
    (output_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate live replay latency without annotated-video batch wait.")
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--output-root", default="artifacts/eval/live_replay_latency_v1")
    parser.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES)
    parser.add_argument("--max-seconds-per-video", type=float, default=180.0)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    project_root = Path.cwd()
    output_root = (project_root / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    config_path = (project_root / args.config).resolve()
    rows = [
        _summarize_video_with_timeout(project_root, config_path, output_root, source, args.max_seconds_per_video, args.reuse_existing)
        for source in args.sources
    ]
    with (output_root / "live_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"items": rows}, handle, ensure_ascii=False, indent=2)
    _write_summary(output_root, rows)
    print(f"Wrote {output_root / 'summary.md'}")


if __name__ == "__main__":
    main()
