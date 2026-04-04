from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from _bootstrap import bootstrap

bootstrap()

from pipeline.runtime.components import (  # noqa: E402
    DetectorModel,
    FaceAnchorModel,
    LocalSmokingDetectorModel,
    MediaPipeFaceFatigueModel,
    PaddleOCROnnxModel,
    PhoneDetectorModel,
    PlateDetectorModel,
    SixDRepNetFaceOrientationModel,
    YoloWorldCabinObjectModel,
)
from pipeline.runtime.offline_runner import OfflinePipeline, run_offline_pipeline  # noqa: E402
from pipeline.runtime.qod import QodScorer  # noqa: E402
from pipeline.runtime.tracker import TrackManager  # noqa: E402


class TimingCollector:
    def __init__(self) -> None:
        self.current_video: str | None = None
        self.total_component_timings: dict[str, dict[str, float]] = defaultdict(lambda: {"seconds": 0.0, "calls": 0})
        self.video_component_timings: dict[str, dict[str, dict[str, float]]] = defaultdict(
            lambda: defaultdict(lambda: {"seconds": 0.0, "calls": 0})
        )

    def record(self, component: str, elapsed_seconds: float) -> None:
        total_stats = self.total_component_timings[component]
        total_stats["seconds"] += elapsed_seconds
        total_stats["calls"] += 1
        if self.current_video is None:
            return
        video_stats = self.video_component_timings[self.current_video][component]
        video_stats["seconds"] += elapsed_seconds
        video_stats["calls"] += 1

    @staticmethod
    def _finalize_stats(raw_stats: dict[str, float]) -> dict[str, float]:
        calls = int(raw_stats["calls"])
        seconds = float(raw_stats["seconds"])
        return {
            "seconds": round(seconds, 3),
            "calls": calls,
            "ms_per_call": round((seconds * 1000.0) / calls, 3) if calls else 0.0,
        }

    def finalized_total(self) -> dict[str, dict[str, float]]:
        return {
            component: self._finalize_stats(stats)
            for component, stats in sorted(self.total_component_timings.items())
        }

    def finalized_video(self, video_name: str) -> dict[str, dict[str, float]]:
        return {
            component: self._finalize_stats(stats)
            for component, stats in sorted(self.video_component_timings.get(video_name, {}).items())
        }


def _wrap_method(
    collector: TimingCollector,
    owner: type,
    method_name: str,
    component_name: str,
) -> tuple[type, str, Callable]:
    original = getattr(owner, method_name)

    def wrapped(self, *args, **kwargs):  # noqa: ANN001
        started_at = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            collector.record(component_name, time.perf_counter() - started_at)

    setattr(owner, method_name, wrapped)
    return owner, method_name, original


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _build_quality_summary(video_output_dir: Path) -> dict[str, object]:
    events = _read_jsonl(video_output_dir / "events.jsonl")
    speed_rows = _read_jsonl(video_output_dir / "speed_metrics.jsonl")

    behavior_counts = Counter(str(event.get("behavior_label")) for event in events)
    derived_counts = Counter()
    plate_counts = Counter()
    for event in events:
        for label in event.get("derived_labels", []):
            derived_counts[str(label)] += 1
        plate_text = event.get("plate_text")
        if plate_text:
            plate_counts[str(plate_text)] += 1

    valid_speeds = [
        float(row["speed_kmh"])
        for row in speed_rows
        if row.get("valid") and row.get("speed_kmh") is not None
    ]

    return {
        "event_count": len(events),
        "behavior_counts": dict(sorted(behavior_counts.items())),
        "derived_label_counts": dict(sorted(derived_counts.items())),
        "dominant_plate_text": plate_counts.most_common(1)[0][0] if plate_counts else None,
        "mean_speed_kmh": round(sum(valid_speeds) / len(valid_speeds), 3) if valid_speeds else None,
        "max_speed_kmh": round(max(valid_speeds), 3) if valid_speeds else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--output-dir", default="artifacts/eval/full_pipeline_profile_optimized_v1")
    parser.add_argument("--inputs", nargs="+", default=["video_1.mp4", "video_2.mp4", "video_3.mp4"])
    args = parser.parse_args()

    config_path = Path(args.config)
    output_root = Path(args.output_dir)
    inputs = [Path(item) for item in args.inputs]

    collector = TimingCollector()
    wrapped_methods = [
        _wrap_method(collector, DetectorModel, "predict", "vehicle_detector.predict"),
        _wrap_method(collector, TrackManager, "update", "tracker.update"),
        _wrap_method(collector, OfflinePipeline, "_draw_annotation", "pipeline.draw_annotation"),
        _wrap_method(collector, FaceAnchorModel, "detect_roi", "face_anchor.detect_roi"),
        _wrap_method(collector, SixDRepNetFaceOrientationModel, "predict_face", "face_orientation.predict_face"),
        _wrap_method(collector, MediaPipeFaceFatigueModel, "predict_face", "fatigue_model.predict_face"),
        _wrap_method(collector, PhoneDetectorModel, "predict_roi", "phone_detector.predict_roi"),
        _wrap_method(collector, LocalSmokingDetectorModel, "predict_roi", "smoking_detector.predict_roi"),
        _wrap_method(collector, YoloWorldCabinObjectModel, "predict_roi", "cabin_object_detector.predict_roi"),
        _wrap_method(collector, PlateDetectorModel, "predict_vehicle", "plate_detector.predict_vehicle"),
        _wrap_method(collector, PaddleOCROnnxModel, "predict_plate", "ocr_model.predict_plate"),
        _wrap_method(collector, QodScorer, "decide", "qod_scorer.decide"),
    ]

    video_reports: dict[str, dict[str, object]] = {}
    total_runtime_seconds = 0.0
    try:
        for input_path in inputs:
            collector.current_video = input_path.name
            video_output_dir = output_root / input_path.stem
            started_at = time.perf_counter()
            run_offline_pipeline(input_path=input_path, config_path=config_path, output_dir=video_output_dir)
            elapsed_seconds = time.perf_counter() - started_at
            total_runtime_seconds += elapsed_seconds
            video_reports[input_path.name] = {
                "process_seconds": round(elapsed_seconds, 3),
                "component_timings": collector.finalized_video(input_path.name),
                "quality_summary": _build_quality_summary(video_output_dir),
            }
    finally:
        for owner, method_name, original in reversed(wrapped_methods):
            setattr(owner, method_name, original)

    report = {
        "videos": video_reports,
        "total_component_timings": collector.finalized_total(),
        "total_runtime_seconds": round(total_runtime_seconds, 3),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "timing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
