"""Run canonical pipeline and summarize trajectory/speed sidecars."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.runtime.offline_runner import run_offline_pipeline


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _video_summary(video_dir: Path) -> dict[str, object]:
    scene_geometry = json.loads((video_dir / "scene_geometry.json").read_text(encoding="utf-8"))
    speed_rows = _read_jsonl(video_dir / "speed_metrics.jsonl")
    trajectory_rows = _read_jsonl(video_dir / "trajectory_metrics.jsonl")
    valid_speed_rows = [row for row in speed_rows if bool(row.get("valid")) and row.get("speed_kmh") is not None]
    speed_values = [float(row["speed_kmh"]) for row in valid_speed_rows]
    suppressed_speed_rows = [row for row in speed_rows if not bool(row.get("valid"))]
    valid_trajectory_rows = [row for row in trajectory_rows if bool(row.get("valid"))]
    summary = {
        "scene_geometry": scene_geometry,
        "speed": {
            "row_count": len(speed_rows),
            "valid_rows": len(valid_speed_rows),
            "suppressed_rows": len(suppressed_speed_rows),
            "mean_speed_kmh": None if not speed_values else round(sum(speed_values) / len(speed_values), 3),
            "max_speed_kmh": None if not speed_values else round(max(speed_values), 3),
        },
        "trajectory": {
            "row_count": len(trajectory_rows),
            "valid_rows": len(valid_trajectory_rows),
        },
    }
    (video_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark canonical trajectory and speed outputs.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["video_1.mp4", "video_2.mp4", "video_3.mp4"],
        help="Input video paths.",
    )
    parser.add_argument(
        "--config",
        default="configs/runtime.yaml",
        help="Canonical runtime config path.",
    )
    parser.add_argument(
        "--output-root",
        default="artifacts/eval/trajectory_speed_benchmark_v1",
        help="Output directory root.",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    benchmark_summary: dict[str, object] = {}
    for input_arg in args.inputs:
        input_path = Path(input_arg).resolve()
        video_dir = output_root / input_path.stem
        run_offline_pipeline(input_path, config_path, video_dir)
        benchmark_summary[input_path.stem] = _video_summary(video_dir)
    (output_root / "benchmark_summary.json").write_text(
        json.dumps(benchmark_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
