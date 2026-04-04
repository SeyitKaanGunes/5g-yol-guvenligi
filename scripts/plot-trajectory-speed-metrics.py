from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

import matplotlib.pyplot as plt


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _plot_video(video_dir: Path, plots_dir: Path) -> None:
    summary = json.loads((video_dir / "summary.json").read_text(encoding="utf-8"))
    speed_rows = _read_jsonl(video_dir / "speed_metrics.jsonl")
    calibration_conf = float(summary["scene_geometry"]["confidence"])
    ready = bool(summary["scene_geometry"]["ready"])

    timestamps_s = [float(row["timestamp_ms"]) / 1000.0 for row in speed_rows]
    speed_values: list[float | None] = []
    for row in speed_rows:
        value = row.get("speed_kmh")
        speed_values.append(None if value is None else float(value))

    fig, (ax_speed, ax_cal) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax_speed.plot(
        timestamps_s,
        [float("nan") if value is None else value for value in speed_values],
        color="#1f77b4",
        linewidth=2.0,
        label="speed_kmh",
    )
    ax_speed.set_title(f"{video_dir.name} speed over time")
    ax_speed.set_ylabel("km/h")
    ax_speed.grid(True, alpha=0.3)
    ax_speed.legend(loc="upper right")

    ax_cal.plot(
        timestamps_s,
        [calibration_conf for _ in timestamps_s],
        color="#ff7f0e",
        linewidth=2.0,
        label="traj_conf",
    )
    ax_cal.axhline(0.65, color="#d62728", linestyle="--", linewidth=1.5, label="min_conf")
    ax_cal.set_title(
        f"{video_dir.name} calibration confidence over time ({'ready' if ready else 'suppressed'})"
    )
    ax_cal.set_ylabel("confidence")
    ax_cal.set_xlabel("time (s)")
    ax_cal.set_ylim(0.0, 1.05)
    ax_cal.grid(True, alpha=0.3)
    ax_cal.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(plots_dir / f"{video_dir.name}_speed_calibration.png", dpi=160)
    plt.close(fig)


def _plot_combined(video_dirs: list[Path], plots_dir: Path) -> None:
    fig, (ax_speed, ax_cal) = plt.subplots(2, 1, figsize=(13, 8), sharex=False)
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for color, video_dir in zip(colors, video_dirs, strict=False):
        summary = json.loads((video_dir / "summary.json").read_text(encoding="utf-8"))
        speed_rows = _read_jsonl(video_dir / "speed_metrics.jsonl")
        timestamps_s = [float(row["timestamp_ms"]) / 1000.0 for row in speed_rows]
        speed_values = [
            float("nan") if row.get("speed_kmh") is None else float(row["speed_kmh"])
            for row in speed_rows
        ]
        calibration_conf = float(summary["scene_geometry"]["confidence"])
        ax_speed.plot(timestamps_s, speed_values, color=color, linewidth=2.0, label=video_dir.name)
        ax_cal.plot(
            timestamps_s,
            [calibration_conf for _ in timestamps_s],
            color=color,
            linewidth=2.0,
            label=video_dir.name,
        )
    ax_speed.set_title("Speed over time")
    ax_speed.set_ylabel("km/h")
    ax_speed.grid(True, alpha=0.3)
    ax_speed.legend(loc="upper right")

    ax_cal.axhline(0.65, color="#444444", linestyle="--", linewidth=1.5, label="min_conf")
    ax_cal.set_title("Calibration confidence over time")
    ax_cal.set_xlabel("time (s)")
    ax_cal.set_ylabel("confidence")
    ax_cal.set_ylim(0.0, 1.05)
    ax_cal.grid(True, alpha=0.3)
    ax_cal.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(plots_dir / "all_videos_speed_calibration.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot trajectory/speed metrics over time.")
    parser.add_argument(
        "--benchmark-root",
        default="artifacts/eval/trajectory_speed_benchmark_v1",
        help="Benchmark output root containing per-video folders.",
    )
    args = parser.parse_args()

    benchmark_root = Path(args.benchmark_root).resolve()
    plots_dir = benchmark_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    video_dirs = sorted(
        path for path in benchmark_root.iterdir()
        if path.is_dir() and (path / "summary.json").exists()
    )
    for video_dir in video_dirs:
        _plot_video(video_dir, plots_dir)
    if video_dirs:
        _plot_combined(video_dirs, plots_dir)


if __name__ == "__main__":
    main()
