from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from teknofest_cv import OfflineVisionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the TEKNOFEST offline computer-vision pipeline.")
    parser.add_argument("--config", default="configs/default_pipeline.yaml", help="Path to the YAML config file.")
    parser.add_argument("--input", default="videolar", help="Input video path or directory.")
    parser.add_argument("--output-dir", default="outputs", help="Directory where JSON outputs will be written.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_paths = [input_path] if input_path.is_file() else sorted(input_path.glob("*.mp4"))
    if not video_paths:
        raise SystemExit(f"Video bulunamadi: {input_path}")

    manifest = {}
    for video_path in video_paths:
        pipeline = OfflineVisionPipeline(args.config)
        output_path = output_dir / f"{video_path.stem}.json"
        payload = pipeline.run_video(video_path, output_path)
        manifest[video_path.name] = {
            "output": str(output_path),
            "summary": payload["summary"],
        }

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
