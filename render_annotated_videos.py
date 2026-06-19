from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from teknofest_cv.render import AnnotatedVideoRenderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render annotated videos from pipeline JSON outputs.")
    parser.add_argument("--config", default="configs/default_pipeline.yaml", help="Pipeline config path.")
    parser.add_argument("--videos", default="videolar", help="Source video directory.")
    parser.add_argument("--json-dir", default="outputs", help="Directory containing pipeline JSON outputs.")
    parser.add_argument("--output-dir", default="outputs/annotated", help="Directory for annotated videos.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    renderer = AnnotatedVideoRenderer(args.config)
    video_dir = Path(args.videos)
    json_dir = Path(args.json_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(path for path in json_dir.glob("video_*.json"))
    if not json_files:
        raise SystemExit(f"No pipeline json files found in {json_dir}")

    for json_path in json_files:
        video_path = video_dir / f"{json_path.stem}.mp4"
        if not video_path.exists():
            raise SystemExit(f"Source video not found for {json_path.name}: {video_path}")
        output_path = output_dir / f"{json_path.stem}_annotated.mp4"
        renderer.render(video_path, json_path, output_path)
        print(output_path)


if __name__ == "__main__":
    main()
