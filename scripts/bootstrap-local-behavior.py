from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.runtime.components import DetectorModel
from pipeline.data.bootstrap_behavior import bootstrap_behavior_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="data/local_domain/bootstrap_behavior_vehicle_roi")
    parser.add_argument("--detector-model", default="yolov8s.pt")
    parser.add_argument("--detector-score-threshold", type=float, default=0.55)
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--clip-length", type=int, default=8)
    parser.add_argument("--clip-step", type=int, default=1)
    parser.add_argument("videos", nargs="+")
    args = parser.parse_args()

    detector = DetectorModel(
        model_path=args.detector_model,
        score_threshold=args.detector_score_threshold,
        class_names=["car", "truck", "bus", "motorcycle"],
        image_size=1280,
    )
    manifest_path = bootstrap_behavior_dataset(
        [Path(video) for video in args.videos],
        Path(args.output_root),
        detector=detector,
        frame_stride=args.frame_stride,
        clip_length=args.clip_length,
        clip_step=args.clip_step,
    )
    print(f"Bootstrap davranis manifesti yazildi: {manifest_path}")


if __name__ == "__main__":
    main()
