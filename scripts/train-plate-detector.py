from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.training.plate_detector import train_plate_detector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, nargs="+")
    args = parser.parse_args()

    train_plate_detector(Path(args.config), [Path(manifest) for manifest in args.manifest])


if __name__ == "__main__":
    main()
