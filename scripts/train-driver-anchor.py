from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.training.driver_anchor import train_driver_anchor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--annotations", required=True, nargs="+")
    args = parser.parse_args()

    train_driver_anchor(
        Path(args.config),
        [Path(annotation) for annotation in args.annotations],
    )


if __name__ == "__main__":
    main()
