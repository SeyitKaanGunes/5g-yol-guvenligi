from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.training.behavior import train_behavior


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, nargs="+")
    parser.add_argument("--include-restricted", action="store_true")
    args = parser.parse_args()

    train_behavior(
        Path(args.config),
        [Path(manifest) for manifest in args.manifest],
        include_restricted=args.include_restricted,
    )


if __name__ == "__main__":
    main()
