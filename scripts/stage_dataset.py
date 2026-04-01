from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.data.dataset_workflow import stage_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()

    staged_path = stage_dataset(args.dataset, Path(args.source), Path(args.target))
    print(f"Dataset stage edildi: {staged_path}")


if __name__ == "__main__":
    main()
