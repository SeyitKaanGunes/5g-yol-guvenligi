from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.data.dataset_workflow import verify_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    record_count = verify_dataset(args.dataset, Path(args.root))
    print(f"Dataset dogrulandi: {args.root}")
    print(f"Manifest kayit sayisi: {record_count}")


if __name__ == "__main__":
    main()
