from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.data.registry import get_adapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--dataset-root", required=True)
    args = parser.parse_args()

    adapter = get_adapter(args.source, Path(args.dataset_root))
    adapter.validate()
    print(f"Dataset dogrulandi: {args.source}")


if __name__ == "__main__":
    main()
