from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.data.manifest_builder import build_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    build_manifest(args.source, Path(args.dataset_root), Path(args.output))
    print(f"Manifest yazildi: {args.output}")


if __name__ == "__main__":
    main()
