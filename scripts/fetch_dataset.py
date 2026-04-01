from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.data.dataset_workflow import fetch_dataset, get_dataset_spec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()

    spec = get_dataset_spec(args.dataset)
    target_path = fetch_dataset(args.dataset, Path(args.target))
    print(f"Dataset hazirlandi: {target_path}")
    print(f"Official URL: {spec.official_url}")
    if spec.manual_instructions:
        print(spec.manual_instructions)


if __name__ == "__main__":
    main()
