from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.runtime.offline_runner import run_offline_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--output-dir", default="artifacts/eval/offline_run")
    args = parser.parse_args()

    run_offline_pipeline(
        input_path=Path(args.input),
        config_path=Path(args.config),
        models_dir=Path(args.models),
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
