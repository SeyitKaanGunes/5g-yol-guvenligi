from __future__ import annotations

import json
from pathlib import Path

from _bootstrap import bootstrap

bootstrap()

from pipeline.env import check_environment


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = check_environment(root)
    print(json.dumps(report, indent=2, ensure_ascii=True))
