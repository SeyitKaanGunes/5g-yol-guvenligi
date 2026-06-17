from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

from _bootstrap import bootstrap

bootstrap()

from pipeline.mobile_api import create_mobile_api_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the canonical runtime through the mobile REST/WebSocket API.")
    parser.add_argument("--config", default="configs/runtime.yaml")
    parser.add_argument("--output-root", default="artifacts/mobile_api/runs")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-token", default=os.environ.get("MOBILE_API_TOKEN"))
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    app = create_mobile_api_app(
        project_root=Path.cwd(),
        config_path=Path(args.config),
        output_root=Path(args.output_root),
        api_token=args.api_token,
    )
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload, proxy_headers=True, forwarded_allow_ips="*")


if __name__ == "__main__":
    main()
