from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class BackendSettings:
    api_prefix: str
    ws_prefix: str
    host: str
    port: int
    outputs_dir: Path
    sqlite_path: Path
    database_url: str
    redis_url: str
    sample_stream_url: str
    camera_label: str
    region_label: str
    video_width: int
    video_height: int
    ws_interval_ms: int

    @classmethod
    def from_env(cls) -> "BackendSettings":
        root = Path(__file__).resolve().parents[2]
        outputs_dir = root / os.getenv("TEKNOFEST_OUTPUTS_DIR", "outputs")
        sqlite_path = root / "tmp" / "backend" / "teknofest.db"
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        return cls(
            api_prefix=os.getenv("TEKNOFEST_API_PREFIX", "/api"),
            ws_prefix=os.getenv("TEKNOFEST_WS_PREFIX", "/live"),
            host=os.getenv("TEKNOFEST_BACKEND_HOST", "0.0.0.0"),
            port=int(os.getenv("TEKNOFEST_BACKEND_PORT", "8000")),
            outputs_dir=outputs_dir,
            sqlite_path=sqlite_path,
            database_url=os.getenv("TEKNOFEST_DATABASE_URL", f"sqlite:///{sqlite_path}"),
            redis_url=os.getenv("TEKNOFEST_REDIS_URL", ""),
            sample_stream_url=os.getenv(
                "TEKNOFEST_STREAM_URL",
                "https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8",
            ),
            camera_label=os.getenv("TEKNOFEST_CAMERA_LABEL", "CAM_01 / Kuzey Şerit"),
            region_label=os.getenv("TEKNOFEST_REGION_LABEL", "İstanbul Kuzey Koridoru"),
            video_width=int(os.getenv("TEKNOFEST_VIDEO_WIDTH", "3840")),
            video_height=int(os.getenv("TEKNOFEST_VIDEO_HEIGHT", "2160")),
            ws_interval_ms=int(os.getenv("TEKNOFEST_WS_INTERVAL_MS", "1800")),
        )


settings = BackendSettings.from_env()
