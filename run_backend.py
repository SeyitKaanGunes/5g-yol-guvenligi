from __future__ import annotations

import uvicorn

from teknofest_backend.app import app
from teknofest_backend.config import settings


def main() -> None:
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
