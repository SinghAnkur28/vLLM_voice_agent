"""Run the server:  python -m server   (after `source scripts/env.sh`)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import uvicorn

from .app import create_app
from .config import Settings


class RedactToken(logging.Filter):
    """Uvicorn logs WebSocket URLs with their query string; keep the access token out of logs."""

    PATTERN = re.compile(r"(token=)[^&\s\"']+")

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "token=" in msg:
            record.msg, record.args = self.PATTERN.sub(r"\1<redacted>", msg), None
        return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).addFilter(RedactToken())
    settings = Settings()
    app = create_app(settings)
    url = f"http://localhost:{settings.app_port}/?token={settings.app_token}"
    bar = "=" * 72
    print(
        f"\n{bar}\n"
        f"  Listening on {settings.app_host}:{settings.app_port}\n"
        f"  In VS Code: Ports tab -> Forward a Port -> {settings.app_port}\n"
        f"  Then open on the laptop (Chrome):\n    {url}\n"
        f"{bar}\n",
        flush=True,
    )
    where = (
        {"uds": settings.app_uds}
        if settings.app_uds
        else {"host": settings.app_host, "port": settings.app_port}
    )
    if settings.app_uds:
        Path(settings.app_uds).parent.mkdir(parents=True, exist_ok=True)
        Path(settings.app_uds).unlink(missing_ok=True)
        print(f"  (listening on unix:{settings.app_uds} instead)", flush=True)
    uvicorn.run(
        app,
        **where,
        log_level="info",
        ws_per_message_deflate=False,  # compressing PCM/JPEG costs CPU and latency for ~no gain
        ws_ping_interval=20,
        ws_ping_timeout=20,
    )


if __name__ == "__main__":
    main()
