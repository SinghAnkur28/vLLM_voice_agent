"""Timestamps and the JSONL metrics sink.

Every record is one JSON object per line with `t_ns` (server `time.monotonic_ns()`) and
`kind`. The first line of each file is a `run` record with the git commit, host and
config, so a results file can always be traced back to the code that produced it.
"""

from __future__ import annotations

import json
import platform
import subprocess
from functools import cache
from pathlib import Path
from typing import IO, Any

from ..events import now_ns


@cache
def git_commit() -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "describe", "--always", "--dirty", "--abbrev=12"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_info(**extra: Any) -> dict:
    return {"git": git_commit(), "host": platform.node(), "python": platform.python_version(), **extra}


class JsonlSink:
    """Append-only JSONL writer. Buffered; call flush() periodically and close() at the end."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._f: IO[str] | None = None
        self.lines = 0
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._f = path.open("a", encoding="utf-8")

    def write(self, kind: str, **fields: Any) -> None:
        if self._f is None:
            return
        rec = {"t_ns": fields.pop("t_ns", None) or now_ns(), "kind": kind, **fields}
        self._f.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
        self.lines += 1

    def flush(self) -> None:
        if self._f is not None:
            self._f.flush()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None
