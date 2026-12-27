"""Inspectable traces: one JSON line per step of a session."""

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

Kind = Literal["node", "tool", "llm", "guardrail", "decision", "error"]


class TraceEvent(BaseModel):
    step: int
    time: str
    kind: Kind
    name: str
    status: Literal["ok", "error", "fallback", "blocked"] = "ok"
    duration_ms: int = 0
    detail: dict[str, Any] = {}


class Tracer:
    """Keeps events in memory and appends them to a file when a path is given."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.events: list[TraceEvent] = []
        if path and path.exists():
            self.events = read_trace(path)

    def record(
        self,
        kind: Kind,
        name: str,
        *,
        status: Literal["ok", "error", "fallback", "blocked"] = "ok",
        duration_ms: int = 0,
        **detail: Any,
    ) -> TraceEvent:
        event = TraceEvent(
            step=len(self.events) + 1,
            time=datetime.now(UTC).isoformat(timespec="milliseconds"),
            kind=kind,
            name=name,
            status=status,
            duration_ms=duration_ms,
            detail=detail,
        )
        self.events.append(event)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(event.model_dump_json() + "\n")
        return event

    @contextmanager
    def timed(self, kind: Kind, name: str, **detail: Any) -> Iterator[dict[str, Any]]:
        """Record a step with its duration. The caller can add details to the yielded dict."""
        start = time.perf_counter()
        extra: dict[str, Any] = dict(detail)
        try:
            yield extra
        except Exception as error:
            extra["error"] = f"{type(error).__name__}: {error}"[:300]
            self.record(kind, name, status="error", duration_ms=_elapsed(start), **extra)
            raise
        self.record(kind, name, duration_ms=_elapsed(start), **extra)


def _elapsed(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def read_trace(path: Path) -> list[TraceEvent]:
    lines = path.read_text("utf-8").splitlines()
    return [TraceEvent(**json.loads(line)) for line in lines if line.strip()]
