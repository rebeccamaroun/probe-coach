"""Model client with validated outputs, bounded retries, a call budget and traces."""

import time
from collections.abc import Callable

from pydantic import BaseModel, ValidationError

from probe.config import Limits
from probe.llm.base import LLMRequest, Provider, ProviderError
from probe.tracing import Tracer

MAX_WAIT_SECONDS = 60.0
REPAIR_MARKER = "\n\nYour previous answer was rejected: "


class LLMUnavailable(RuntimeError):
    """No valid answer was obtained within the limits. Callers must have a fallback."""


class LLMClient:
    def __init__(
        self,
        provider: Provider,
        limits: Limits,
        tracer: Tracer,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider = provider
        self._limits = limits
        self._tracer = tracer
        self._sleep = sleep

    @property
    def calls(self) -> int:
        """Calls made in this session, read from the trace so that it survives a restart."""
        return sum(event.kind == "llm" for event in self._tracer.events)

    def generate[T: BaseModel](
        self,
        task: str,
        *,
        system: str,
        prompt: str,
        output: type[T],
        check: Callable[[T], None] | None = None,
        temperature: float = 0.0,
    ) -> T:
        """Return a validated object. `check` raises ValueError when a business rule is broken."""
        problem = ""
        for attempt in range(1, self._limits.llm_attempts + 1):
            if self.calls >= self._limits.llm_calls:
                raise LLMUnavailable("The call budget of the session is spent.")
            repair = f"{REPAIR_MARKER}{problem}\nFix it." if problem else ""
            request = LLMRequest(
                task, system, prompt + repair, output.model_json_schema(), temperature
            )
            start = time.perf_counter()
            detail = {"attempt": attempt, "model": self.provider.model}
            try:
                completion = self.provider.complete(request)
            except ProviderError as error:
                self._trace(task, start, "error", **detail, error=str(error), cause="provider")
                if not error.retryable:
                    raise LLMUnavailable(str(error)) from error
                if attempt < self._limits.llm_attempts:
                    self._sleep(min(error.retry_after * attempt, MAX_WAIT_SECONDS))
                continue
            detail |= {
                "source": completion.source,
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
            }
            try:
                result = output.model_validate_json(completion.text)
                if check:
                    check(result)
            except ValueError as error:  # pydantic.ValidationError is a ValueError
                problem = _explain(error)
                self._trace(task, start, "error", **detail, error=problem, cause="invalid_output")
                continue
            self._trace(task, start, "ok", **detail, output=result.model_dump())
            return result
        raise LLMUnavailable(f"No valid answer for '{task}' after {attempt} attempts.")

    def _trace(self, task: str, start: float, status: str, **detail: object) -> None:
        duration = round((time.perf_counter() - start) * 1000)
        self._tracer.record("llm", task, status=status, duration_ms=duration, **detail)


def _explain(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        parts = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()[:3]]
        return "; ".join(parts)
    return str(error)
