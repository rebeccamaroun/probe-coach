"""Common interface of the model providers."""

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Protocol


class ProviderError(RuntimeError):
    """The model could not be reached or refused the request."""

    def __init__(self, message: str, *, retry_after: float = 1.0, retryable: bool = True) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.retryable = retryable


@dataclass(frozen=True)
class LLMRequest:
    task: str
    system: str
    prompt: str
    schema: dict[str, Any]
    temperature: float = 0.0

    def key(self, model: str) -> str:
        """Stable identifier used to record and replay a call."""
        content = [model, self.system, self.prompt, self.schema, self.temperature]
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    source: str = "live"


class Provider(Protocol):
    model: str

    def complete(self, request: LLMRequest) -> Completion: ...
