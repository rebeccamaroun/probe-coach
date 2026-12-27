"""Records model answers on disk and replays them without network or key."""

import json
import threading
from pathlib import Path

from probe.llm.base import Completion, LLMRequest, Provider, ProviderError


class Recordings:
    """A JSON Lines file that maps a request key to a model answer."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, dict] = {}
        self._lock = threading.Lock()
        if path.exists():
            for line in path.read_text("utf-8").splitlines():
                entry = json.loads(line)
                self._entries[entry["key"]] = entry

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> Completion | None:
        if not (entry := self._entries.get(key)):
            return None
        return Completion(
            entry["text"], entry["input_tokens"], entry["output_tokens"], source="replay"
        )

    def add(self, key: str, model: str, task: str, completion: Completion) -> None:
        entry = {
            "key": key,
            "model": model,
            "task": task,
            "text": completion.text,
            "input_tokens": completion.input_tokens,
            "output_tokens": completion.output_tokens,
        }
        with self._lock:
            if key in self._entries:
                return
            self._entries[key] = entry
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")


class ReplayProvider:
    """Answers only from recordings."""

    def __init__(self, model: str, recordings: Recordings) -> None:
        self.model = model
        self._recordings = recordings

    def complete(self, request: LLMRequest) -> Completion:
        if completion := self._recordings.get(request.key(self.model)):
            return completion
        raise ProviderError("No recorded answer for this request (replay mode).", retryable=False)


class RecordingProvider:
    """Uses a recorded answer when there is one, otherwise calls the model and records it."""

    def __init__(self, inner: Provider, recordings: Recordings) -> None:
        self.model = inner.model
        self._inner = inner
        self._recordings = recordings

    def complete(self, request: LLMRequest) -> Completion:
        key = request.key(self.model)
        if completion := self._recordings.get(key):
            return completion
        completion = self._inner.complete(request)
        self._recordings.add(key, self.model, request.task, completion)
        return completion
