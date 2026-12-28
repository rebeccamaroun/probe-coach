"""A deterministic stand-in for the language model, so that tests need no network."""

import json
import re
from collections.abc import Callable

import pytest

from probe.config import Settings
from probe.content import load_content
from probe.llm.base import Completion, LLMRequest, ProviderError
from probe.session import InterviewSession


class FakeProvider:
    """Reads markers in the answer: "[criterion]" is met, "{misconception}" is present."""

    model = "fake"

    def __init__(self) -> None:
        self.requests: list[LLMRequest] = []
        self.overrides: dict[str, Callable[[LLMRequest], str]] = {}

    def complete(self, request: LLMRequest) -> Completion:
        self.requests.append(request)
        reply = self.overrides.get(request.task) or getattr(self, f"_{request.task}")
        return Completion(reply(request), 10, 5)

    @staticmethod
    def _grade_answer(request: LLMRequest) -> str:
        rubric, _ = json.JSONDecoder().raw_decode(request.prompt)
        answer = request.prompt.split("<answer>", 1)[1]
        value = re.search(r"value=(\S+)", answer)
        return json.dumps(
            {
                "criteria": [
                    {"id": c["id"], "met": f"[{c['id']}]" in answer, "evidence": c["id"]}
                    for c in rubric["criteria"]
                ],
                "misconceptions": [
                    {"id": m["id"], "evidence": m["id"]}
                    for m in rubric["possible_misconceptions"]
                    if f"{{{m['id']}}}" in answer
                ],
                "final_value": value[1] if value else "",
            }
        )

    @staticmethod
    def _ask_follow_up(request: LLMRequest) -> str:
        return json.dumps({"text": "Could you be more precise?"})

    @staticmethod
    def _explain_concept(request: LLMRequest) -> str:
        source = re.search(r"\[([a-z]+\.[a-z0-9_]+)\]\n", request.prompt)[1]
        return json.dumps({"text": f"Here is the idea [{source}]."})

    @staticmethod
    def _generate_exercise(request: LLMRequest) -> str:
        return json.dumps({"text": request.prompt.split("Exercise:\n")[1]})

    @staticmethod
    def _check_exercise(request: LLMRequest) -> str:
        names = (
            "flagged_and_really_positive",
            "flagged_but_really_negative",
            "really_positive_but_missed",
        )
        numbers = [int(n) for n in re.findall(r"\d+", request.prompt)]
        return json.dumps(dict(zip(names, numbers, strict=True)))

    @staticmethod
    def _write_report(request: LLMRequest) -> str:
        return json.dumps({"text": "Good work, keep going."})


class BrokenProvider:
    model = "broken"

    def complete(self, request: LLMRequest) -> Completion:
        raise ProviderError("down")


@pytest.fixture
def content():
    return load_content()


@pytest.fixture
def settings():
    return Settings(provider="fake")


@pytest.fixture
def provider():
    return FakeProvider()


@pytest.fixture
def session(settings, provider):
    return InterviewSession(settings, provider, sleep=lambda seconds: None)


def perfect_answer(question) -> str:
    """An answer that meets every criterion for the FakeProvider."""
    text = " ".join(f"[{c.id}]" for c in question.criteria)
    if question.numeric:
        from probe.calculator import ConfusionCounts, classification_metrics

        metrics = classification_metrics(ConfusionCounts(**question.numeric.inputs))
        text += f" value={getattr(metrics, question.numeric.field):.2f}"
    return text
