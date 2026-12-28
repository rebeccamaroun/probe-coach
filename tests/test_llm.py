import pytest
from pydantic import BaseModel

from probe.config import Limits
from probe.llm.base import Completion, ProviderError
from probe.llm.client import LLMClient, LLMUnavailable
from probe.llm.recordings import RecordingProvider, Recordings, ReplayProvider
from probe.tracing import Tracer


class Answer(BaseModel):
    value: int


class ScriptedProvider:
    model = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, request):
        self.prompts.append(request.prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Completion(reply)


def ask(provider, limits=None, waits=None, **options):
    tracer = Tracer()
    sleep = waits.append if waits is not None else lambda seconds: None
    client = LLMClient(provider, limits or Limits(), tracer, sleep=sleep)
    result = client.generate("task", system="s", prompt="p", output=Answer, **options)
    return result, tracer


def test_invalid_output_is_repaired_with_the_reason():
    provider = ScriptedProvider("not json", '{"value": 3}')
    result, tracer = ask(provider)
    assert result.value == 3
    assert "rejected" in provider.prompts[1]
    assert [event.status for event in tracer.events] == ["error", "ok"]


def test_business_rule_is_enforced():
    def check(answer):
        if answer.value > 10:
            raise ValueError("too large")

    provider = ScriptedProvider('{"value": 50}', '{"value": 5}')
    assert ask(provider, check=check)[0].value == 5
    assert "too large" in provider.prompts[1]


def test_attempts_are_bounded_and_waits_follow_the_provider():
    waits = []
    provider = ScriptedProvider(*[ProviderError("busy", retry_after=2)] * 5)
    with pytest.raises(LLMUnavailable):
        ask(provider, Limits(llm_attempts=3), waits)
    assert len(provider.prompts) == 3
    assert waits == [2, 4]


def test_permanent_error_is_not_retried():
    provider = ScriptedProvider(ProviderError("bad key", retryable=False))
    with pytest.raises(LLMUnavailable):
        ask(provider)
    assert len(provider.prompts) == 1


def test_call_budget():
    provider = ScriptedProvider("bad", "bad", "bad")
    with pytest.raises(LLMUnavailable, match="budget"):
        ask(provider, Limits(llm_calls=2))
    assert len(provider.prompts) == 2


def test_recording_then_replay(tmp_path):
    path = tmp_path / "calls.jsonl"
    ask(RecordingProvider(ScriptedProvider('{"value": 7}'), Recordings(path)))
    result, tracer = ask(ReplayProvider("scripted", Recordings(path)))
    assert result.value == 7
    assert tracer.events[0].detail["source"] == "replay"


def test_replay_never_invents_an_answer(tmp_path):
    with pytest.raises(LLMUnavailable, match="No recorded answer"):
        ask(ReplayProvider("scripted", Recordings(tmp_path / "none.jsonl")))
