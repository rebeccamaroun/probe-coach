"""Real network failures, on local addresses: nothing here leaves the computer."""

import socket

import pytest

from probe.llm.base import LLMRequest, ProviderError
from probe.llm.gemini import GeminiProvider
from probe.llm.ollama import OllamaProvider
from probe.session import InterviewSession

REQUEST = LLMRequest("task", "system", "prompt", {"type": "object"})


@pytest.fixture(params=["refused", "silent"])
def dead_address(request):
    """An address that refuses the connection, or accepts it and never replies."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        if request.param == "silent":
            server.listen()
        yield f"http://127.0.0.1:{server.getsockname()[1]}"


def gemini(address, monkeypatch):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", address)
    return GeminiProvider("gemini-test", "not-a-key", timeout_seconds=1)


def test_gemini_reports_a_network_failure(dead_address, monkeypatch):
    with pytest.raises(ProviderError, match="Network error"):
        gemini(dead_address, monkeypatch).complete(REQUEST)


def test_ollama_reports_a_network_failure(dead_address):
    with pytest.raises(ProviderError, match="unreachable"):
        OllamaProvider("model", dead_address, timeout_seconds=1).complete(REQUEST)


def test_interview_survives_a_lost_connection(settings, monkeypatch):
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        address = f"http://127.0.0.1:{server.getsockname()[1]}"
        provider = gemini(address, monkeypatch)
        limits = settings.limits.model_copy(update={"llm_attempts": 1})
        session = InterviewSession(settings.model_copy(update={"limits": limits}), provider)
        session.start("ada")
        while not session.finished:
            session.answer("A normal answer about the subject.")
    assert session.report.ungraded == 11
