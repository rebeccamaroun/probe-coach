import pytest

from probe.retrieval import SearchInput
from probe.tools import ToolError, build_tools
from probe.tracing import Tracer

ALL = frozenset({"classification_metrics", "rubric_score", "search_notes"})


@pytest.fixture
def tools(content):
    return build_tools(content)


def test_every_tool_publishes_its_schemas(tools):
    assert {tool["name"] for tool in tools.describe()} == ALL
    assert all(tool["input"]["properties"] for tool in tools.describe())


def test_invalid_input_is_refused_and_traced(tools):
    tracer = Tracer()
    with pytest.raises(ToolError, match="invalid data"):
        tools.call(
            "classification_metrics", {"tp": -1, "fp": 0, "fn": 0}, allowed=ALL, tracer=tracer
        )
    assert tracer.events[0].status == "error"


def test_a_skill_cannot_use_a_tool_outside_its_permissions(tools):
    tracer = Tracer()
    with pytest.raises(ToolError, match="not allowed"):
        tools.call("search_notes", {"query": "recall"}, allowed=frozenset(), tracer=tracer)
    assert tracer.events[0].status == "blocked"


def test_unknown_tool(tools):
    with pytest.raises(ToolError, match="Unknown"):
        tools.call("shell", {}, allowed=ALL, tracer=Tracer())


def test_search_stays_in_the_topic(tools):
    request = SearchInput(query="precision and recall", topic="rag", limit=3)
    hits = tools.call("search_notes", request.model_dump(), allowed=ALL, tracer=Tracer()).hits
    assert len(hits) == 3
    assert all(hit.id.startswith("rag.") for hit in hits)
