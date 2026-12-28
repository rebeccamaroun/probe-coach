"""Tool registry: each tool has a validated input and output, and every call is traced."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from probe import calculator
from probe.content import Content
from probe.retrieval import NoteSearch, SearchInput, SearchOutput
from probe.tracing import Tracer


class ToolError(RuntimeError):
    """A tool was refused, received invalid data or failed."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    run: Callable[[Any], BaseModel]


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input": tool.input_model.model_json_schema(),
                "output": tool.output_model.model_json_schema(),
            }
            for tool in self._tools.values()
        ]

    def call(
        self, name: str, arguments: dict[str, Any], *, allowed: frozenset[str], tracer: Tracer
    ) -> Any:
        """Check the permission, validate the input, run the tool and validate its output."""
        if name not in self._tools:
            raise ToolError(f"Unknown tool: {name}")
        if name not in allowed:
            tracer.record("tool", name, status="blocked", reason="not allowed for this skill")
            raise ToolError(f"Tool not allowed here: {name}")
        tool = self._tools[name]
        with tracer.timed("tool", name, input=arguments) as detail:
            try:
                result = tool.run(tool.input_model.model_validate(arguments))
                output = tool.output_model.model_validate(result.model_dump())
            except ValidationError as error:
                raise ToolError(f"{name}: invalid data ({error.error_count()} errors)") from error
            detail["output"] = _summary(output)
        return output


def _summary(output: BaseModel) -> dict[str, Any]:
    if isinstance(output, SearchOutput):
        return {"hits": [{"id": hit.id, "score": hit.score} for hit in output.hits]}
    return output.model_dump()


def build_tools(content: Content) -> ToolRegistry:
    return ToolRegistry(
        [
            Tool(
                "classification_metrics",
                "Compute precision, recall, accuracy and F1 from the four outcome counts.",
                calculator.ConfusionCounts,
                calculator.ClassificationMetrics,
                calculator.classification_metrics,
            ),
            Tool(
                "rubric_score",
                "Turn criterion results into a score between 0 and 1.",
                calculator.ScoreInput,
                calculator.ScoreOutput,
                calculator.rubric_score,
            ),
            Tool(
                "search_notes",
                "Find the course note sections closest to a query.",
                SearchInput,
                SearchOutput,
                NoteSearch(content),
            ),
        ]
    )
