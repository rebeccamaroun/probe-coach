"""Skill interface: a named capability with validated input, output and tool permissions."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel

from probe.config import Settings
from probe.content import Content
from probe.llm.client import LLMClient
from probe.tools import ToolRegistry
from probe.tracing import Tracer


@dataclass(frozen=True)
class SkillContext:
    """Services available to the skills."""

    llm: LLMClient
    tools: ToolRegistry
    content: Content
    tracer: Tracer
    settings: Settings


class Skill[I: BaseModel, O: BaseModel](ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]
    tools: ClassVar[frozenset[str]] = frozenset()

    @abstractmethod
    def run(self, data: I, context: SkillContext) -> O: ...

    def call_tool(self, context: SkillContext, name: str, **arguments: Any) -> Any:
        """Call a tool with the permissions of this skill only."""
        return context.tools.call(name, arguments, allowed=self.tools, tracer=context.tracer)


class SkillRegistry:
    def __init__(self, skills: list[Skill], context: SkillContext) -> None:
        self._skills = {skill.name: skill for skill in skills}
        self._context = context

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"name": s.name, "description": s.description, "tools": sorted(s.tools)}
            for s in self._skills.values()
        ]

    def run(self, name: str, **data: Any) -> Any:
        """Validate the input, run the skill and validate its output."""
        skill = self._skills[name]
        result = skill.run(skill.input_model.model_validate(data), self._context)
        return skill.output_model.model_validate(result.model_dump())
