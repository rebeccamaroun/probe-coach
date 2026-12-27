"""Entry point used by the app, the notebooks and the evaluation: start, answer, resume."""

import sqlite3
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from probe.config import RUNTIME_DIR, Settings
from probe.content import Content, load_content
from probe.graph import Workflow
from probe.llm.base import Provider
from probe.llm.client import LLMClient
from probe.profile import ProfileStore
from probe.schemas import LearnerProfile, Question, Report
from probe.skills import SkillContext, build_skills
from probe.tools import build_tools
from probe.tracing import Tracer


class InterviewSession:
    """One interview. Without a directory, everything stays in memory."""

    def __init__(
        self,
        settings: Settings,
        provider: Provider,
        *,
        session_id: str | None = None,
        directory: Path | None = None,
        content: Content | None = None,
        sleep: Any = None,
    ) -> None:
        self.id = session_id or uuid.uuid4().hex[:12]
        self.content = content or load_content()
        self.tracer = Tracer(directory / "traces" / f"{self.id}.jsonl" if directory else None)
        self._store = ProfileStore(directory / "profiles.sqlite") if directory else None
        client_options = {"sleep": sleep} if sleep else {}
        client = LLMClient(provider, settings.limits, self.tracer, **client_options)
        tools = build_tools(self.content)
        context = SkillContext(client, tools, self.content, self.tracer, settings)
        workflow = Workflow(self.content, build_skills(context), settings, self.tracer)
        self._graph = workflow.compile(_checkpointer(directory))
        self._config = {
            "configurable": {"thread_id": self.id},
            "recursion_limit": settings.limits.graph_steps,
        }

    def start(self, learner: str) -> None:
        """Begin the interview with the stored profile of the learner."""
        profile = self._store.load(learner) if self._store else LearnerProfile(learner=learner)
        profile.sessions += 1
        self._run(
            {
                "profile": profile.model_dump(mode="json"),
                "asked": [],
                "remediations": 0,
                "attempts": [],
                "transcript": [],
            }
        )

    def answer(self, text: str) -> None:
        if self.finished:
            raise RuntimeError("The interview is finished.")
        self._run(Command(resume=text))

    def _run(self, value: Any) -> None:
        self._graph.invoke(value, self._config)
        if self._store:
            self._store.save(self.profile)

    @property
    def state(self) -> dict[str, Any]:
        return self._graph.get_state(self._config).values

    @property
    def started(self) -> bool:
        return bool(self.state)

    @property
    def finished(self) -> bool:
        return "report" in self.state

    @property
    def question(self) -> Question:
        return Question.model_validate(self.state["question"])

    @property
    def profile(self) -> LearnerProfile:
        return LearnerProfile.model_validate(self.state["profile"])

    @property
    def transcript(self) -> list[dict[str, Any]]:
        return self.state.get("transcript", [])

    @property
    def report(self) -> Report:
        return Report.model_validate(self.state["report"])

    def diagram(self) -> str:
        """Mermaid source of the workflow."""
        return self._graph.get_graph().draw_mermaid()


def _checkpointer(directory: Path | None) -> BaseCheckpointSaver:
    if directory is None:
        return InMemorySaver()
    directory.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(directory / "sessions.sqlite", check_same_thread=False)
    return SqliteSaver(connection)


def delete_learner(learner: str, directory: Path = RUNTIME_DIR) -> None:
    """Erase the stored profile of a learner."""
    ProfileStore(directory / "profiles.sqlite").delete(learner)
