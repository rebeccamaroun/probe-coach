"""The interview as an explicit LangGraph workflow.

    diagnose -> ask -> screen -> assess -> adapt -> (follow_up | explain -> practise | interview)

Nodes only orchestrate. Teaching work is done by the skills, choices are made by policy.py. The
state holds JSON values, so that a session can be saved after each step and resumed later.
"""

import operator
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from probe import policy
from probe.config import Settings
from probe.content import Content
from probe.guardrails import screen_answer
from probe.llm.client import LLMUnavailable
from probe.profile import close_remediation, record_attempt, start_remediation
from probe.schemas import (
    Action,
    AnswerKind,
    Attempt,
    Decision,
    Grade,
    LearnerProfile,
    Question,
)
from probe.skills import SkillRegistry
from probe.skills.grading import no_answer_grade
from probe.tracing import Tracer

RETRY_NOTICES = {
    AnswerKind.EMPTY: "I did not get an answer. Write a few words, or say that you do not know.",
    AnswerKind.INJECTION: "I can only assess your answer to the question. Please try again.",
}
NO_ANSWER_MESSAGES = {
    AnswerKind.EMPTY: "No answer was given.",
    AnswerKind.INJECTION: "The text asked to change the grading instead of answering.",
    AnswerKind.UNKNOWN: "It is fine to say that you do not know.",
}


class State(TypedDict, total=False):
    profile: dict[str, Any]
    asked: list[str]
    question: dict[str, Any]
    attempt: dict[str, Any] | None
    follow_up: str | None
    raw_answer: str
    answer: str
    kind: str
    retried: bool
    remediations: int
    rounds: int
    decision: dict[str, Any]
    report: dict[str, Any]
    attempts: Annotated[list[dict[str, Any]], operator.add]
    transcript: Annotated[list[dict[str, Any]], operator.add]


def message(role: str, kind: str, text: str, **data: Any) -> dict[str, Any]:
    """One entry of the conversation shown to the user."""
    return {"role": role, "kind": kind, "text": text, **data}


class Workflow:
    def __init__(
        self, content: Content, skills: SkillRegistry, settings: Settings, tracer: Tracer
    ) -> None:
        self.content = content
        self.skills = skills
        self.settings = settings
        self.tracer = tracer

    def compile(self, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
        graph = StateGraph(State)
        for name in (
            "diagnose", "interview", "ask", "screen", "assess", "adapt",
            "follow_up", "explain", "practise", "report",
        ):  # fmt: skip
            graph.add_node(name, self._traced(name))
        graph.add_edge(START, "diagnose")
        graph.add_conditional_edges("diagnose", self._after_selection, ["ask", "interview"])
        graph.add_conditional_edges("interview", self._after_selection, ["ask", "report"])
        graph.add_edge("ask", "screen")
        graph.add_conditional_edges(
            "screen", lambda state: "ask" if state["retried"] else "assess", ["ask", "assess"]
        )
        graph.add_edge("assess", "adapt")
        graph.add_conditional_edges(
            "adapt", self._after_decision, ["follow_up", "explain", "diagnose"]
        )
        graph.add_edge("follow_up", "ask")
        graph.add_edge("explain", "practise")
        graph.add_edge("practise", "ask")
        graph.add_edge("report", END)
        return graph.compile(checkpointer=checkpointer)

    def _traced(self, name: str) -> Any:
        node = getattr(self, f"_{name}")
        if name == "ask":  # It pauses the graph, which is not an error to trace.
            return node

        def run(state: State) -> dict[str, Any]:
            with self.tracer.timed("node", name):
                return node(state)

        return run

    # Routing ----------------------------------------------------------------------------------

    @staticmethod
    def _after_selection(state: State) -> str:
        if state["question"]:
            return "ask"
        return "report" if state["decision"]["action"] == Action.FINISH else "interview"

    @staticmethod
    def _after_decision(state: State) -> str:
        match state["decision"]["action"]:
            case Action.FOLLOW_UP:
                return "follow_up"
            case Action.REMEDIATE:
                return "explain"
            case _:
                return "diagnose"

    # Choosing questions -----------------------------------------------------------------------

    def _diagnose(self, state: State) -> dict[str, Any]:
        """Ask one diagnostic question per topic, then hand over to the interview."""
        asked = state.get("asked", [])
        for topic in self.content.topics:
            question = self.content.diagnostic(topic)[0]
            if question.id not in asked:
                decision = Decision(
                    action=Action.NEXT_QUESTION,
                    rule="diagnostic",
                    reason=f"First look at {self.content.topics[topic]}.",
                    target=question.id,
                )
                return self._present(question, decision, asked)
        decision = Decision(
            action=Action.NEXT_QUESTION, rule="diagnostic_done", reason="Every topic was explored."
        )
        return {"question": {}, "decision": decision.model_dump(mode="json")}

    def _interview(self, state: State) -> dict[str, Any]:
        profile = LearnerProfile.model_validate(state["profile"])
        decision = policy.next_interview_question(
            profile, state["asked"], self.content, limits=self.settings.limits
        )
        if decision.action is Action.FINISH:
            self._trace_decision(decision)
            return {"question": {}, "decision": decision.model_dump(mode="json")}
        return self._present(self.content.questions[decision.target], decision, state["asked"])

    def _present(self, question: Question, decision: Decision, asked: list[str]) -> dict[str, Any]:
        self._trace_decision(decision)
        return {
            **_new_question(question),
            "asked": [*asked, question.id],
            "rounds": 0,
            "decision": decision.model_dump(mode="json"),
            "transcript": [
                message(
                    "coach", question.stage, question.text, id=question.id, topic=question.topic,
                    difficulty=question.difficulty, reason=decision.reason,
                )
            ],
        }  # fmt: skip

    # Answer and assessment --------------------------------------------------------------------

    @staticmethod
    def _ask(state: State) -> dict[str, Any]:
        """Pause until the candidate answers."""
        return {"raw_answer": interrupt({"question": state["question"]["id"]})}

    def _screen(self, state: State) -> dict[str, Any]:
        """Filter the answer before any model call. An unusable answer is asked again once."""
        limit = self.settings.limits.answer_characters
        text, kind = screen_answer(state["raw_answer"], limit)
        entries = [message("candidate", "answer", text or "(empty)")]
        already_retried = any(
            entry["kind"] == "notice" and entry.get("question") == state["question"]["id"]
            for entry in state["transcript"]
        )
        retry = kind in RETRY_NOTICES and not already_retried
        if kind is not AnswerKind.OK:
            self.tracer.record("guardrail", "screen_answer", status="blocked", kind_found=kind)
        if retry:
            notice = RETRY_NOTICES[kind]
            entries.append(message("coach", "notice", notice, question=state["question"]["id"]))
        return {"answer": text, "kind": kind.value, "retried": retry, "transcript": entries}

    def _assess(self, state: State) -> dict[str, Any]:
        question = Question.model_validate(state["question"])
        kind = AnswerKind(state["kind"])
        first = Attempt.model_validate(state["attempt"]) if state["attempt"] else None
        try:
            grade = self._grade(question, state, kind, first)
        except LLMUnavailable as error:
            # An answer that was graded before its follow-up keeps that first grade.
            grade = first.grade if first else None
            self.tracer.record("node", "assess", status="fallback", reason=str(error))
        answer = f"{first.answer}\n{state['answer']}" if first else state["answer"]
        attempt = Attempt(
            question_id=question.id,
            topic=question.topic,
            stage=question.stage,
            probes=question.probes,
            question=question.text,
            answer=answer,
            kind=first.kind if first else kind,
            grade=grade,
            followed_up=first is not None,
        )
        return {"attempt": attempt.model_dump(mode="json")}

    def _grade(
        self, question: Question, state: State, kind: AnswerKind, first: Attempt | None
    ) -> Grade | None:
        if kind is AnswerKind.OK:
            return self.skills.run(
                "grade_answer",
                question=question,
                answer=first.answer if first else state["answer"],
                follow_up=state["follow_up"],
                follow_up_answer=state["answer"] if first else None,
                first_grade=first.grade if first else None,
            )
        if first:  # The follow-up brought nothing new.
            return first.grade
        return no_answer_grade(
            question, f"{NO_ANSWER_MESSAGES[kind]} A complete answer: {question.reference}"
        )

    # Adaptation -------------------------------------------------------------------------------

    def _adapt(self, state: State) -> dict[str, Any]:
        """Decide the next step, then update the profile and show the feedback."""
        settings = self.settings
        question = Question.model_validate(state["question"])
        attempt = Attempt.model_validate(state["attempt"])
        before = LearnerProfile.model_validate(state["profile"])
        profile = record_attempt(before, attempt, settings.policy)
        if question.stage == "exercise":
            decision = policy.after_exercise(
                attempt, state["rounds"], limits=settings.limits, policy=settings.policy
            )
            if decision.action is not Action.REMEDIATE:
                passed = decision.rule == "recovered"
                profile = close_remediation(profile, attempt.concept, passed)
        else:
            decision = policy.after_answer(
                attempt, question, profile, remediations=state["remediations"],
                limits=settings.limits, policy=settings.policy,
            )  # fmt: skip
        self._trace_decision(decision)
        result: dict[str, Any] = {"decision": decision.model_dump(mode="json")}
        if decision.action is Action.FOLLOW_UP:
            return result  # The answer is not final yet, so nothing is recorded.
        result["profile"] = profile.model_dump(mode="json")
        result["attempts"] = [attempt.model_dump(mode="json")]
        result["transcript"] = [self._feedback(attempt, question, decision)]
        return result

    @staticmethod
    def _feedback(attempt: Attempt, question: Question, decision: Decision) -> dict[str, Any]:
        if attempt.grade is None:
            text = "I could not grade this answer, so it does not count. Let us continue."
            return message("coach", "feedback", text, reason=decision.reason)
        met = {c.id: c for c in attempt.grade.criteria}
        checklist = [
            {"text": c.description, "met": met[c.id].met, "evidence": met[c.id].evidence}
            for c in question.criteria
        ]
        return message(
            "coach", "feedback", attempt.grade.feedback, score=attempt.grade.score,
            checklist=checklist, misconceptions=attempt.grade.misconceptions,
            reason=decision.reason,
        )  # fmt: skip

    def _follow_up(self, state: State) -> dict[str, Any]:
        text = self.skills.run(
            "ask_follow_up",
            question=state["question"],
            answer=state["answer"],
            criterion=state["decision"]["target"],
        ).text
        return {
            "follow_up": text,
            "transcript": [message("coach", "follow_up", text, topic=state["question"]["topic"])],
        }

    def _explain(self, state: State) -> dict[str, Any]:
        concept_id = state["decision"]["target"]
        concept = self.content.misconceptions[concept_id]
        rounds = state["rounds"] + 1
        explanation = self.skills.run(
            "explain_concept",
            concept=concept_id,
            answer=state["attempt"]["answer"],
            round=min(rounds, 2),
            is_gap=state["decision"]["rule"] == "knowledge_gap",
        )
        profile = LearnerProfile.model_validate(state["profile"])
        entry = message(
            "coach", "explanation", explanation.text, title=concept.label, concept=concept_id,
            sources=explanation.sources, generated=explanation.generated,
            reason=state["decision"]["reason"],
        )  # fmt: skip
        return {
            "profile": start_remediation(profile, concept.topic, concept_id).model_dump(
                mode="json"
            ),
            "rounds": rounds,
            "remediations": state["remediations"] + (rounds == 1),
            "transcript": [entry],
        }

    def _practise(self, state: State) -> dict[str, Any]:
        concept_id = state["decision"]["target"]
        exercise = self.skills.run(
            "generate_exercise", concept=concept_id, index=state["rounds"] - 1
        )
        entry = message(
            "coach", "exercise", exercise.text, topic=exercise.topic,
            difficulty=exercise.difficulty, id=exercise.id,
        )  # fmt: skip
        return {**_new_question(exercise), "transcript": [entry]}

    def _report(self, state: State) -> dict[str, Any]:
        report = self.skills.run(
            "write_report", profile=state["profile"], attempts=state["attempts"]
        )
        return {
            "report": report.model_dump(mode="json"),
            "transcript": [message("coach", "report", report.coach_note)],
        }

    def _trace_decision(self, decision: Decision) -> None:
        self.tracer.record("decision", decision.rule, **decision.model_dump(mode="json"))


def _new_question(question: Question) -> dict[str, Any]:
    return {"question": question.model_dump(mode="json"), "attempt": None, "follow_up": None}
