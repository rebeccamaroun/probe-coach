"""Domain models shared by the whole application."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    """Base model that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid")


# Teaching content -----------------------------------------------------------------------------


class Criterion(Strict):
    id: str
    weight: float = Field(gt=0)
    description: str
    follow_up: str


class NumericCheck(Strict):
    """Tells the calculator how to obtain the expected value of a question."""

    criterion: str
    tool: str
    field: str
    inputs: dict[str, float] = {}
    traps: dict[str, str] = Field(
        default={}, description="Wrong field -> misconception it reveals."
    )


class Question(Strict):
    id: str
    topic: str
    stage: Literal["diagnostic", "interview", "exercise"]
    difficulty: int = Field(ge=1, le=3)
    objective: str
    text: str
    probes: list[str] = Field(min_length=1)
    criteria: list[Criterion] = Field(min_length=1)
    reference: str
    numeric: NumericCheck | None = None


class ExerciseTemplate(Strict):
    id: str
    topic: str
    misconception: str
    difficulty: int = Field(ge=1, le=3)
    objective: str
    template: str
    variants: list[dict[str, float | int]] = Field(min_length=1)
    criteria: list[Criterion] = Field(min_length=1)
    reference: str
    numeric: NumericCheck | None = None

    def render(self, index: int) -> Question:
        """Build a gradable question from one variant (indexes wrap around)."""
        values = self.variants[index % len(self.variants)]
        numeric = self.numeric.model_copy(update={"inputs": values}) if self.numeric else None
        return Question(
            id=self.id,
            topic=self.topic,
            stage="exercise",
            difficulty=self.difficulty,
            objective=self.objective,
            text=self.template.format(**values),
            probes=[self.misconception],
            criteria=self.criteria,
            reference=self.reference,
            numeric=numeric,
        )


class Misconception(Strict):
    id: str
    topic: str
    label: str
    belief: str
    correction: str
    note: str


class NoteSection(Strict):
    id: str
    topic: str
    title: str
    text: str


# Assessment -----------------------------------------------------------------------------------


class CriterionResult(Strict):
    id: str
    met: bool
    evidence: str = ""
    after_follow_up: bool = False


class Grade(Strict):
    """Result of an assessment. The score is always computed by the application."""

    score: float = Field(ge=0, le=1)
    criteria: list[CriterionResult]
    misconceptions: list[str] = []
    feedback: str
    corrections: list[str] = Field(default=[], description="Model claims overruled by the checks.")

    @property
    def missing(self) -> list[str]:
        return [c.id for c in self.criteria if not c.met]


class AnswerKind(StrEnum):
    """Outcome of the input guardrail."""

    OK = "ok"
    EMPTY = "empty"
    UNKNOWN = "unknown"
    INJECTION = "injection"


class Attempt(Strict):
    """One question with the final state of its answer."""

    question_id: str
    topic: str
    stage: str
    probes: list[str] = Field(min_length=1, description="Misconceptions the question can reveal.")
    question: str
    answer: str
    kind: AnswerKind
    grade: Grade | None = None
    followed_up: bool = False

    @property
    def concept(self) -> str:
        """Main concept of the question, explained in case of a knowledge gap."""
        return self.probes[0]


class Explanation(Strict):
    concept: str
    round: int
    text: str
    sources: list[str]
    generated: bool = Field(description="False when the course note is shown as it is.")


# Learner profile ------------------------------------------------------------------------------


class TopicState(Strict):
    mastery: float = Field(0.5, ge=0, le=1)
    scores: list[float] = []
    low_streak: int = Field(0, description="Consecutive low scores since the last explanation.")


class ConceptStatus(StrEnum):
    SUSPECTED = "suspected"
    CLEARED = "cleared"
    RECOVERED = "recovered"
    TO_REVISE = "to_revise"


class ConceptState(Strict):
    """Memory of one tracked mistake."""

    seen: int = 0
    open: int = Field(0, description="Occurrences since the last explanation.")
    remediations: int = 0
    status: ConceptStatus = ConceptStatus.SUSPECTED


class LearnerProfile(Strict):
    learner: str
    topics: dict[str, TopicState] = {}
    concepts: dict[str, ConceptState] = {}
    sessions: int = 0


# Decisions ------------------------------------------------------------------------------------


class Action(StrEnum):
    FOLLOW_UP = "follow_up"
    REMEDIATE = "remediate"
    NEXT_QUESTION = "next_question"
    FINISH = "finish"


class Decision(Strict):
    """An adaptation choice with the rule that produced it."""

    action: Action
    rule: str
    reason: str
    target: str | None = None


class Report(Strict):
    learner: str
    overall: float
    topics: dict[str, float]
    strengths: list[str]
    gaps: list[str]
    recovered: list[str]
    to_revise: list[str]
    reading: list[str] = Field(description="Course note sections to read again.")
    ungraded: int
    coach_note: str
