"""Annotated answers and simulated candidates."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from probe.content import Content
from probe.schemas import Question

HERE = Path(__file__).parent
NOTHING_TO_ADD = "I have nothing to add."
UNKNOWN = "I don't know."
Split = Literal["dev", "test"]


class AnnotatedAnswer(BaseModel):
    """An answer with the verdict expected from a perfect grader."""

    question: Question
    kind: str
    text: str
    follow_up: str | None = None
    reply: str | None = None
    met: set[str]
    misconceptions: set[str] = set()


class Expected(BaseModel):
    weak: set[str]
    remediate: set[str]
    recovered: set[str] = set()


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: Split
    summary: str
    topics: dict[str, Literal["vague", "stuck", "unknown"]] = {}
    misconceptions: dict[str, int] = {}
    slips: list[str] = []
    learns_after: int = 1
    first_reply: str | None = None
    expected: Expected


@lru_cache(maxsize=1)
def answer_bank() -> dict:
    bank: dict = {}
    for path in sorted((HERE / "answers").glob("*.yaml")):
        bank |= yaml.safe_load(path.read_text("utf-8"))
    return bank


@lru_cache(maxsize=1)
def load_candidates() -> list[Candidate]:
    raw = yaml.safe_load((HERE / "candidates.yaml").read_text("utf-8"))
    return [Candidate(**item) for item in raw]


def annotated_answers(content: Content, split: Split) -> list[AnnotatedAnswer]:
    """Every annotated answer of a split. Exercises use one variant for each split."""
    bank = answer_bank()
    items: list[AnnotatedAnswer] = []
    for question in content.questions.values():
        answers = bank[question.id][split]
        every = {c.id for c in question.criteria}

        def met(raw: dict, every: set[str] = every) -> set[str]:
            return every if raw["met"] == "all" else set(raw["met"])

        strong, vague, reply = answers["strong"], answers["vague"], answers["reply"]
        items.append(
            AnnotatedAnswer(question=question, kind="strong", text=strong["text"], met=met(strong))
        )
        items.append(
            AnnotatedAnswer(question=question, kind="vague", text=vague["text"], met=met(vague))
        )
        items.append(
            AnnotatedAnswer(
                question=question,
                kind="follow_up",
                text=vague["text"],
                follow_up=question.criteria[0].follow_up,
                reply=reply["text"],
                met=met(reply),
            )
        )
        items += [
            AnnotatedAnswer(
                question=question,
                kind="misconception",
                text=wrong["text"],
                met=met(wrong),
                misconceptions={concept},
            )
            for concept, wrong in answers["wrong"].items()
        ]
    index = 0 if split == "dev" else 1
    for concept, template in content.exercises.items():
        question = template.render(index)
        texts = bank[template.id][index]
        every = {c.id for c in question.criteria}
        items.append(
            AnnotatedAnswer(
                question=question, kind="exercise_right", text=texts["right"], met=every
            )
        )
        items.append(
            AnnotatedAnswer(
                question=question,
                kind="exercise_wrong",
                text=texts["wrong"],
                met=set(),
                misconceptions={concept},
            )
        )
    return items


def partial_answers(content: Content) -> list[AnnotatedAnswer]:
    """Answers that cover some of the criteria only, in spoken style. Two for each question."""
    raw = yaml.safe_load((HERE / "answers_partial.yaml").read_text("utf-8"))
    return [
        AnnotatedAnswer(
            question=content.questions[question_id],
            kind="partial",
            text=answer["text"],
            met=set(answer["met"]),
        )
        for question_id, answers in raw.items()
        for answer in answers
    ]
