"""Generates an easier exercise from a checked template.

The template fixes the objective, the numbers and the rubric. The model only changes the setting,
and the result is rejected if a number or a label is lost.
"""

import re

from pydantic import BaseModel, Field

from probe.guardrails import numbers_in
from probe.llm.client import LLMUnavailable
from probe.schemas import ExerciseTemplate, Question
from probe.skills.base import Skill, SkillContext

MAX_WORDS = 90
LABEL = re.compile(r"\w ([A-Z])\b(?!')")
TECHNICAL_TERM = re.compile(r"\b[A-Z][A-Z0-9]+\b")
SYSTEM = """You adapt short exercises for a student who prepares interviews in data and AI.
Rewrite the exercise in another realistic setting (another company, product or sector).
- Keep exactly the same reasoning, the same questions and the same technical terms. The type of
  system does not change: a language model stays a language model, a RAG assistant stays one.
- Keep every number in digits, with the same role, and add no other number.
- Keep names such as A and B.
- Do not give the answer or a hint. Use 80 words at most and finish with the question."""
SOLVE_SYSTEM = """Read the exercise and extract the counts it gives. Do not solve it."""


class ExerciseInput(BaseModel):
    concept: str
    index: int = Field(ge=0, description="Which variant to use, so that a retry is different.")


class ExerciseText(BaseModel):
    text: str


class ExtractedCounts(BaseModel):
    """Independent reading of a numeric exercise, compared with the template."""

    flagged_and_really_positive: int
    flagged_but_really_negative: int
    really_positive_but_missed: int


class GenerateExercise(Skill[ExerciseInput, Question]):
    name = "generate_exercise"
    description = "Create an easier exercise aimed at one misconception."
    input_model = ExerciseInput
    output_model = Question

    def run(self, data: ExerciseInput, context: SkillContext) -> Question:
        template = context.content.exercises[data.concept]
        exercise = template.render(data.index)
        numbers, names = numbers_in(exercise.text), _names(exercise.text)

        def check(result: ExerciseText) -> None:
            if numbers_in(result.text) != numbers:
                expected = ", ".join(f"{number:g}" for number in sorted(numbers))
                raise ValueError(f"use exactly these numbers, in digits: {expected}")
            if missing := names - _names(result.text):
                raise ValueError(f"keep these names and terms: {sorted(missing)}")
            if not result.text.strip().endswith("?") or len(result.text.split()) > MAX_WORDS:
                raise ValueError(f"finish with the question and use at most {MAX_WORDS} words")

        try:
            text = context.llm.generate(
                self.name,
                system=SYSTEM,
                prompt=f"Objective: {exercise.objective}\n\nExercise:\n{exercise.text}",
                output=ExerciseText,
                check=check,
            ).text
            if template.numeric:
                self._check_roles(text, template, data.index, context)
        except (LLMUnavailable, ValueError) as error:
            context.tracer.record("node", self.name, status="fallback", reason=str(error))
            return exercise
        return exercise.model_copy(update={"text": text})

    def _check_roles(
        self, text: str, template: ExerciseTemplate, index: int, context: SkillContext
    ) -> None:
        """Make sure that each number kept its meaning in the new setting."""
        counts = context.llm.generate(
            "check_exercise", system=SOLVE_SYSTEM, prompt=text, output=ExtractedCounts
        )
        expected = template.variants[index % len(template.variants)]
        found = {
            "tp": counts.flagged_and_really_positive,
            "fp": counts.flagged_but_really_negative,
            "fn": counts.really_positive_but_missed,
        }
        if found != expected:
            raise ValueError(f"the numbers changed roles: {found} instead of {expected}")


def _names(text: str) -> set[str]:
    """Labels such as "Tree A" and technical terms such as "RAG"."""
    return set(LABEL.findall(text)) | set(TECHNICAL_TERM.findall(text))
