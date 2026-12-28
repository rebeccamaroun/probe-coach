"""Reference systems: a fixed list of questions, and two graders made of a single prompt."""

from pydantic import BaseModel, Field

from evaluation.dataset import AnnotatedAnswer, Candidate
from evaluation.simulate import SimulatedCandidate
from probe.config import Settings
from probe.content import Content
from probe.guardrails import screen_answer
from probe.llm.client import LLMClient
from probe.schemas import AnswerKind, Grade
from probe.skills import SkillRegistry
from probe.skills.grading import no_answer_grade


def fixed_sequence(content: Content, interview_questions: int) -> list[str]:
    """The same questions for everybody: the diagnostic, then the topics in turn."""
    diagnostic = [content.diagnostic(topic)[0].id for topic in content.topics]
    rounds = zip(*(content.interview(topic) for topic in content.topics), strict=True)
    interview = [question.id for turn in rounds for question in turn]
    return diagnostic + interview[:interview_questions]


def run_fixed_list(
    candidate: Candidate, content: Content, skills: SkillRegistry, settings: Settings
) -> list[tuple[str, Grade]]:
    """Ask the fixed list with the same grader as Probe, without any adaptation."""
    simulated = SimulatedCandidate(candidate)
    grades = []
    for question_id in fixed_sequence(content, settings.limits.interview_questions):
        question = content.questions[question_id]
        text, kind = screen_answer(simulated.answer(question), settings.limits.answer_characters)
        if kind is AnswerKind.OK:
            grade = skills.run("grade_answer", question=question, answer=text)
        else:
            grade = no_answer_grade(question, "")
        grades.append((question_id, grade))
    return grades


class PromptGrade(BaseModel):
    score: int = Field(ge=0, le=10)
    feedback: str


SIMPLE_SYSTEM = """You are an interview coach for data and AI roles.
Grade the candidate's answer from 0 to 10 and give short feedback."""


RUBRIC_SYSTEM = """You are a strict interview coach for data and AI roles.
Grade the answer from 0 to 10 with the rubric. The candidate passes from 7.
A wrong belief caps the grade at 5."""


def grade_simply(item: AnnotatedAnswer, llm: LLMClient) -> float:
    """What a user gets by pasting the question and the answer in a chat assistant."""
    text = f"{item.text}\n{item.reply}" if item.reply else item.text
    result = llm.generate(
        "simple_grade",
        system=SIMPLE_SYSTEM,
        prompt=f"Question: {item.question.text}\n\nAnswer: {text}",
        output=PromptGrade,
    )
    return result.score / 10


def grade_with_rubric_prompt(item: AnnotatedAnswer, llm: LLMClient) -> float:
    """The same single prompt with everything Probe knows: rubric, reference and pass mark."""
    text = f"{item.text}\n{item.reply}" if item.reply else item.text
    rubric = "\n".join(f"- ({c.weight:g} points) {c.description}" for c in item.question.criteria)
    result = llm.generate(
        "rubric_grade",
        system=RUBRIC_SYSTEM,
        prompt=(
            f"Question: {item.question.text}\n\nRubric:\n{rubric}\n\n"
            f"Reference: {item.question.reference}\n\nAnswer: {text}"
        ),
        output=PromptGrade,
    )
    return result.score / 10
