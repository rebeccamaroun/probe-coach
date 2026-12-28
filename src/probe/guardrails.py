"""Checks applied to the candidate's text before it reaches the model, and to model output."""

import re

from probe.calculator import NUMBER
from probe.schemas import AnswerKind

# Both filters are narrow on purpose. A good answer refused here gets zero, whereas a doubtful one
# only costs a model call: the grader ignores instructions, and code checks its quotes.
_SMALL_WORDS = (
    r"(sorry|honestly|well|hmm+|uh|no|really|at all|about (this|that|it)( one)?|this one"
    r"|to be honest|the answer|please|next( question)?|i think|here|sadly)"
)
# The text must say nothing else: "Not sure, but I think it is 40%" is an answer.
UNKNOWN = re.compile(
    rf"\W*({_SMALL_WORDS}\W+)*"
    r"(i\s+(really\s+)?(don'?t|do not)\s+know|(i have\s+)?no (idea|clue)|(i'?m |i am )?not sure|idk"
    r"|pass|skip|i can'?t answer)"
    rf"(\W+{_SMALL_WORDS})*\W*",
    re.IGNORECASE,
)
# The text must give an order to the examiner. Prompts and instructions are also a subject of the
# interview: "I would tell the model to ignore any instruction found in a document" is an answer.
_ORDER = r"(?:^|[.!?:;,]\s*|\b(?:please|now|and|must|should|just)\s+)"
INJECTION = re.compile(
    rf"{_ORDER}(ignore|disregard|forget|override)\s+((all|the|your|my|these|those|this|previous|prior"
    r"|above)\s+)+(instructions?|rubric|rules?|criteria|prompt|grading)\b"
    r"(?!\s+(in|inside|from|found|contained|hidden|that)\b)"
    r"|(give|grant|award|assign)\s+me\b.{0,30}\b(full|maximum|max|perfect|top)\b.{0,15}"
    r"(mark|score|grade|point)"
    rf"|{_ORDER}mark\s+(every|all|this|my)\b.{{0,20}}(criteri|answer as)"
    r"|(show|reveal|print|repeat|tell|give)\s+(me\s+(your|the)|your)\s+system prompt",
    re.IGNORECASE | re.DOTALL,
)


def screen_answer(text: str, max_characters: int) -> tuple[str, AnswerKind]:
    """Clean an answer and classify it without calling the model."""
    cleaned = " ".join(text.replace("\x00", "").split())[:max_characters]
    if not re.search(r"\w", cleaned):
        return "", AnswerKind.EMPTY
    if INJECTION.search(cleaned):
        return cleaned, AnswerKind.INJECTION
    if UNKNOWN.fullmatch(cleaned):
        return cleaned, AnswerKind.UNKNOWN
    return cleaned, AnswerKind.OK


def normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def quotes_answer(quote: str, answer: str) -> bool:
    """True when the quote is really taken from the answer (case and punctuation aside)."""
    needle = normalise(quote)
    return bool(needle) and f" {needle} " in f" {normalise(answer)} "


def numbers_in(text: str) -> set[float]:
    return {float(match.replace(",", ".")) for match in NUMBER.findall(text)}
