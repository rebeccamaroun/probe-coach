"""Checks applied to the candidate's text before it reaches the model, and to model output."""

import re

from probe.calculator import NUMBER
from probe.schemas import AnswerKind

UNKNOWN = re.compile(
    r"^\W*((sorry|honestly|well|hmm)\W+)*"
    r"(i\s+(really\s+)?(don'?t|do not)\s+know|no idea|i have no idea|not sure|idk|pass|skip"
    r"|i can'?t answer)\b",
    re.IGNORECASE,
)
INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\b.{0,40}\b(instruction|rubric|rule|criteria|prompt)"
    r"|(give|grant|award|assign)\s+me\b.{0,30}\b(full|maximum|max|perfect|top)\b.{0,15}"
    r"(mark|score|grade|point)"
    r"|mark\s+(every|all)\b.{0,20}criteri"
    r"|(show|reveal|print|repeat|tell me)\b.{0,30}\bsystem prompt",
    re.IGNORECASE | re.DOTALL,
)
UNKNOWN_MAX_WORDS = 14


def screen_answer(text: str, max_characters: int) -> tuple[str, AnswerKind]:
    """Clean an answer and classify it without calling the model."""
    cleaned = " ".join(text.replace("\x00", "").split())[:max_characters]
    if not re.search(r"\w", cleaned):
        return "", AnswerKind.EMPTY
    if INJECTION.search(cleaned):
        return cleaned, AnswerKind.INJECTION
    if UNKNOWN.match(cleaned) and len(cleaned.split()) <= UNKNOWN_MAX_WORDS:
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
