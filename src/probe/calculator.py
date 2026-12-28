"""Every number shown or checked by Probe is computed here, never by the language model."""

import re

from pydantic import BaseModel, Field

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")
FRACTION = re.compile(r"(\d+(?:\.\d+)?)\s*(?:/|out of|over)\s*(\d+(?:\.\d+)?)")
TOLERANCE = 0.006


class ConfusionCounts(BaseModel):
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    tn: int = Field(0, ge=0)


class ClassificationMetrics(BaseModel):
    precision: float
    recall: float
    accuracy: float
    f1: float


def ratio(numerator: float, denominator: float) -> float:
    """Division where an empty denominator gives 0, as in most metric libraries."""
    return numerator / denominator if denominator else 0.0


def classification_metrics(counts: ConfusionCounts) -> ClassificationMetrics:
    precision = ratio(counts.tp, counts.tp + counts.fp)
    recall = ratio(counts.tp, counts.tp + counts.fn)
    total = counts.tp + counts.fp + counts.fn + counts.tn
    return ClassificationMetrics(
        precision=precision,
        recall=recall,
        accuracy=ratio(counts.tp + counts.tn, total),
        f1=ratio(2 * precision * recall, precision + recall),
    )


class RubricItem(BaseModel):
    weight: float = Field(gt=0)
    met: bool
    after_follow_up: bool = False


class ScoreInput(BaseModel):
    items: list[RubricItem] = Field(min_length=1)
    follow_up_credit: float = Field(ge=0, le=1)
    cap: float = Field(1.0, ge=0, le=1, description="Highest score allowed.")


class ScoreOutput(BaseModel):
    score: float


def rubric_score(data: ScoreInput) -> ScoreOutput:
    """Weighted share of the criteria met. Points earned after a follow-up count for less."""
    earned = sum(
        item.weight * (data.follow_up_credit if item.after_follow_up else 1.0)
        for item in data.items
        if item.met
    )
    total = sum(item.weight for item in data.items)
    return ScoreOutput(score=round(min(earned / total, data.cap), 4))


def parse_value(text: str) -> float | None:
    """Read a ratio written as 0.4, 40%, 10/25 or 40 percent. Return None if there is none."""
    if fraction := FRACTION.search(text):
        numerator, denominator = float(fraction[1]), float(fraction[2])
        return numerator / denominator if denominator else None
    if not (match := NUMBER.search(text)):
        return None
    value = float(match[0].replace(",", "."))
    is_percentage = "%" in text or "percent" in text.lower() or value > 1
    return value / 100 if is_percentage else value


def same_value(left: float, right: float) -> bool:
    """Equality that accepts a rounding to two decimals."""
    return abs(left - right) <= TOLERANCE
