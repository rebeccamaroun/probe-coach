import pytest

from probe.calculator import (
    ConfusionCounts,
    RubricItem,
    ScoreInput,
    classification_metrics,
    parse_value,
    rubric_score,
    same_value,
)


def test_metrics_of_the_fraud_question():
    metrics = classification_metrics(ConfusionCounts(tp=10, fp=15, fn=10, tn=965))
    assert (metrics.precision, metrics.recall, metrics.accuracy) == (0.4, 0.5, 0.975)
    assert metrics.f1 == pytest.approx(0.4444, abs=1e-4)


def test_no_prediction_gives_zero_instead_of_an_error():
    assert classification_metrics(ConfusionCounts(tp=0, fp=0, fn=5)).precision == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("40%", 0.4),
        ("0.4", 0.4),
        ("0,4", 0.4),
        ("10/25", 0.4),
        ("10 out of 25", 0.4),
        ("75 percent", 0.75),
        ("30/40, so 75%", 0.75),
        ("1", 1.0),
        ("0.5%", 0.005),
        ("3/0", None),
        ("a lot", None),
    ],
)
def test_parse_value(text, expected):
    assert parse_value(text) == (None if expected is None else pytest.approx(expected))


def test_rounded_values_are_accepted():
    assert same_value(0.67, 2 / 3)
    assert not same_value(0.6, 2 / 3)


def test_score_uses_weights_follow_up_credit_and_cap():
    items = [
        RubricItem(weight=2, met=True),
        RubricItem(weight=2, met=True, after_follow_up=True),
        RubricItem(weight=1, met=False),
    ]
    assert rubric_score(ScoreInput(items=items, follow_up_credit=0.75)).score == 0.7
    assert rubric_score(ScoreInput(items=items, follow_up_credit=0.75, cap=0.5)).score == 0.5
