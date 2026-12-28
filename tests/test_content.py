import pytest

from evaluation.dataset import (
    annotated_answers,
    answer_bank,
    load_candidates,
    partial_answers,
)
from probe.calculator import ConfusionCounts, classification_metrics, same_value


def test_five_topics_with_enough_questions(content):
    assert list(content.topics) == ["metrics", "overfitting", "leakage", "rag", "llm"]
    for topic in content.topics:
        assert len(content.interview(topic)) == 4


def test_each_misconception_can_be_observed_twice(content):
    for concept in content.misconceptions:
        assert sum(concept in q.probes for q in content.questions.values()) >= 3


def test_numeric_traps_differ_from_the_expected_value(content):
    exercises = [e.render(i) for e in content.exercises.values() for i in range(2)]
    numeric = [q for q in [*content.questions.values(), *exercises] if q.numeric]
    assert len(numeric) == 4
    for question in numeric:
        metrics = classification_metrics(ConfusionCounts(**question.numeric.inputs))
        for trap in question.numeric.traps:
            right = getattr(metrics, question.numeric.field)
            assert not same_value(right, getattr(metrics, trap))


@pytest.mark.parametrize("split", ["dev", "test"])
def test_annotations_match_the_rubrics(content, split):
    items = annotated_answers(content, split)
    assert len(items) == 125
    for item in items:
        assert item.met <= {c.id for c in item.question.criteria}
        assert item.misconceptions <= set(item.question.probes)


def test_dev_and_test_answers_are_different():
    for question_id, answers in answer_bank().items():
        if isinstance(answers, dict):
            for kind in ("strong", "vague", "reply"):
                assert answers["dev"][kind]["text"] != answers["test"][kind]["text"], question_id


def test_candidates_are_consistent(content):
    candidates = load_candidates()
    assert [sum(c.split == s for c in candidates) for s in ("dev", "test")] == [8, 16]
    for candidate in candidates:
        assert set(candidate.misconceptions) | set(candidate.slips) <= set(content.misconceptions)
        assert set(candidate.topics) | candidate.expected.weak <= set(content.topics)
        assert candidate.expected.recovered <= candidate.expected.remediate


def test_partial_answers_are_really_partial(content):
    items = partial_answers(content)
    assert {item.question.id for item in items} == set(content.questions)
    for item in items:
        assert item.met < {criterion.id for criterion in item.question.criteria}
        assert item.met
