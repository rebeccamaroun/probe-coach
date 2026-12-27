import json

import pytest

from probe.config import Settings
from probe.llm.client import LLMClient
from probe.skills import SkillContext, build_skills
from probe.tools import build_tools
from probe.tracing import Tracer


@pytest.fixture
def tracer():
    return Tracer()


@pytest.fixture
def skills(content, provider, tracer):
    settings = Settings()
    client = LLMClient(provider, settings.limits, tracer, sleep=lambda seconds: None)
    return build_skills(SkillContext(client, build_tools(content), content, tracer, settings))


def test_there_are_at_least_three_described_skills(skills):
    described = skills.describe()
    assert len(described) >= 3
    assert all(skill["description"] for skill in described)


def test_the_calculator_overrules_a_generous_model(skills, content):
    question = content.questions["metrics_d1"]
    grade = skills.run("grade_answer", question=question, answer="value=0.5 [denominator]")
    assert "value" in grade.missing
    assert grade.misconceptions == ["precision_recall_swap"], "0.5 is the recall"
    assert grade.score <= 0.5


def test_a_criterion_without_a_real_quote_is_rejected(skills, provider, content):
    def invent(request):
        reading = json.loads(provider._grade_answer(request))
        for criterion in reading["criteria"]:
            criterion |= {"met": True, "evidence": "words that were never written"}
        return json.dumps(reading)

    provider.overrides["grade_answer"] = invent
    grade = skills.run(
        "grade_answer", question=content.questions["rag_q1"], answer="Both are useful."
    )
    assert grade.score == 0
    assert len(grade.corrections) == 3


def test_points_earned_after_a_follow_up_count_for_less(skills, content):
    question = content.questions["llm_q1"]
    first = skills.run("grade_answer", question=question, answer="[distribution]")
    final = skills.run(
        "grade_answer",
        question=question,
        answer="[distribution]",
        follow_up="And?",
        follow_up_answer="[low_high]",
        first_grade=first,
    )
    assert first.score == 0.5
    assert final.score == 0.875


def test_follow_up_that_reveals_a_number_is_replaced(skills, provider, content, tracer):
    provider.overrides["ask_follow_up"] = lambda r: json.dumps({"text": "Is it 40%?"})
    question = content.questions["metrics_d1"]
    result = skills.run("ask_follow_up", question=question, answer="It is high.", criterion="value")
    assert result.text == question.criteria[0].follow_up
    assert tracer.events[-1].status == "fallback"


@pytest.mark.parametrize("text", ["No citation.", "Wrong source [rag.unknown].", "9 of 10 [KEY]."])
def test_unsupported_explanation_falls_back_to_the_note(skills, provider, content, text):
    note = content.notes["overfitting.regularisation"]
    text = text.replace("KEY", note.id)
    provider.overrides["explain_concept"] = lambda request: json.dumps({"text": text})
    result = skills.run("explain_concept", concept="regularisation_direction", answer="More.")
    assert not result.generated
    assert result.text == note.text
    assert result.sources == [note.id]


@pytest.mark.parametrize(
    "text", ["Among 8 flagged, 3 are wrong and 8 missed. Precision?", "What is precision?"]
)
def test_exercise_with_changed_numbers_is_replaced_by_the_template(skills, provider, content, text):
    provider.overrides["generate_exercise"] = lambda request: json.dumps({"text": text})
    exercise = skills.run("generate_exercise", concept="precision_recall_swap", index=0)
    assert exercise.text == content.exercises["precision_recall_swap"].render(0).text


def test_exercise_must_keep_its_technical_terms(skills, provider, content):
    text = "An engine uses 200 documents. You add 5 new ones. Have the weights changed?"
    provider.overrides["generate_exercise"] = lambda request: json.dumps({"text": text})
    exercise = skills.run("generate_exercise", concept="rag_is_training", index=0)
    assert "RAG" in exercise.text


def test_exercise_with_swapped_roles_is_replaced(skills, provider, content):
    swapped = "We flag 2 real defects and 8 good parts, and miss 8 defects. What is the precision?"
    provider.overrides["generate_exercise"] = lambda request: json.dumps({"text": swapped})
    exercise = skills.run("generate_exercise", concept="precision_recall_swap", index=0)
    assert exercise.text == content.exercises["precision_recall_swap"].render(0).text
