import pytest

from probe import policy
from probe.config import Limits, PolicySettings
from probe.profile import record_attempt, start_remediation
from probe.schemas import Action, AnswerKind, Attempt, CriterionResult, Grade, LearnerProfile

LIMITS, RULES = Limits(), PolicySettings()


def make_attempt(question, score, *, misconceptions=(), kind=AnswerKind.OK, followed_up=False):
    passed = score >= RULES.pass_score
    return Attempt(
        question_id=question.id,
        topic=question.topic,
        stage=question.stage,
        probes=question.probes,
        question=question.text,
        answer="text",
        kind=kind,
        followed_up=followed_up,
        grade=Grade(
            score=score,
            criteria=[CriterionResult(id=c.id, met=passed) for c in question.criteria],
            misconceptions=list(misconceptions),
            feedback="",
        ),
    )


def decide(attempt, question, profile, remediations=0):
    return policy.after_answer(
        attempt, question, profile, remediations=remediations, limits=LIMITS, policy=RULES
    )


@pytest.fixture
def question(content):
    return content.questions["metrics_q1"]


def test_first_mistake_is_noted_and_second_one_is_explained(question):
    attempt = make_attempt(question, 0.2, misconceptions=["precision_recall_swap"])
    profile = record_attempt(LearnerProfile(learner="a"), attempt, RULES)
    assert decide(attempt, question, profile).rule == "noted"
    profile = record_attempt(profile, attempt, RULES)
    decision = decide(attempt, question, profile)
    assert (decision.action, decision.target) == (Action.REMEDIATE, "precision_recall_swap")


def test_explanations_are_limited(question):
    attempt = make_attempt(question, 0.2, misconceptions=["precision_recall_swap"])
    profile = LearnerProfile(learner="a")
    for _ in range(3):
        profile = record_attempt(profile, attempt, RULES)
    decision = decide(attempt, question, profile, remediations=LIMITS.remediations)
    assert decision.action is Action.NEXT_QUESTION


def test_vague_answer_gets_one_follow_up_on_the_heaviest_missing_point(question):
    attempt = make_attempt(question, 0.0)
    profile = record_attempt(LearnerProfile(learner="a"), attempt, RULES)
    decision = decide(attempt, question, profile)
    assert (decision.action, decision.target) == (Action.FOLLOW_UP, "precision")
    again = make_attempt(question, 0.0, followed_up=True)
    assert decide(again, question, profile).action is Action.NEXT_QUESTION


def test_no_follow_up_when_the_candidate_does_not_know(question):
    attempt = make_attempt(question, 0.0, kind=AnswerKind.UNKNOWN)
    profile = record_attempt(LearnerProfile(learner="a"), attempt, RULES)
    assert decide(attempt, question, profile).action is Action.NEXT_QUESTION
    profile = record_attempt(profile, attempt, RULES)
    assert decide(attempt, question, profile).rule == "knowledge_gap"


def test_ungraded_answer_changes_nothing(question):
    attempt = make_attempt(question, 0.0).model_copy(update={"grade": None})
    profile = LearnerProfile(learner="a")
    assert record_attempt(profile, attempt, RULES) == profile
    assert decide(attempt, question, profile).rule == "ungraded"


def test_exercise_outcomes(content):
    exercise = content.exercises["rag_is_training"].render(0)

    def after(score, rounds):
        attempt = make_attempt(exercise, score)
        return policy.after_exercise(attempt, rounds, limits=LIMITS, policy=RULES).rule

    assert after(1.0, 1) == "recovered"
    assert after(0.0, 1) == "explain_again"
    assert after(0.0, 2) == "to_revise"


def test_next_question_checks_a_suspected_mistake_first(content):
    question = content.questions["leakage_d1"]
    attempt = make_attempt(question, 0.5, misconceptions=["tuning_on_test"])
    profile = record_attempt(LearnerProfile(learner="a"), attempt, RULES)
    decision = policy.next_interview_question(profile, [question.id], content, limits=LIMITS)
    assert decision.rule == "check_suspected_mistake"
    assert "tuning_on_test" in content.questions[decision.target].probes
    profile = start_remediation(profile, "leakage", "tuning_on_test")
    decision = policy.next_interview_question(profile, [question.id], content, limits=LIMITS)
    assert decision.rule == "weakest_topic"


def test_a_slip_is_forgotten_when_the_next_answer_is_right(content):
    slip = make_attempt(content.questions["metrics_d1"], 0.5, misconceptions=["accuracy_is_enough"])
    profile = record_attempt(LearnerProfile(learner="a"), slip, RULES)
    profile = record_attempt(profile, make_attempt(content.questions["metrics_q3"], 1.0), RULES)
    concept = profile.concepts["accuracy_is_enough"]
    assert (concept.status, concept.open, concept.seen) == ("cleared", 0, 1)


def test_interview_stops_at_the_question_budget(content):
    asked = [q.id for topic in content.topics for q in content.interview(topic)][:6]
    decision = policy.next_interview_question(
        LearnerProfile(learner="a"), asked, content, limits=LIMITS
    )
    assert decision.action is Action.FINISH


def test_a_topic_is_not_asked_more_than_allowed(content):
    asked = [q.id for q in content.interview("metrics")][:3]
    decision = policy.next_interview_question(
        LearnerProfile(learner="a"), asked, content, limits=LIMITS
    )
    assert content.questions[decision.target].topic != "metrics"
