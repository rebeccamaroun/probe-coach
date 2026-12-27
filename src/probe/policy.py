"""Adaptation rules. Pure functions: the same situation always gives the same decision.

The language model never chooses the next step. Each decision carries the name of the rule that
produced it, which makes the behaviour testable and easy to read in the trace.
"""

from probe.config import Limits, PolicySettings
from probe.content import Content
from probe.profile import is_passed
from probe.schemas import (
    Action,
    AnswerKind,
    Attempt,
    ConceptStatus,
    Decision,
    LearnerProfile,
    Question,
    TopicState,
)


def after_answer(
    attempt: Attempt,
    question: Question,
    profile: LearnerProfile,
    *,
    remediations: int,
    limits: Limits,
    policy: PolicySettings,
) -> Decision:
    """Choose what follows a diagnostic or interview answer (the profile includes this answer)."""
    grade = attempt.grade
    if grade is None:
        return Decision(
            action=Action.NEXT_QUESTION,
            rule="ungraded",
            reason="The answer could not be graded, so it does not count.",
        )
    may_remediate = remediations < limits.remediations
    for concept_id in grade.misconceptions:
        seen = profile.concepts[concept_id].open
        if seen >= policy.misconception_repeats and may_remediate:
            return Decision(
                action=Action.REMEDIATE,
                rule="repeated_misconception",
                reason=f"This mistake was observed {seen} times.",
                target=concept_id,
            )
    if needs_follow_up(attempt, limits, policy):
        missing = [c for c in question.criteria if c.id in grade.missing]
        return Decision(
            action=Action.FOLLOW_UP,
            rule="incomplete_answer",
            reason="The answer has no error but misses expected points.",
            target=max(missing, key=lambda c: c.weight).id,
        )
    streak = profile.topics[attempt.topic].low_streak
    if streak >= policy.low_scores_repeats and may_remediate:
        return Decision(
            action=Action.REMEDIATE,
            rule="knowledge_gap",
            reason=f"{streak} low scores in a row on this topic.",
            target=attempt.concept,
        )
    if is_passed(attempt, policy):
        return Decision(action=Action.NEXT_QUESTION, rule="passed", reason="The answer is solid.")
    return Decision(
        action=Action.NEXT_QUESTION,
        rule="noted",
        reason="The weakness is recorded and will guide the next questions.",
    )


def needs_follow_up(attempt: Attempt, limits: Limits, policy: PolicySettings) -> bool:
    grade = attempt.grade
    return bool(
        grade
        and attempt.kind is AnswerKind.OK
        and not attempt.followed_up
        and limits.follow_ups_per_question
        and not grade.misconceptions
        and grade.score < policy.pass_score
    )


def after_exercise(
    attempt: Attempt, rounds: int, *, limits: Limits, policy: PolicySettings
) -> Decision:
    """Choose what follows an exercise: progress, explain again, or leave it for later."""
    if attempt.grade is None:
        return Decision(
            action=Action.NEXT_QUESTION,
            rule="ungraded",
            reason="The exercise could not be graded. The concept stays on the revision list.",
        )
    if is_passed(attempt, policy):
        return Decision(
            action=Action.NEXT_QUESTION, rule="recovered", reason="The exercise is solved."
        )
    if rounds < limits.remediation_rounds:
        return Decision(
            action=Action.REMEDIATE,
            rule="explain_again",
            reason="The exercise is not solved yet, another explanation is needed.",
            target=attempt.concept,
        )
    return Decision(
        action=Action.NEXT_QUESTION,
        rule="to_revise",
        reason="Enough explanations for today. The concept goes on the revision list.",
    )


def next_interview_question(
    profile: LearnerProfile, asked: list[str], content: Content, *, limits: Limits
) -> Decision:
    """Choose the next interview question, or finish."""
    done = [content.questions[q] for q in asked if content.questions[q].stage == "interview"]
    if len(done) >= limits.interview_questions:
        return Decision(
            action=Action.FINISH, rule="question_budget", reason="All planned questions were asked."
        )
    open_questions = [
        question
        for topic in content.topics
        if sum(q.topic == topic for q in done) < limits.questions_per_topic
        for question in content.interview(topic)
        if question.id not in asked
    ]
    if not open_questions:
        return Decision(
            action=Action.FINISH, rule="no_question_left", reason="No suitable question is left."
        )

    def mastery(question: Question) -> float:
        return profile.topics.get(question.topic, TopicState()).mastery

    suspected = {
        concept_id
        for concept_id, state in profile.concepts.items()
        if state.status is ConceptStatus.SUSPECTED and state.open
    }
    if to_check := [q for q in open_questions if suspected & set(q.probes)]:
        chosen = min(to_check, key=lambda q: (mastery(q), q.difficulty))
        return Decision(
            action=Action.NEXT_QUESTION,
            rule="check_suspected_mistake",
            reason="A mistake was seen once. This question shows whether it comes back.",
            target=chosen.id,
        )
    chosen = min(open_questions, key=lambda q: (mastery(q), _difficulty_gap(q, mastery(q))))
    return Decision(
        action=Action.NEXT_QUESTION,
        rule="weakest_topic",
        reason=f"{content.topics[chosen.topic]} is the least mastered topic so far.",
        target=chosen.id,
    )


def _difficulty_gap(question: Question, mastery: float) -> int:
    target = 1 if mastery < 0.4 else 2 if mastery < 0.7 else 3
    return abs(question.difficulty - target)
