"""Learner profile: how it changes after each answer, and how it is stored between sessions."""

import sqlite3
from contextlib import closing
from pathlib import Path

from probe.config import PolicySettings
from probe.schemas import Attempt, ConceptState, ConceptStatus, LearnerProfile, TopicState


def is_passed(attempt: Attempt, policy: PolicySettings) -> bool:
    grade = attempt.grade
    return bool(grade and not grade.misconceptions and grade.score >= policy.pass_score)


def record_attempt(
    profile: LearnerProfile, attempt: Attempt, policy: PolicySettings
) -> LearnerProfile:
    """Return the profile updated with a graded answer. An ungraded answer changes nothing."""
    if attempt.grade is None:
        return profile
    updated = profile.model_copy(deep=True)
    topic = updated.topics.setdefault(attempt.topic, TopicState())
    is_exercise = attempt.stage == "exercise"
    rate = policy.learning_rate / 2 if is_exercise else policy.learning_rate
    topic.mastery = round(topic.mastery + rate * (attempt.grade.score - topic.mastery), 4)
    if is_exercise:
        return updated
    topic.scores.append(attempt.grade.score)
    is_low = attempt.grade.score < policy.low_score
    topic.low_streak = topic.low_streak + 1 if is_low else 0
    for concept_id in attempt.grade.misconceptions:
        concept = updated.concepts.setdefault(concept_id, ConceptState())
        concept.seen += 1
        concept.open += 1
        concept.status = ConceptStatus.SUSPECTED
    if is_passed(attempt, policy):
        for concept_id in attempt.probes:
            _clear_slip(updated, concept_id)
    return updated


def _clear_slip(profile: LearnerProfile, concept_id: str) -> None:
    """A mistake that does not come back when it is tested was only a slip."""
    concept = profile.concepts.get(concept_id)
    if concept and concept.status is ConceptStatus.SUSPECTED:
        concept.status = ConceptStatus.CLEARED
        concept.open = 0


def start_remediation(profile: LearnerProfile, topic: str, concept_id: str) -> LearnerProfile:
    """Count an explanation and close the errors that triggered it."""
    updated = profile.model_copy(deep=True)
    concept = updated.concepts.setdefault(concept_id, ConceptState())
    concept.remediations += 1
    concept.open = 0
    updated.topics.setdefault(topic, TopicState()).low_streak = 0
    return updated


def close_remediation(profile: LearnerProfile, concept_id: str, passed: bool) -> LearnerProfile:
    updated = profile.model_copy(deep=True)
    status = ConceptStatus.RECOVERED if passed else ConceptStatus.TO_REVISE
    updated.concepts[concept_id].status = status
    return updated


class ProfileStore:
    """Profiles in a local SQLite file. A learner is identified by a pseudonym."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS profiles (learner TEXT PRIMARY KEY, data TEXT)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def load(self, learner: str) -> LearnerProfile:
        with closing(self._connect()) as db:
            query = "SELECT data FROM profiles WHERE learner = ?"
            row = db.execute(query, (learner,)).fetchone()
        if row:
            return LearnerProfile.model_validate_json(row[0])
        return LearnerProfile(learner=learner)

    def save(self, profile: LearnerProfile) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO profiles VALUES (?, ?)",
                (profile.learner, profile.model_dump_json()),
            )

    def delete(self, learner: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM profiles WHERE learner = ?", (learner,))
