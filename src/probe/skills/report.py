"""Writes the final report. Everything in it comes from the grades, so no model is needed."""

from pydantic import BaseModel

from probe.content import Content
from probe.schemas import Attempt, ConceptStatus, LearnerProfile, Report
from probe.skills.base import Skill, SkillContext


class ReportInput(BaseModel):
    profile: LearnerProfile
    attempts: list[Attempt]


class WriteReport(Skill[ReportInput, Report]):
    name = "write_report"
    description = "Summarise the session: strengths, gaps and what to revise."
    input_model = ReportInput
    output_model = Report

    def run(self, data: ReportInput, context: SkillContext) -> Report:
        content, policy = context.content, context.settings.policy
        session_scores: dict[str, list[float]] = {}
        session_concepts: set[str] = set()
        for attempt in data.attempts:
            if attempt.grade:
                if attempt.stage != "exercise":
                    session_scores.setdefault(attempt.topic, []).append(attempt.grade.score)
                session_concepts.update(attempt.grade.misconceptions)
                if attempt.stage == "exercise":
                    session_concepts.add(attempt.concept)
        topics = {t: round(sum(s) / len(s), 2) for t, s in session_scores.items()}
        by_status = {
            status: [
                c
                for c, state in data.profile.concepts.items()
                if state.status is status and c in session_concepts
            ]
            for status in ConceptStatus
        }
        to_revise = by_status[ConceptStatus.TO_REVISE] + by_status[ConceptStatus.SUSPECTED]
        gaps = sorted((t for t in topics if topics[t] < policy.pass_score), key=topics.get)
        reading = [content.misconceptions[c].note for c in to_revise]
        for topic in gaps:
            if not any(note.startswith(f"{topic}.") for note in reading):
                reading.append(next(n.id for n in content.notes.values() if n.topic == topic))
        report = Report(
            learner=data.profile.learner,
            overall=round(sum(topics.values()) / len(topics), 2) if topics else 0,
            topics=topics,
            strengths=[t for t in topics if topics[t] >= policy.pass_score],
            gaps=gaps,
            recovered=by_status[ConceptStatus.RECOVERED],
            to_revise=to_revise,
            reading=reading,
            ungraded=sum(a.grade is None for a in data.attempts),
            coach_note="",
        )
        note = coach_note(report, data.attempts, content)
        return report.model_copy(update={"coach_note": note})


def coach_note(report: Report, attempts: list[Attempt], content: Content) -> str:
    """Say what was corrected, then name the one answer to work on first."""
    if not report.topics:
        return "No answer could be graded, so there is no result for this interview."
    parts = []
    if report.recovered:
        labels = [content.misconceptions[concept].label for concept in report.recovered]
        corrected = " and ".join(label[0].lower() + label[1:] for label in labels)
        parts.append(f"You corrected this during the interview: {corrected}.")
    graded = [a for a in attempts if a.grade and a.stage != "exercise"]
    weakest = min(graded, key=lambda attempt: attempt.grade.score)
    if weakest.grade.score == 1:
        parts.append("You covered every expected point on the questions asked.")
    else:
        parts.append(
            f"Your lowest score was {weakest.grade.score:.0%}, on this question: "
            f"\u201c{weakest.question}\u201d"
        )
        first = "Read the notes below, then answer" if report.reading else "Answer"
        parts.append(f"{first} it again out loud.")
    return " ".join(parts)
