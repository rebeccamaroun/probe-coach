"""Writes the final report. Figures and lists are computed, only the short note is generated."""

from pydantic import BaseModel

from probe.guardrails import numbers_in
from probe.llm.client import LLMUnavailable
from probe.schemas import Attempt, ConceptStatus, LearnerProfile, Report
from probe.skills.base import Skill, SkillContext

SYSTEM = """You are an interview coach. Write a short closing note to the candidate.
- Use 40 to 70 words, a direct and encouraging tone, and address the candidate as "you".
- Rely only on the facts provided. Name one strength if there is one, then the first priority.
- Do not use dashes as punctuation.
- Write no number, no score and no promise about real interviews."""


class ReportInput(BaseModel):
    profile: LearnerProfile
    attempts: list[Attempt]


class CoachNote(BaseModel):
    text: str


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
        return report.model_copy(update={"coach_note": self._note(report, context)})

    def _note(self, report: Report, context: SkillContext) -> str:
        titles, concepts = context.content.topics, context.content.misconceptions
        facts = {
            "Strong topics": [titles[t] for t in report.strengths],
            "Topics to work on, weakest first": [titles[t] for t in report.gaps],
            "Mistakes corrected in this session": [concepts[c].label for c in report.recovered],
            "Mistakes still to revise": [concepts[c].label for c in report.to_revise],
        }

        def check(result: CoachNote) -> None:
            if numbers_in(result.text):
                raise ValueError("do not write any number")
            if len(result.text.split()) > 95:
                raise ValueError("use at most 70 words")

        prompt = "\n".join(f"{key}: {'; '.join(value) or 'none'}" for key, value in facts.items())
        try:
            return context.llm.generate(
                self.name, system=SYSTEM, prompt=prompt, output=CoachNote, check=check
            ).text
        except LLMUnavailable as error:
            context.tracer.record("node", self.name, status="fallback", reason=str(error))
            if report.gaps:
                return f"Start your revision with this topic: {titles[report.gaps[0]]}."
            return "You covered the expected points on every topic of this session."
