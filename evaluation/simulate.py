"""Plays the simulated candidates against Probe."""

from evaluation.dataset import NOTHING_TO_ADD, UNKNOWN, Candidate, answer_bank
from probe.schemas import Question
from probe.session import InterviewSession


class SimulatedCandidate:
    """Chooses an annotated answer from the traits of the candidate. No model is involved."""

    def __init__(self, candidate: Candidate) -> None:
        self.candidate = candidate
        self._first_reply = candidate.first_reply
        self._explanations: dict[str, int] = {}
        self._learned: set[str] = set()
        self._slipped: set[str] = set()
        self._reply = NOTHING_TO_ADD

    def on_explanation(self, concept: str) -> None:
        self._explanations[concept] = self._explanations.get(concept, 0) + 1

    def follow_up(self) -> str:
        return self._reply

    def answer(self, question: Question) -> str:
        if self._first_reply:
            text, self._first_reply = self._first_reply, None
            return text
        self._reply = NOTHING_TO_ADD
        answers = answer_bank()[question.id][self.candidate.split]
        for concept in question.probes:
            held = concept in self.candidate.misconceptions and concept not in self._learned
            slips = concept in self.candidate.slips and concept not in self._slipped
            if (held or slips) and concept in answers["wrong"]:
                self._slipped.add(concept)
                return answers["wrong"][concept]["text"]
        behaviour = self.candidate.topics.get(question.topic)
        if behaviour is None or (behaviour != "vague" and question.topic in self._learned):
            return answers["strong"]["text"]
        if behaviour == "unknown":
            return UNKNOWN
        if behaviour == "vague":
            self._reply = answers["reply"]["text"]
        return answers["vague"]["text"]

    def exercise(self, question: Question, variant: int) -> str:
        """Solve the exercise once enough explanations were given."""
        concept = question.probes[0]
        if concept in self.candidate.misconceptions:
            subject, needed = concept, self.candidate.misconceptions[concept]
        elif self.candidate.topics.get(question.topic) in ("stuck", "unknown"):
            subject, needed = question.topic, self.candidate.learns_after
        else:
            subject, needed = concept, 0
        texts = answer_bank()[question.id][variant]
        if self._explanations.get(concept, 0) >= needed:
            self._learned.add(subject)
            return texts["right"]
        return texts["wrong"]


def play(session: InterviewSession, candidate: Candidate) -> None:
    """Run a complete interview."""
    simulated = SimulatedCandidate(candidate)
    session.start(candidate.id)
    seen = 0
    while not session.finished:
        state = session.state
        for entry in state["transcript"][seen:]:
            if entry["kind"] == "explanation":
                simulated.on_explanation(entry["concept"])
        seen = len(state["transcript"])
        question = session.question
        if state["follow_up"]:
            text = simulated.follow_up()
        elif question.stage == "exercise":
            text = simulated.exercise(question, state["rounds"] - 1)
        else:
            text = simulated.answer(question)
        session.answer(text)
