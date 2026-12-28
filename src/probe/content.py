"""Loads the teaching content and checks that every cross-reference is valid."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from probe.config import DATA_DIR
from probe.schemas import ExerciseTemplate, Misconception, NoteSection, Question

SECTION_HEADER = re.compile(r"^## (?P<id>[\w.]+) \| (?P<title>.+)$", re.MULTILINE)


class ContentError(ValueError):
    """The teaching content is inconsistent."""


def _read_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text("utf-8"))


class Content:
    """Read-only access to questions, exercises, misconceptions and course notes."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.topics: dict[str, str] = {}
        self.questions: dict[str, Question] = {}
        self.exercises: dict[str, ExerciseTemplate] = {}
        self.notes: dict[str, NoteSection] = {}
        misconceptions = _read_yaml(data_dir / "misconceptions.yaml")
        self.misconceptions = {item["id"]: Misconception(**item) for item in misconceptions}
        files = [_read_yaml(path) for path in (data_dir / "questions").glob("*.yaml")]
        for raw in sorted(files, key=lambda raw: raw["order"]):
            self._load_questions(raw)
        for path in sorted((data_dir / "notes").glob("*.md")):
            self._load_notes(path)
        self._check()

    def _load_questions(self, raw: dict[str, Any]) -> None:
        topic = raw["topic"]
        self.topics[topic] = raw["title"]
        for item in raw["questions"]:
            self.questions[item["id"]] = Question(topic=topic, **item)
        for item in raw["exercises"]:
            exercise = ExerciseTemplate(topic=topic, **item)
            self.exercises[exercise.misconception] = exercise

    def _load_notes(self, path: Path) -> None:
        text = path.read_text("utf-8")
        headers = list(SECTION_HEADER.finditer(text))
        ends = [header.start() for header in headers[1:]] + [len(text)]
        for header, end in zip(headers, ends, strict=True):
            self.notes[header["id"]] = NoteSection(
                id=header["id"],
                topic=path.stem,
                title=header["title"],
                text=text[header.end() : end].strip(),
            )

    def _check(self) -> None:
        for misconception in self.misconceptions.values():
            if misconception.note not in self.notes:
                raise ContentError(f"{misconception.id}: unknown note {misconception.note}")
            if misconception.id not in self.exercises:
                raise ContentError(f"{misconception.id}: no exercise")
        rendered = [exercise.render(0) for exercise in self.exercises.values()]
        for question in [*self.questions.values(), *rendered]:
            unknown = set(question.probes) - set(self.misconceptions)
            if unknown:
                raise ContentError(f"{question.id}: unknown misconceptions {unknown}")
            ids = {criterion.id for criterion in question.criteria}
            if question.numeric and question.numeric.criterion not in ids:
                raise ContentError(f"{question.id}: unknown numeric criterion")
        for topic in self.topics:
            if len(self.diagnostic(topic)) != 1:
                raise ContentError(f"{topic}: exactly one diagnostic question is expected")

    def diagnostic(self, topic: str) -> list[Question]:
        return [q for q in self.questions.values() if q.topic == topic and q.stage == "diagnostic"]

    def interview(self, topic: str) -> list[Question]:
        return [q for q in self.questions.values() if q.topic == topic and q.stage == "interview"]


@lru_cache(maxsize=1)
def load_content() -> Content:
    return Content()
