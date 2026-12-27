"""Keyword search (BM25) over the course notes."""

import re

from pydantic import BaseModel, Field
from rank_bm25 import BM25Plus

from probe.content import Content

STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "which",
        "with",
        "you",
        "your",
        "do",
        "does",
        "i",
        "we",
        "they",
        "them",
        "their",
        "not",
        "no",
        "can",
        "will",
        "would",
        "should",
    ]
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word.rstrip("s") or word for word in words if word not in STOP_WORDS]


class SearchInput(BaseModel):
    query: str = Field(min_length=3)
    topic: str | None = None
    limit: int = Field(2, ge=1, le=5)


class SearchHit(BaseModel):
    id: str
    title: str
    text: str
    score: float


class SearchOutput(BaseModel):
    hits: list[SearchHit]


class NoteSearch:
    def __init__(self, content: Content) -> None:
        self._sections = list(content.notes.values())
        self._index = BM25Plus([tokenize(f"{s.title} {s.text}") for s in self._sections])

    def __call__(self, request: SearchInput) -> SearchOutput:
        scores = self._index.get_scores(tokenize(request.query))
        ranked = sorted(zip(self._sections, scores, strict=True), key=lambda pair: -pair[1])
        hits = [
            SearchHit(id=s.id, title=s.title, text=s.text, score=round(float(score), 3))
            for s, score in ranked
            if request.topic in (None, s.topic)
        ]
        return SearchOutput(hits=hits[: request.limit])
