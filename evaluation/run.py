"""Runs the evaluation and writes raw outputs, traces and metrics.

python -m evaluation.run                     # replay the recorded answers (no key needed)
python -m evaluation.run --live              # call the model for the answers not recorded yet
python -m evaluation.run --live --split dev  # development examples only
"""

import argparse
import json
import random
import statistics
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from evaluation.baselines import (
    fixed_sequence,
    grade_simply,
    grade_with_rubric_prompt,
    run_fixed_list,
)
from evaluation.dataset import (
    AnnotatedAnswer,
    Candidate,
    annotated_answers,
    load_candidates,
    partial_answers,
)
from evaluation.metrics import bootstrap_interval, cohen_kappa, precision_recall_f1, rate
from evaluation.simulate import play
from probe.calculator import RubricItem, ScoreInput, rubric_score
from probe.config import RECORDINGS_DIR, Settings, load_settings
from probe.content import Content, load_content
from probe.llm.base import Completion, LLMRequest, Provider, ProviderError
from probe.llm.client import REPAIR_MARKER, LLMClient
from probe.llm.factory import build_provider
from probe.llm.recordings import RecordingProvider, Recordings, ReplayProvider
from probe.retrieval import NoteSearch, SearchInput
from probe.session import InterviewSession
from probe.skills import SkillContext, build_skills
from probe.tools import build_tools
from probe.tracing import Tracer

RESULTS = Path(__file__).parent / "results"
FAILURE_RATES = (0.1, 0.3, 0.6, 1.0)
WORKERS = 6
# The free tier allows 500 calls a day for each model. Development used up the quota of the first,
# so the test examples were run with a model that had no part in the adjustments.
# "results/test" keeps the run made with the frozen prompts and rules. The runs made with the
# current code, after the corrections that followed, go to another folder.
FOLDERS = {"dev": "dev", "test": "test_final"}
MODELS = {"dev": "gemini-3.5-flash-lite", "test": "gemini-3.1-flash-lite"}


class PatientProvider:
    """Respects the free quota, so that rate limits do not distort the results.

    Calls start at regular intervals but may overlap, because one slow answer should not block the
    others.
    """

    def __init__(self, inner: Provider, *, tries: int = 60, seconds_between_calls: float = 4.2):
        self.model = inner.model
        self._inner = inner
        self._tries = tries
        self._interval = seconds_between_calls
        self._lock = threading.Lock()
        self._next_start = 0.0

    def _wait_turn(self) -> None:
        with self._lock:
            start = max(self._next_start, time.monotonic())
            self._next_start = start + self._interval
        time.sleep(max(0.0, start - time.monotonic()))

    def complete(self, request: LLMRequest) -> Completion:
        for attempt in range(1, self._tries + 1):
            self._wait_turn()
            try:
                return self._inner.complete(request)
            except ProviderError as error:
                if not error.retryable:
                    raise
                delay = min(error.retry_after * attempt, 60)
                print(f"Waiting {delay:.0f} s: {error}", flush=True)
                time.sleep(delay)
        raise ProviderError("The model is still unavailable.", retryable=False)


def in_parallel[T, R](function: Callable[[T], R], items: Iterable[T]) -> list[R]:
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(function, items))


# Grading ----------------------------------------------------------------------------------------


def expected_score(item: AnnotatedAnswer, settings: Settings) -> float:
    """Score that the annotations give with the scoring rule of Probe (no follow-up discount)."""
    items = [RubricItem(weight=c.weight, met=c.id in item.met) for c in item.question.criteria]
    cap = settings.policy.misconception_cap if item.misconceptions else 1.0
    return rubric_score(ScoreInput(items=items, follow_up_credit=1.0, cap=cap)).score


def grade_answers(
    items: list[AnnotatedAnswer], context: SkillContext, *, compare: bool
) -> list[dict[str, Any]]:
    """Grade each annotated answer, and also with the two single prompts when `compare` is set."""
    skills = build_skills(context)
    threshold = context.settings.policy.pass_score

    def grade_one(item: AnnotatedAnswer) -> dict[str, Any]:
        grade = skills.run(
            "grade_answer",
            question=item.question,
            answer=item.text,
            follow_up=item.follow_up,
            follow_up_answer=item.reply,
        )
        expected = expected_score(item, context.settings)
        return {
            "question": item.question.id,
            "topic": item.question.topic,
            "kind": item.kind,
            "answer": f"{item.text} {item.reply or ''}".strip(),
            "expected_met": sorted(item.met),
            "found_met": sorted(c.id for c in grade.criteria if c.met),
            "criteria": [c.id for c in item.question.criteria],
            "expected_misconceptions": sorted(item.misconceptions),
            "found_misconceptions": grade.misconceptions,
            "expected_score": expected,
            "score": grade.score,
            "simple_score": grade_simply(item, context.llm) if compare else None,
            "rubric_score": grade_with_rubric_prompt(item, context.llm) if compare else None,
            "expected_pass": expected >= threshold,
            "pass": grade.score >= threshold,
            "corrections": grade.corrections,
        }

    return in_parallel(grade_one, items)


def summarise_grading(rows: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    pairs = [
        (criterion in row["expected_met"], criterion in row["found_met"])
        for row in rows
        for criterion in row["criteria"]
    ]
    sets = [(set(r["expected_misconceptions"]), set(r["found_misconceptions"])) for r in rows]
    agreement = [
        [(c in r["expected_met"]) == (c in r["found_met"]) for c in r["criteria"]] for r in rows
    ]
    threshold = settings.policy.pass_score

    def share(sample: Any) -> float:
        flat = [value for answer in sample for value in answer]
        return sum(flat) / len(flat)

    def verdicts(is_pass: Any) -> dict[str, Any]:
        good = [r for r in rows if r["expected_pass"]]
        bad = [r for r in rows if not r["expected_pass"]]
        wrong = [r for r in bad if r["expected_misconceptions"]]
        return {
            "correct_verdicts": rate(
                sum(is_pass(r) == r["expected_pass"] for r in rows), len(rows)
            ),
            "insufficient_answers_accepted": rate(sum(map(is_pass, bad)), len(bad)),
            "wrong_answers_accepted": rate(sum(map(is_pass, wrong)), len(wrong)),
            "good_answers_rejected": rate(sum(not is_pass(r) for r in good), len(good)),
        }

    return {
        "answers": len(rows),
        "criterion_agreement": rate(sum(a == b for a, b in pairs), len(pairs))
        | {"ci95": bootstrap_interval(agreement, share), "kappa": cohen_kappa(pairs)},
        "misconceptions": precision_recall_f1(sets),
        "score_mean_absolute_error": round(
            statistics.mean(abs(r["score"] - r["expected_score"]) for r in rows), 4
        ),
        "quotes_rejected": sum(len(r["corrections"]) for r in rows),
        "probe": verdicts(lambda r: r["pass"]),
    } | {
        system: verdicts(lambda r, key=key: r[key] >= threshold)
        for system, key in (("simple_prompt", "simple_score"), ("rubric_prompt", "rubric_score"))
        if all(r[key] is not None for r in rows)
    }


# Simulated interviews ---------------------------------------------------------------------------


def run_candidate(
    candidate: Candidate, settings: Settings, provider: Provider, content: Content, directory: Path
) -> dict[str, Any]:
    trace_file = directory / "traces" / f"{candidate.id}.jsonl"
    trace_file.unlink(missing_ok=True)
    session = InterviewSession(settings, provider, session_id=candidate.id, content=content)
    session.tracer.path = trace_file
    play(session, candidate)
    transcript, attempts = session.transcript, session.state["attempts"]
    explained = dict.fromkeys(e["concept"] for e in transcript if e["kind"] == "explanation")
    events = session.tracer.events
    calls = [e for e in events if e.kind == "llm"]
    return {
        "id": candidate.id,
        "split": candidate.split,
        "summary": candidate.summary,
        "expected": {key: sorted(ids) for key, ids in candidate.expected.model_dump().items()},
        "questions": [a["question_id"] for a in attempts if a["stage"] != "exercise"],
        "scores": {a["question_id"]: a["grade"] and a["grade"]["score"] for a in attempts},
        "observed": [m for a in attempts if a["grade"] for m in a["grade"]["misconceptions"]],
        "explained": list(explained),
        "follow_ups": sum(e["kind"] == "follow_up" for e in transcript),
        "report": session.report.model_dump(mode="json"),
        "transcript": transcript,
        "llm_calls": len(calls),
        "llm_errors": Counter(e.detail["cause"] for e in calls if e.status == "error"),
        "input_tokens": sum(e.detail.get("input_tokens", 0) for e in calls),
        "output_tokens": sum(e.detail.get("output_tokens", 0) for e in calls),
        "fallbacks": sum(e.status == "fallback" for e in events),
        "ungraded": session.report.ungraded,
    }


def match_explanations(candidate: Candidate, explained: list[str], content: Content) -> set[str]:
    """Name each explanation like the annotation: a misconception, or a topic for a gap."""
    return {
        topic if (topic := content.misconceptions[concept].topic) in candidate.topics else concept
        for concept in explained
    }


def summarise_interviews(
    rows: list[dict[str, Any]],
    fixed: dict[str, list[tuple[str, Any]]],
    settings: Settings,
    content: Content,
) -> dict[str, Any]:
    candidates = {c.id: c for c in load_candidates()}
    held = [(r, m) for r in rows for m in candidates[r["id"]].misconceptions]
    threshold = settings.policy.pass_score
    remediation, recovery, probe_gaps, fixed_gaps = [], [], [], []
    exact = 0
    on_weak = {"probe": [0, 0], "fixed": [0, 0]}
    confirmed = {"probe": 0, "fixed": 0}
    for row in rows:
        candidate = candidates[row["id"]]
        expected, weak = candidate.expected, candidate.expected.weak
        explained = match_explanations(candidate, row["explained"], content)
        remediation.append((expected.remediate, explained))
        exact += explained == expected.remediate
        recovered = match_explanations(candidate, row["report"]["recovered"], content)
        recovery.append((expected.recovered, recovered & explained))
        probe_gaps.append((weak, set(row["report"]["gaps"])))
        by_topic: dict[str, list[float]] = {}
        for question_id, grade in fixed[row["id"]]:
            by_topic.setdefault(content.questions[question_id].topic, []).append(grade.score)
        fixed_gaps.append(
            (weak, {t for t, s in by_topic.items() if statistics.mean(s) < threshold})
        )
        if weak:
            asked = {"probe": row["questions"], "fixed": [q for q, _ in fixed[row["id"]]]}
            for system, ids in asked.items():
                interview = [q for q in ids if content.questions[q].stage == "interview"]
                on_weak[system][0] += sum(content.questions[q].topic in weak for q in interview)
                on_weak[system][1] += len(interview)
    for row, concept in held:
        confirmed["probe"] += row["observed"].count(concept) >= 2
        seen = [m for _, grade in fixed[row["id"]] for m in grade.misconceptions]
        confirmed["fixed"] += seen.count(concept) >= 2
    return {
        "candidates": len(rows),
        "adaptation_exact_match": rate(exact, len(rows)),
        "explanations": precision_recall_f1(remediation)
        | {"f1_ci95": bootstrap_interval(remediation, lambda s: precision_recall_f1(s)["f1"])},
        "recovered_status": precision_recall_f1(recovery),
        "weak_topics": {
            "probe": precision_recall_f1(probe_gaps),
            "fixed_list": precision_recall_f1(fixed_gaps),
        },
        "interview_questions_on_weak_topics": {
            "probe": rate(*on_weak["probe"]),
            "fixed_list": rate(*on_weak["fixed"]),
        },
        "misconceptions_confirmed_twice": {
            "probe": rate(confirmed["probe"], len(held)),
            "fixed_list": rate(confirmed["fixed"], len(held)),
        },
        "follow_ups_total": sum(r["follow_ups"] for r in rows),
        "llm_calls_mean": round(statistics.mean(r["llm_calls"] for r in rows), 1),
        "llm_calls_max": max(r["llm_calls"] for r in rows),
        "input_tokens_mean": round(statistics.mean(r["input_tokens"] for r in rows)),
        "output_tokens_mean": round(statistics.mean(r["output_tokens"] for r in rows)),
        "invalid_outputs_repaired": sum(r["llm_errors"].get("invalid_output", 0) for r in rows),
        "fallbacks": sum(r["fallbacks"] for r in rows),
        "ungraded_answers": sum(r["ungraded"] for r in rows),
    }


# Failures and retrieval -------------------------------------------------------------------------


class UnreliableProvider:
    """Adds network errors and malformed outputs to a provider, in a reproducible way."""

    def __init__(self, inner: Provider, failure_rate: float, seed: str) -> None:
        self.model = inner.model
        self._inner = inner
        self._rate = failure_rate
        self._rng = random.Random(seed)

    def complete(self, request: LLMRequest) -> Completion:
        if self._rng.random() < self._rate:
            if self._rng.random() < 0.5:
                raise ProviderError("Injected network error")
            return Completion('{"criteria": [')
        prompt = request.prompt.split(REPAIR_MARKER)[0]
        original = LLMRequest(request.task, request.system, prompt, request.schema)
        return self._inner.complete(original)


def run_failures(
    candidates: list[Candidate], settings: Settings, provider: Provider, content: Content
) -> list[dict[str, Any]]:
    rows = []
    for failure_rate in FAILURE_RATES:
        finished = crashed = ungraded = fallbacks = answers = 0
        for candidate in candidates:
            unreliable = UnreliableProvider(
                provider, failure_rate, f"{candidate.id}-{failure_rate}"
            )
            session = InterviewSession(
                settings, unreliable, content=content, sleep=lambda seconds: None
            )
            try:
                play(session, candidate)
            except Exception:
                crashed += 1
                continue
            finished += 1
            answers += len(session.state["attempts"])
            ungraded += session.report.ungraded
            fallbacks += sum(e.status == "fallback" for e in session.tracer.events)
        rows.append(
            {
                "failure_rate": failure_rate,
                "sessions": len(candidates),
                "finished": finished,
                "crashed": crashed,
                "answers": answers,
                "ungraded": ungraded,
                "fallbacks": fallbacks,
            }
        )
    return rows


def evaluate_retrieval(content: Content) -> dict[str, Any]:
    """Does the search alone find the note attached to each misconception?"""
    search = NoteSearch(content)
    ranks = {}
    for concept in content.misconceptions.values():
        hits = search(SearchInput(query=concept.belief, limit=5)).hits
        ids = [hit.id for hit in hits]
        ranks[concept.id] = ids.index(concept.note) + 1 if concept.note in ids else None
    found = [rank for rank in ranks.values() if rank]
    return {
        "recall_at_1": rate(sum(r == 1 for r in found), len(ranks)),
        "recall_at_3": rate(sum(r <= 3 for r in found), len(ranks)),
        "ranks": ranks,
    }


# Command line -----------------------------------------------------------------------------------


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", "utf-8", newline="\n")


def evaluate(split: str, settings: Settings, provider: Provider) -> dict[str, Any]:
    content = load_content()
    directory, test = RESULTS / FOLDERS[split], split == "test"
    tracer = Tracer()
    # The grading benchmark is not a session, so it has no call budget.
    limits = settings.limits.model_copy(update={"llm_calls": 100_000, "llm_attempts": 5})
    context = SkillContext(
        LLMClient(provider, limits, tracer), build_tools(content), content, tracer, settings
    )
    grading = grade_answers(annotated_answers(content, split), context, compare=test)
    write_json(directory / "grading.json", grading)
    partial = grade_answers(partial_answers(content), context, compare=True) if test else []
    if partial:
        write_json(directory / "grading_partial.json", partial)
    candidates = [c for c in load_candidates() if c.split == split]
    skills = build_skills(context)
    fixed_grades = in_parallel(lambda c: run_fixed_list(c, content, skills, settings), candidates)
    fixed = {c.id: grades for c, grades in zip(candidates, fixed_grades, strict=True)}
    rows = in_parallel(
        lambda c: run_candidate(c, settings, provider, content, directory), candidates
    )
    write_json(directory / "interviews.json", rows)
    if errors := sum(r["llm_errors"].get("provider", 0) for r in rows):
        print(f"Warning: {errors} provider errors. Run again to complete the recordings.")
    summary = {
        "model": provider.model,
        "split": split,
        "fixed_list": fixed_sequence(content, settings.limits.interview_questions),
        "grading": summarise_grading(grading, settings),
        "grading_partial": summarise_grading(partial, settings) if partial else None,
        "interviews": summarise_interviews(rows, fixed, settings, content),
        "failures": run_failures(candidates, settings, provider, content),
        "retrieval": evaluate_retrieval(content),
    }
    write_json(directory / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--live", action="store_true", help="call the model when needed")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    options = parser.parse_args()
    recordings = Recordings(RECORDINGS_DIR / "evaluation.jsonl")
    for split in ("dev", "test") if options.split == "all" else (options.split,):
        settings = load_settings().model_copy(
            update={"provider": "gemini", "gemini_model": MODELS[split]}
        )
        if options.live:
            provider: Provider = RecordingProvider(
                PatientProvider(build_provider(settings)), recordings
            )
        else:
            provider = ReplayProvider(settings.model, recordings)
        summary = evaluate(split, settings, provider)
        print(json.dumps({k: summary[k] for k in ("grading", "interviews", "failures")}, indent=1))


if __name__ == "__main__":
    main()
