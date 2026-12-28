"""Compares Probe with a single prompt that knows the rubric, on clean and on partly right answers.

python -m evaluation.compare_graders          # replay the recorded answers (no key needed)
python -m evaluation.compare_graders --live   # call the model for the answers not recorded yet

The first test compared Probe with a prompt that did not know the rubric or the pass mark. This one
gives the reference everything that Probe knows. All the graders use the same model.
"""

import argparse
import json
from collections.abc import Callable
from typing import Any

from evaluation.baselines import grade_simply, grade_with_rubric_prompt
from evaluation.dataset import AnnotatedAnswer, annotated_answers, partial_answers
from evaluation.metrics import rate
from evaluation.run import RESULTS, PatientProvider, expected_score, in_parallel, write_json
from probe.config import RECORDINGS_DIR, load_settings
from probe.content import load_content
from probe.llm.client import LLMClient, LLMUnavailable
from probe.llm.factory import build_provider
from probe.llm.recordings import RecordingProvider, Recordings, ReplayProvider
from probe.skills import SkillContext, build_skills
from probe.tools import build_tools
from probe.tracing import Tracer

MODEL = "gemini-3.5-flash-lite"


def grade_with_probe(item: AnnotatedAnswer, context: SkillContext) -> dict[str, Any]:
    grade = build_skills(context).run(
        "grade_answer",
        question=item.question,
        answer=item.text,
        follow_up=item.follow_up,
        follow_up_answer=item.reply,
    )
    return {
        "score": grade.score,
        "met": sorted(c.id for c in grade.criteria if c.met),
        "misconceptions": grade.misconceptions,
        "corrections": grade.corrections,
    }


def compare(
    items: list[AnnotatedAnswer], context: SkillContext, *, simple: bool
) -> list[dict[str, Any]]:
    """Grade each answer with every system. An answer that one of them could not grade is None."""

    def attempt[T](grade: Callable[[], T]) -> T | None:
        try:
            return grade()
        except LLMUnavailable:
            return None

    def grade_one(item: AnnotatedAnswer) -> dict[str, Any]:
        row = {
            "question": item.question.id,
            "kind": item.kind,
            "answer": f"{item.text} {item.reply or ''}".strip(),
            "criteria": [c.id for c in item.question.criteria],
            "expected_met": sorted(item.met),
            "expected_misconceptions": sorted(item.misconceptions),
            "expected_score": expected_score(item, context.settings),
            "probe": attempt(lambda: grade_with_probe(item, context)),
            "rubric_prompt": attempt(lambda: grade_with_rubric_prompt(item, context.llm)),
        }
        if simple:
            row["simple_prompt"] = attempt(lambda: grade_simply(item, context.llm))
        return row

    return in_parallel(grade_one, items)


def summarise(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Verdicts of each system, on the answers that all of them graded."""
    systems = [key for key in ("probe", "rubric_prompt", "simple_prompt") if key in rows[0]]
    graded = [row for row in rows if all(row[system] is not None for system in systems)]
    if not graded:
        return {"answers": len(rows), "graded_by_all": 0}
    good = [row for row in graded if row["expected_score"] >= threshold]
    bad = [row for row in graded if row["expected_score"] < threshold]

    def score(row: dict[str, Any], system: str) -> float:
        return row["probe"]["score"] if system == "probe" else row[system]

    summary: dict[str, Any] = {"answers": len(rows), "graded_by_all": len(graded)}
    for system in systems:
        accepted = [r for r in bad if score(r, system) >= threshold]
        rejected = [r for r in good if score(r, system) < threshold]
        summary[system] = {
            "correct_verdicts": rate(len(graded) - len(accepted) - len(rejected), len(graded)),
            "insufficient_answers_accepted": rate(len(accepted), len(bad)),
            "good_answers_rejected": rate(len(rejected), len(good)),
        }
    agreement = [
        (criterion in row["expected_met"]) == (criterion in row["probe"]["met"])
        for row in graded
        for criterion in row["criteria"]
    ]
    summary["probe"]["criterion_agreement"] = rate(sum(agreement), len(agreement))
    summary["probe"]["false_misconceptions"] = sum(
        len(set(row["probe"]["misconceptions"]) - set(row["expected_misconceptions"]))
        for row in graded
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--live", action="store_true", help="call the model when needed")
    parser.add_argument("--model", default=MODEL)
    options = parser.parse_args()
    settings = load_settings().model_copy(
        update={"provider": "gemini", "gemini_model": options.model}
    )
    recordings = Recordings(RECORDINGS_DIR / "evaluation.jsonl")
    provider = (
        RecordingProvider(PatientProvider(build_provider(settings)), recordings)
        if options.live
        else ReplayProvider(options.model, recordings)
    )
    content, tracer = load_content(), Tracer()
    limits = settings.limits.model_copy(update={"llm_calls": 100_000, "llm_attempts": 5})
    context = SkillContext(
        LLMClient(provider, limits, tracer), build_tools(content), content, tracer, settings
    )
    partial = compare(partial_answers(content), context, simple=True)
    clean = compare(annotated_answers(content, "test"), context, simple=False)
    threshold = settings.policy.pass_score
    summary = {
        "model": options.model,
        "partly_right": summarise(partial, threshold),
        "clean": summarise(clean, threshold),
    }
    directory = RESULTS / "graders" / options.model
    write_json(directory / "partly_right.json", partial)
    write_json(directory / "clean.json", clean)
    write_json(directory / "summary.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
