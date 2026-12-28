"""Results of the evaluation on the test examples, read from the committed files."""

import json

import pandas as pd
import streamlit as st

from probe.config import ROOT

RESULTS = ROOT / "evaluation" / "results"
SUMMARY = RESULTS / "test" / "summary.json"
GRADERS = RESULTS / "graders" / "gemini-3.5-flash-lite" / "summary.json"


def percent(rate: dict) -> str:
    return f"{rate['value']:.0%} ({rate['hits']}/{rate['total']})"


def short(model: str) -> str:
    return model.removeprefix("gemini-")


st.title("Evaluation")
if not SUMMARY.exists():
    st.info("No result yet. Run: python -m evaluation.run")
    st.stop()

summary = json.loads(SUMMARY.read_text("utf-8"))
grading, interviews = summary["grading"], summary["interviews"]
st.write(
    f"{interviews['candidates']} simulated test candidates and {grading['answers']} annotated test "
    f"answers, with {summary['model']}. Simulated candidates check the behaviour of the coach. "
    "They do not show that people learn better."
)

st.subheader("Probe and a fixed list of questions")
rows = [
    ("Weak topics found (F1)", "weak_topics", lambda v: f"{v['f1']:.2f}"),
    ("Interview questions on weak topics", "interview_questions_on_weak_topics", percent),
    ("Misconceptions observed at least twice", "misconceptions_confirmed_twice", percent),
]
st.dataframe(
    pd.DataFrame(
        [
            {
                "Measure": label,
                "Probe": show(interviews[key]["probe"]),
                "Fixed list": show(interviews[key]["fixed_list"]),
            }
            for label, key, show in rows
        ]
    ),
    hide_index=True,
)

st.subheader("Correct pass or fail verdicts")
graders = json.loads(GRADERS.read_text("utf-8"))
systems = {
    "Probe": "probe",
    "One prompt with the rubric": "rubric_prompt",
    "One prompt with the question only": "simple_prompt",
}
st.dataframe(
    pd.DataFrame(
        [
            {
                "Grader": label,
                f"Clean ({short(summary['model'])})": percent(grading[key]["correct_verdicts"])
                if key in grading
                else "not run",
                f"Clean ({short(graders['model'])})": percent(
                    graders["clean"][key]["correct_verdicts"]
                )
                if key in graders["clean"]
                else "not run",
                f"Partly right ({short(graders['model'])})": percent(
                    graders["partly_right"][key]["correct_verdicts"]
                ),
            }
            for label, key in systems.items()
        ]
    ),
    hide_index=True,
)
st.caption(
    "On clean answers, a prompt that knows the rubric is a strong reference. It is much less "
    "reliable when an answer is only partly right."
)

st.subheader("When the model fails")
st.dataframe(
    pd.DataFrame(
        [
            {
                "Calls that fail": f"{row['failure_rate']:.0%}",
                "Interviews finished": f"{row['finished']}/{row['sessions']}",
                "Answers left ungraded": f"{row['ungraded']}/{row['answers']}",
                "Fallbacks used": row["fallbacks"],
            }
            for row in summary["failures"]
        ]
    ),
    hide_index=True,
)
