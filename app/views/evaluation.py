"""Results of the evaluation on the test examples, read from the committed files."""

import json

import pandas as pd
import streamlit as st

from probe.config import ROOT

SUMMARY = ROOT / "evaluation" / "results" / "test" / "summary.json"


def percent(rate: dict) -> str:
    return f"{rate['value']:.0%} ({rate['hits']}/{rate['total']})"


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

st.subheader("Rubric grading and a simple prompt")
rows = [
    ("Correct pass or fail verdicts", "correct_verdicts"),
    ("Wrong answers accepted", "wrong_answers_accepted"),
    ("Good answers rejected", "good_answers_rejected"),
]
st.dataframe(
    pd.DataFrame(
        [
            {
                "Measure": label,
                "Probe": percent(grading["probe"][key]),
                "Simple prompt": percent(grading["simple_prompt"][key]),
            }
            for label, key in rows
        ]
    ),
    hide_index=True,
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
