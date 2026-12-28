"""Learner profile: mastery, tracked mistakes and scores of the session."""

import pandas as pd
import streamlit as st
from charts import score_timeline, topic_bars
from services import current_session, settings

STATUS = {
    "suspected": "Seen, to be checked",
    "cleared": "Not repeated",
    "recovered": "Corrected",
    "to_revise": "To revise",
}

st.title("Progress")
session = current_session()
if session is None:
    st.info("Start an interview to build your profile.")
    st.stop()

content, profile = session.content, session.profile
if not profile.topics:
    st.info("Answer a first question to see your progress.")
    st.stop()

st.subheader("Estimated mastery")
st.caption("Each answer moves the estimate halfway towards its score. Every topic starts at 50%.")
mastery = {
    title: profile.topics[t].mastery for t, title in content.topics.items() if t in profile.topics
}
st.plotly_chart(
    topic_bars(mastery, settings().policy.weak_mastery, "Weak below"),
    config={"displayModeBar": False},
)

graded = [a for a in session.state["attempts"] if a["grade"]]
if graded:
    st.subheader("Scores in this session")
    st.caption("Filled markers are questions, hollow markers are exercises after an explanation.")
    labels = [f"{content.topics[a['topic']]} ({a['stage']})" for a in graded]
    scores = [a["grade"]["score"] for a in graded]
    figure = score_timeline(labels, scores, [a["stage"] == "exercise" for a in graded])
    st.plotly_chart(figure, config={"displayModeBar": False})
    with st.expander("Show the figures in a table"):
        st.dataframe(
            pd.DataFrame({"Question": labels, "Score (%)": [round(100 * s) for s in scores]}),
            hide_index=True,
        )

st.subheader("Mistakes that Probe remembers")
if profile.concepts:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Mistake": content.misconceptions[concept].label,
                    "Topic": content.topics[content.misconceptions[concept].topic],
                    "Times seen": state.seen,
                    "Explanations": state.remediations,
                    "Status": STATUS[state.status],
                }
                for concept, state in profile.concepts.items()
            ]
        ),
        hide_index=True,
    )
else:
    st.caption("None so far.")
