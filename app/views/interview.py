"""The interview itself: start screen, conversation and final report."""

import re

import streamlit as st
from charts import topic_bars
from services import PROVIDER_LABELS, PSEUDONYM, current_session, open_session, settings

from probe.demo import load_demo_answers
from probe.session import InterviewSession, delete_learner

CITATION = re.compile(r"\s*\[[a-z_]+\.[a-z0-9_., ]+\]")
KIND_LABELS = {
    "diagnostic": ("Diagnostic", "blue"),
    "interview": ("Interview question", "blue"),
    "exercise": ("Exercise", "violet"),
    "follow_up": ("Follow-up", "orange"),
    "explanation": ("Explanation", "violet"),
}


def show_start() -> None:
    st.title("Practise your data and AI interview")
    st.write(
        "Probe asks technical questions, reacts to your answers and explains the mistakes that "
        "come back. Plan 15 to 25 minutes: five diagnostic questions, then six interview questions "
        "chosen for you."
    )
    with st.form("start", border=True):
        learner = st.text_input(
            "Pseudonym",
            placeholder="for example ada-42",
            help="It links your sessions on this computer. Do not use your real name.",
        )
        names = list(PROVIDER_LABELS)
        provider = st.radio(
            "Language model",
            names,
            index=names.index(settings().provider),
            format_func=PROVIDER_LABELS.get,
            horizontal=True,
        )
        st.caption(
            "With Gemini, your answers are sent to Google. Do not write personal data. With Ollama "
            "they stay on this computer. The offline replay shows a recorded interview."
        )
        submitted = st.form_submit_button("Start the interview", type="primary")
    if submitted:
        if provider != "replay" and not PSEUDONYM.fullmatch(learner):
            st.error("Choose a pseudonym of 2 to 24 letters, digits, hyphens or underscores.")
        elif session := open_session(learner or "demo", provider):
            st.session_state.session = session
            st.session_state.replay = provider == "replay"
            st.rerun()
    with st.expander("Delete my stored profile"):
        name = st.text_input("Pseudonym to delete")
        if st.button("Delete the profile", disabled=not PSEUDONYM.fullmatch(name)):
            delete_learner(name)
            st.success(f"The profile {name} was deleted.")


def show_entry(entry: dict, content) -> None:
    if entry["kind"] == "report":
        return
    name, icon = ("user", "person") if entry["role"] == "candidate" else ("assistant", "forum")
    with st.chat_message(name, avatar=f":material/{icon}:"):
        if entry["kind"] == "feedback":
            show_feedback(entry, content)
            return
        if label := KIND_LABELS.get(entry["kind"]):
            topic = f" {content.topics[entry['topic']]}" if "topic" in entry else ""
            st.markdown(f":{label[1]}-badge[{label[0]}]{topic}")
        if entry["kind"] == "explanation":
            st.markdown(f"**{entry['title']}**")
        # Model and user text is shown literally, except for the line breaks.
        text = entry["text"]
        if entry["kind"] == "explanation":
            text = CITATION.sub("", text)  # The titles of the sources are shown below.
        st.markdown(escape(text))
        if entry["kind"] == "explanation":
            titles = ", ".join(content.notes[source].title for source in entry["sources"])
            origin = "" if entry["generated"] else " (note shown as it is, no model available)"
            st.caption(f"From the course notes: {titles}{origin}")
        elif entry.get("reason") and entry["kind"] == "interview":
            st.caption(f"Why this question: {entry['reason']}")


def escape(text: str) -> str:
    """Neutralise the characters that Markdown or LaTeX would interpret."""
    for character in "\\`*_$<>#[]~":
        text = text.replace(character, f"\\{character}")
    return text


def show_feedback(entry: dict, content) -> None:
    if "score" not in entry:
        st.warning(entry["text"])
        return
    st.markdown(f"**Score: {entry['score']:.0%}**")
    for point in entry["checklist"]:
        icon = ":green[:material/check_circle:]" if point["met"] else ":gray[:material/cancel:]"
        status = "Covered" if point["met"] else "Missing"
        st.markdown(f"{icon} {status}: {escape(point['text'])}")
    for concept in entry["misconceptions"]:
        misconception = content.misconceptions[concept]
        st.warning(f"**{misconception.label}.** {escape(misconception.correction)}")
    with st.expander("Detailed feedback"):
        st.markdown(escape(entry["text"]))
        st.caption(f"Next step: {entry['reason']}")


def show_progress(session: InterviewSession) -> None:
    asked = len(session.state["asked"])
    total = len(session.content.topics) + settings().limits.interview_questions
    st.progress(min(asked / total, 1.0), text=f"Question {asked} of {total}")


def show_report(session: InterviewSession) -> None:
    report, content = session.report, session.content
    st.header("Your interview report")
    st.markdown(escape(report.coach_note))
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Average score by topic")
        if report.topics:
            scores = {content.topics[topic]: score for topic, score in report.topics.items()}
            pass_score = settings().policy.pass_score
            st.plotly_chart(
                topic_bars(scores, pass_score, "Solid from"), config={"displayModeBar": False}
            )
        else:
            st.info("No answer could be graded in this session.")
    with right:
        st.metric("Overall score", f"{report.overall:.0%}")
        show_list("Mistakes corrected today", report.recovered, content)
        show_list("Mistakes to revise", report.to_revise, content)
        if report.ungraded:
            st.caption(f"{report.ungraded} answers could not be graded and do not count.")
    if report.reading:
        st.subheader("Read again")
        for note_id in dict.fromkeys(report.reading):
            note = content.notes[note_id]
            with st.expander(f"{content.topics[note.topic]}: {note.title}"):
                st.markdown(escape(note.text))
    if st.button("Start a new interview", type="primary"):
        del st.session_state.session
        st.rerun()


def show_list(title: str, concepts: list[str], content) -> None:
    st.markdown(f"**{title}**")
    if concepts:
        st.markdown("\n".join(f"- {content.misconceptions[c].label}" for c in concepts))
    else:
        st.caption("None")


def send(session: InterviewSession, text: str) -> None:
    with st.spinner("Reading your answer..."):
        session.answer(text)
    st.rerun()


session = current_session()
if session is None:
    show_start()
else:
    if session.finished:
        show_report(session)
        st.divider()
        st.subheader("Full conversation")
    else:
        show_progress(session)
    for item in session.transcript:
        show_entry(item, session.content)
    if not session.finished:
        if st.session_state.get("replay"):
            answers = load_demo_answers()
            given = sum(entry["role"] == "candidate" for entry in session.transcript)
            st.info(f"Recorded answer: {answers[given]}")
            if st.button("Send the recorded answer", type="primary"):
                send(session, answers[given])
        elif answer := st.chat_input("Your answer", max_chars=2000):
            send(session, answer)
