"""Inspectable trace of the session: decisions, tools, model calls and incidents."""

import pandas as pd
import streamlit as st
from services import current_session, settings

KINDS = {
    "decision": "Decisions",
    "llm": "Model calls",
    "tool": "Tools",
    "guardrail": "Guardrails",
    "node": "Workflow steps",
}

st.title("Execution trace")
session = current_session()
if session is None:
    st.info("Start an interview to see its trace.")
    st.stop()

events = session.tracer.events
calls = [event for event in events if event.kind == "llm"]
limits = settings().limits
columns = st.columns(4)
columns[0].metric("Model calls", f"{len(calls)} of {limits.llm_calls}")
tokens = sum(e.detail.get("input_tokens", 0) + e.detail.get("output_tokens", 0) for e in calls)
columns[1].metric("Tokens", f"{tokens:,}")
columns[2].metric("Rejected or failed calls", sum(e.status == "error" for e in calls))
columns[3].metric("Fallbacks used", sum(e.status == "fallback" for e in events))

selected = st.pills(
    "Show", list(KINDS), default=["decision", "llm", "tool", "guardrail"],
    format_func=KINDS.get, selection_mode="multi",
)  # fmt: skip
visible = [event for event in events if event.kind in selected or event.status == "fallback"]
table = pd.DataFrame(
    [
        {
            "Step": event.step,
            "Type": event.kind,
            "Name": event.name,
            "Status": event.status,
            "ms": event.duration_ms,
            "Reason or problem": event.detail.get("reason") or event.detail.get("error") or "",
        }
        for event in visible
    ]
)
choice = st.dataframe(
    table,
    hide_index=True,
    height=380,
    on_select="rerun",
    selection_mode="single-row",
    column_config={
        "Step": st.column_config.Column(width=50),
        "Type": st.column_config.Column(width=70),
        "Name": st.column_config.Column(width=170),
        "Status": st.column_config.Column(width=65),
        "ms": st.column_config.Column(width=45, help="Duration in milliseconds"),
        "Reason or problem": st.column_config.Column(width="large"),
    },
)
if choice.selection.rows:
    event = visible[choice.selection.rows[0]]
    st.subheader(f"Step {event.step}: {event.name}")
    st.json(event.detail)
else:
    st.caption("Select a line to read its details.")

st.download_button(
    "Download the trace (JSON Lines)",
    "\n".join(event.model_dump_json() for event in events),
    file_name=f"probe-{session.id}.jsonl",
)
with st.expander("Workflow diagram (Mermaid source)"):
    st.code(session.diagram(), language="mermaid")
