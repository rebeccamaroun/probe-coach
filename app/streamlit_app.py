"""Probe, the interview coach. Run with: streamlit run app/streamlit_app.py"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(page_title="Probe", page_icon=":material/forum:", layout="wide")
st.html(
    """<style>
    .block-container {max-width: 1080px; padding-top: 3rem;}
    [data-testid="stChatMessage"] {padding: .7rem 1rem;}
    </style>"""
)

pages = [
    st.Page("views/interview.py", title="Interview", icon=":material/forum:", default=True),
    st.Page("views/progress.py", title="Progress", icon=":material/monitoring:"),
    st.Page("views/trace.py", title="Execution trace", icon=":material/account_tree:"),
    st.Page("views/evaluation.py", title="Evaluation", icon=":material/fact_check:"),
]
st.navigation(pages).run()
