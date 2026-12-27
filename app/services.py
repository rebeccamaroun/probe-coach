"""What the pages share: settings, the current session and its creation."""

import re
import uuid

import streamlit as st

from probe.config import RUNTIME_DIR, Settings, load_settings
from probe.llm.base import ProviderError
from probe.llm.factory import build_provider
from probe.session import InterviewSession

PSEUDONYM = re.compile(r"[A-Za-z0-9_-]{2,24}")
PROVIDER_LABELS = {
    "gemini": "Gemini (online)",
    "ollama": "Ollama (on this computer)",
    "replay": "Offline replay",
}


@st.cache_resource
def settings() -> Settings:
    return load_settings()


def open_session(learner: str, provider_name: str) -> InterviewSession | None:
    """Create a session, or explain in the page why it is not possible."""
    chosen = settings().model_copy(update={"provider": provider_name})
    try:
        provider = build_provider(chosen)
    except ProviderError as error:
        st.error(f"{error} You can also choose the offline replay.")
        return None
    # A replay is a demonstration, so it leaves the profiles on disk untouched.
    directory = None if provider_name == "replay" else RUNTIME_DIR
    session = InterviewSession(
        chosen, provider, session_id=uuid.uuid4().hex[:12], directory=directory
    )
    with st.spinner("Preparing the interview..."):
        session.start(learner)
    return session


def current_session() -> InterviewSession | None:
    return st.session_state.get("session")
