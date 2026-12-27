"""Smoke tests: the pages render and an interview can start."""

import pytest
from streamlit.testing.v1 import AppTest

from probe.config import ROOT

APP = str(ROOT / "app" / "streamlit_app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("PROBE_PROVIDER", "replay")
    return AppTest.from_file(APP, default_timeout=30).run()


def test_start_screen(app):
    assert not app.exception
    assert app.title[0].value == "Practise your data and AI interview"


def test_replay_can_be_played_to_the_report(app):
    app.radio[0].set_value("replay")
    app.button[0].click().run()
    assert not app.exception
    for _ in range(40):
        send = [button for button in app.button if button.label == "Send the recorded answer"]
        if not send:
            break
        send[0].click().run()
        assert not app.exception
    assert app.header[0].value == "Your interview report"


@pytest.mark.parametrize("page", ["progress", "trace", "evaluation"])
def test_other_pages_render(app, page):
    app.switch_page(f"views/{page}.py").run()
    assert not app.exception
