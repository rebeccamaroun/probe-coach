"""The recorded interview used by the offline replay."""

import json

from probe.config import RECORDINGS_DIR

DEMO_ANSWERS = RECORDINGS_DIR / "demo_answers.json"


def load_demo_answers() -> list[str]:
    """Answers of the candidate, in the order in which the replay expects them."""
    return json.loads(DEMO_ANSWERS.read_text("utf-8"))
