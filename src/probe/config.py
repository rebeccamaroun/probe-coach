"""Settings: where things live, which model to call, and the execution limits."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RUNTIME_DIR = ROOT / "var_data"
RECORDINGS_DIR = ROOT / "evaluation" / "recordings"


class Limits(BaseModel):
    """Hard bounds on one session. They hold whatever the model answers."""

    interview_questions: int = Field(6, ge=1, le=20)
    questions_per_topic: int = Field(3, ge=1, description="Interview questions on the same topic.")
    follow_ups_per_question: int = Field(1, ge=0, le=3)
    remediation_rounds: int = Field(2, ge=1, le=3, description="Explanations for one concept.")
    remediations: int = Field(4, ge=0, description="Concepts explained in one session.")
    llm_calls: int = Field(80, ge=1)
    llm_attempts: int = Field(3, ge=1, le=5, description="Tries for one structured output.")
    llm_timeout_seconds: int = Field(30, ge=1)
    answer_characters: int = Field(2000, ge=100)
    graph_steps: int = Field(200, ge=20, description="LangGraph recursion limit.")


class PolicySettings(BaseModel):
    """Thresholds of the adaptation rules (see policy.py)."""

    pass_score: float = 0.7
    low_score: float = 0.4
    weak_mastery: float = 0.5
    misconception_repeats: int = 2
    low_scores_repeats: int = 2
    learning_rate: float = 0.5
    follow_up_credit: float = 0.75
    misconception_cap: float = 0.5


class Settings(BaseModel):
    provider: str = "gemini"
    gemini_api_key: str = Field("", repr=False)
    gemini_model: str = "gemini-3.1-flash-lite"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b-instruct"
    limits: Limits = Limits()
    policy: PolicySettings = PolicySettings()

    @property
    def model(self) -> str:
        return self.ollama_model if self.provider == "ollama" else self.gemini_model


def load_settings() -> Settings:
    """Read settings from the environment and from the .env file at the repository root."""
    load_dotenv(ROOT / ".env")
    names = {
        "provider": "PROBE_PROVIDER",
        "gemini_api_key": "GEMINI_API_KEY",
        "gemini_model": "GEMINI_MODEL",
        "ollama_base_url": "OLLAMA_BASE_URL",
        "ollama_model": "OLLAMA_MODEL",
    }
    values = {field: os.environ[name].strip() for field, name in names.items() if os.getenv(name)}
    return Settings(**values)
