"""Chooses the provider that matches the settings."""

from probe.config import RECORDINGS_DIR, Settings
from probe.llm.base import Provider
from probe.llm.gemini import GeminiProvider
from probe.llm.ollama import OllamaProvider
from probe.llm.recordings import Recordings, ReplayProvider

DEMO_RECORDING = RECORDINGS_DIR / "demo.jsonl"


def build_provider(settings: Settings) -> Provider:
    timeout = settings.limits.llm_timeout_seconds
    match settings.provider:
        case "gemini":
            return GeminiProvider(settings.gemini_model, settings.gemini_api_key, timeout)
        case "ollama":
            return OllamaProvider(settings.ollama_model, settings.ollama_base_url, timeout * 6)
        case "replay":
            return ReplayProvider(settings.gemini_model, Recordings(DEMO_RECORDING))
        case other:
            raise ValueError(f"Unknown provider: {other}. Use gemini, ollama or replay.")
