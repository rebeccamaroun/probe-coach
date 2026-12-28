"""Google Gemini provider (Google AI API)."""

import re

from google import genai
from google.genai import errors, types

from probe.llm.base import Completion, LLMRequest, ProviderError

RETRY_DELAY = re.compile(r"retry(?:Delay| in)\D{0,6}(\d+(?:\.\d+)?)", re.IGNORECASE)


class GeminiProvider:
    def __init__(self, model: str, api_key: str, timeout_seconds: int) -> None:
        if not api_key:
            raise ProviderError("GEMINI_API_KEY is missing. See .env.example.", retryable=False)
        self.model = model
        # Retries are handled by LLMClient, so that they are counted and traced.
        options = types.HttpOptions(
            timeout=timeout_seconds * 1000, retry_options=types.HttpRetryOptions(attempts=1)
        )
        self._client = genai.Client(api_key=api_key, http_options=options)

    def complete(self, request: LLMRequest) -> Completion:
        config = types.GenerateContentConfig(
            system_instruction=request.system,
            temperature=request.temperature,
            response_mime_type="application/json",
            response_json_schema=request.schema,
        )
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=request.prompt, config=config
            )
        except errors.APIError as error:
            raise _provider_error(error) from error
        except Exception as error:
            # The SDK lets the errors of its HTTP library through, and this library depends on the
            # version of the SDK. Whatever happens in this call must not stop the interview.
            raise ProviderError(f"Network error: {type(error).__name__}") from error
        usage = response.usage_metadata
        return Completion(
            text=response.text or "",
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
        )


def _provider_error(error: errors.APIError) -> ProviderError:
    delay = RETRY_DELAY.search(str(error))
    return ProviderError(
        f"Gemini error {error.code} ({error.status})",
        retry_after=float(delay[1]) + 1 if delay else 2.0,
        retryable=error.code == 429 or error.code >= 500,
    )
