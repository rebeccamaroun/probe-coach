"""Local Ollama provider."""

import ollama

from probe.llm.base import Completion, LLMRequest, ProviderError


class OllamaProvider:
    def __init__(self, model: str, base_url: str, timeout_seconds: int) -> None:
        self.model = model
        self._client = ollama.Client(host=base_url, timeout=timeout_seconds)

    def complete(self, request: LLMRequest) -> Completion:
        try:
            response = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": request.system},
                    {"role": "user", "content": request.prompt},
                ],
                format=request.schema,
                options={"temperature": request.temperature, "seed": 7},
            )
        except ollama.ResponseError as error:
            raise ProviderError(
                f"Ollama error {error.status_code}", retryable=error.status_code >= 500
            ) from error
        except Exception as error:  # Any error of the HTTP library, whatever its version.
            raise ProviderError(f"Ollama is unreachable: {type(error).__name__}") from error
        return Completion(
            text=response.message.content or "",
            input_tokens=response.prompt_eval_count or 0,
            output_tokens=response.eval_count or 0,
        )
