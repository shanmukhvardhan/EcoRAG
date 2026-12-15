"""OpenAI-compatible local LLM client for EcoRag."""

import os
from typing import Protocol


class TextGenerator(Protocol):
    """Interface required by the semantic enrichment pipeline."""

    def generate(
        self,
        prompt: str,
        max_tokens: int = 1200,
    ) -> str:
        ...


class OpenAICompatibleLLM:
    """Connect to a local Xinference or compatible LLM endpoint."""

    def __init__(
        self,
        model_name: str = "Qwen2.5-72B-Instruct",
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.1,
        timeout: float = 120.0,
        client=None,
        json_mode: bool = False,
    ):
        if not model_name.strip():
            raise ValueError("model_name cannot be empty.")

        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2.")

        self.model_name = model_name
        self.base_url = (
            base_url
            or os.getenv(
                "ECORAG_LLM_BASE_URL",
                "http://localhost:9997/v1",
            )
        )

        self.api_key = (
            api_key
            or os.getenv(
                "ECORAG_LLM_API_KEY",
                "not-empty",
            )
        )

        self.temperature = temperature
        self.timeout = timeout

        # Injection permits testing without a live server.
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "Install the OpenAI client with "
                    "python -m pip install openai"
                ) from exc

            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )

        self.client = client
        self.json_mode = json_mode
        self.generation_metadata = []

    def generate(
        self,
        prompt: str,
        max_tokens: int = 1200,
    ) -> str:
        """Generate text using the configured model."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt cannot be empty.")

        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError(
                "max_tokens must be a positive integer."
            )

        options = {"response_format": {"type": "json_object"}} if self.json_mode else {}

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise technical document "
                        "analysis assistant. Do not invent facts. "
                        "Use only the supplied source content."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=self.temperature,
            max_tokens=max_tokens,
            **options,
        )

        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        self.generation_metadata.append({
            "finish_reason": getattr(choice, "finish_reason", None),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        })
        content = choice.message.content

        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(
                "The LLM returned an empty response."
            )

        return content.strip()
