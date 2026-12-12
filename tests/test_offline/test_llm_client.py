
"""Tests for the OpenAI-compatible LLM client."""

from types import SimpleNamespace

import pytest

from ecorag.models.llm_client import OpenAICompatibleLLM


class FakeCompletions:

    def __init__(self):
        self.last_arguments = None

    def create(self, **kwargs):
        self.last_arguments = kwargs

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Generated technical summary."
                    )
                )
            ]
        )


class FakeClient:

    def __init__(self):
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(
            completions=self.completions
        )


def test_client_generation():

    client = FakeClient()

    llm = OpenAICompatibleLLM(
        model_name="Qwen2.5-72B-Instruct",
        client=client,
    )

    result = llm.generate("Summarize this document.")

    assert result == "Generated technical summary."


def test_client_model_configuration():

    client = FakeClient()

    llm = OpenAICompatibleLLM(
        model_name="Qwen2.5-72B-Instruct",
        base_url="http://localhost:9997/v1",
        api_key="not-empty",
        client=client,
    )

    assert llm.model_name == "Qwen2.5-72B-Instruct"
    assert llm.base_url == "http://localhost:9997/v1"


def test_generation_arguments():

    client = FakeClient()

    llm = OpenAICompatibleLLM(
        client=client,
        temperature=0.2,
    )

    llm.generate(
        "Extract knowledge points.",
        max_tokens=500,
    )

    arguments = client.completions.last_arguments

    assert arguments["max_tokens"] == 500
    assert arguments["temperature"] == 0.2


def test_empty_prompt_rejected():

    llm = OpenAICompatibleLLM(
        client=FakeClient()
    )

    with pytest.raises(ValueError):
        llm.generate("")


def test_invalid_max_tokens_rejected():

    llm = OpenAICompatibleLLM(
        client=FakeClient()
    )

    with pytest.raises(ValueError):
        llm.generate("Test", max_tokens=0)


def test_empty_model_response_rejected():

    client = FakeClient()

    client.completions.create = lambda **kwargs: (
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=""
                    )
                )
            ]
        )
    )

    llm = OpenAICompatibleLLM(
        client=client
    )

    with pytest.raises(RuntimeError):
        llm.generate("Test")
