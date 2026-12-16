"""Pinned OpenAI-compatible generation for controlled experiments."""
import os
from ecorag.models.llm_client import OpenAICompatibleLLM


class HostedLLMClient(OpenAICompatibleLLM):
    """Explicit endpoint and token parameter; no automatic retries or fallback."""

    def __init__(self, *, model_name, base_url, api_key=None,
                 api_key_env=None, temperature=0.0, timeout=120.0,
                 token_parameter='max_tokens', reasoning_effort=None,
                 json_mode=True, default_max_tokens=2048, client=None):
        if not base_url or not base_url.startswith(('https://', 'http://')):
            raise ValueError('Explicit HTTP(S) endpoint required.')
        if token_parameter not in ('max_tokens', 'max_completion_tokens'):
            raise ValueError('Invalid token parameter.')
        if type(default_max_tokens) is not int or default_max_tokens <= 0:
            raise ValueError('Invalid default token budget.')
        key = api_key or (os.getenv(api_key_env) if api_key_env else None)
        if not key or not key.strip():
            raise ValueError('API key missing.')
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=key, base_url=base_url, timeout=timeout,
                            max_retries=0)
        super().__init__(model_name=model_name, base_url=base_url, api_key=key,
                         temperature=temperature, timeout=timeout,
                         client=client, json_mode=json_mode)
        self.token_parameter = token_parameter
        self.reasoning_effort = reasoning_effort
        self.default_max_tokens = default_max_tokens

    def generate(self, prompt: str, max_tokens: int | None = None) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('prompt cannot be empty.')
        budget = self.default_max_tokens if max_tokens is None else max_tokens
        if type(budget) is not int or budget <= 0:
            raise ValueError('Invalid token budget.')
        options = {self.token_parameter: budget}
        if self.json_mode:
            options['response_format'] = {'type': 'json_object'}
        if self.reasoning_effort is not None:
            options['extra_body'] = {'reasoning_effort': self.reasoning_effort}
        response = self.client.chat.completions.create(
            model=self.model_name, temperature=self.temperature,
            messages=[{'role': 'system', 'content': 'You are a precise technical document analysis assistant. Do not invent facts. Use only the supplied source content.'},
                      {'role': 'user', 'content': prompt}], **options)
        actual = getattr(response, 'model', None)
        choice = response.choices[0] if response.choices else None
        usage = getattr(response, 'usage', None)
        finish = getattr(choice, 'finish_reason', None)
        self.generation_metadata.append(dict(model=actual, requested_model=self.model_name,
            finish_reason=finish, prompt_tokens=getattr(usage, 'prompt_tokens', None),
            completion_tokens=getattr(usage, 'completion_tokens', None)))
        if actual != self.model_name:
            raise RuntimeError('Returned model does not match pinned model.')
        if finish != 'stop':
            raise RuntimeError(f'Generation did not finish normally: {finish}')
        content = choice.message.content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError('The LLM returned an empty response.')
        return content.strip()
