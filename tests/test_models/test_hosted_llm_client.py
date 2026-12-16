from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
from ecorag.models.hosted_llm_client import HostedLLMClient


def make(**kwargs):
    client = Mock()
    client.chat.completions.create.return_value = NS(model='pinned', choices=[NS(finish_reason='stop', message=NS(content=' {} '))], usage=NS(prompt_tokens=3, completion_tokens=2))
    llm = HostedLLMClient(model_name='pinned', base_url='https://example.invalid/v1', api_key='test', client=client, **kwargs)
    return llm, client.chat.completions.create


def test_default():
    llm, call = make()
    assert llm.generate('question') == '{}'
    assert call.call_args.kwargs['max_tokens'] == 2048
    assert call.call_args.kwargs['response_format'] == {'type':'json_object'}
    assert llm.generation_metadata[0]['prompt_tokens'] == 3


def test_groq():
    llm, call = make(token_parameter='max_completion_tokens', reasoning_effort='low')
    llm.generate('question', 512)
    assert call.call_args.kwargs['max_completion_tokens'] == 512
    assert 'max_tokens' not in call.call_args.kwargs
    assert call.call_args.kwargs['extra_body'] == {'reasoning_effort':'low'}


@pytest.mark.parametrize('budget', [0, -1, True, 1.5])
def test_budget(budget):
    llm, call = make()
    with pytest.raises(ValueError): llm.generate('question', budget)
    call.assert_not_called()


def test_mismatch():
    llm, call = make()
    call.return_value.model = 'other'
    with pytest.raises(RuntimeError, match='pinned'): llm.generate('question')


@pytest.mark.parametrize('finish', ['length', 'content_filter', None])
def test_finish(finish):
    llm, call = make()
    call.return_value.choices[0].finish_reason = finish
    with pytest.raises(RuntimeError): llm.generate('question')


def test_provider_error():
    llm, call = make()
    call.side_effect = TimeoutError('provider')
    with pytest.raises(TimeoutError): llm.generate('question')
    assert call.call_count == 1


def test_empty():
    llm, call = make()
    call.return_value.choices[0].message.content = ' '
    with pytest.raises(RuntimeError): llm.generate('question')


def test_missing_key(monkeypatch):
    monkeypatch.delenv('TEST_KEY', raising=False)
    with pytest.raises(ValueError, match='key'): HostedLLMClient(model_name='pinned', base_url='https://example.invalid/v1', api_key_env='TEST_KEY', client=Mock())
