import json
from dataclasses import replace
import pytest

from ecorag.online.answer_types import AnswerStatus, AnswerConfig
from ecorag.online.context_builder import serialize_evidence
from ecorag.online.context_types import ContextResult
from ecorag.online.coverage_types import CoverageResult, RequirementAssessment, SupportStatus
from ecorag.online.independent_answer_generator import IndependentAnswerGenerator
from ecorag.online.requirement_types import Requirement
from ecorag.online.retrieval_types import RetrievedPassage


class FakeLLM:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.prompts = []
    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def output(answer='20 epochs', ids=('P1',)):
    return json.dumps({'answer': answer, 'passage_ids': list(ids)})


@pytest.fixture
def setup(synthetic_index):
    p = replace(synthetic_index.get_passage('P1'), passage_id='doc:long:passage')
    item = RetrievedPassage(p, 0.9, p.node_id)
    serialized = serialize_evidence([item])
    context = ContextResult([item], (p.passage_id,), (), len(serialized), serialized)
    req = Requirement('R1', 'training', 'training')
    assessment = RequirementAssessment('R1', SupportStatus.INSUFFICIENT, (), 'missing')
    coverage = CoverageResult((req,), (assessment,), (p.passage_id,), 1)
    return context, coverage


def test_no_assessor_veto(setup):
    context, coverage = setup
    llm = FakeLLM(output())
    result = IndependentAnswerGenerator(llm).generate('How many epochs?', context, coverage)
    assert result.status == AnswerStatus.PARTIAL
    assert result.claims[0].text == '20 epochs'
    assert result.claims[0].passage_ids == ('doc:long:passage',)
    assert result.citations[0].source_spans == tuple(context.passages[0].passage.source_spans)
    assert result.unresolved_requirement_ids == ('R1',)
    assert 'not fully confirmed' in result.answer
    assert 'How many epochs?' in llm.prompts[0]
    assert len(llm.prompts) == result.attempts == 1


def test_confirmed_answer(setup):
    context, coverage = setup
    coverage = replace(coverage, assessments=(RequirementAssessment(
        'R1', SupportStatus.SUPPORTED, context.selected_passage_ids, 'supported'),))
    result = IndependentAnswerGenerator(FakeLLM(output())).generate('How many epochs?', context, coverage)
    assert result.status == AnswerStatus.COMPLETE
    assert not result.unresolved_requirement_ids


@pytest.mark.parametrize('bad', [output(ids=('P999',)), output(ids=()), output(ids=('P1','P1')),
                                  output(answer='P1'), output(answer='P1, P2'), 'not JSON'])
def test_bad_candidate(setup, bad):
    context, coverage = setup
    result = IndependentAnswerGenerator(FakeLLM(bad), AnswerConfig(1)).generate('Question?', context, coverage)
    assert result.status == AnswerStatus.GENERATION_FAILED
    assert not result.claims and result.used_fallback


def test_retry(setup):
    context, coverage = setup
    result = IndependentAnswerGenerator(FakeLLM('invalid', output())).generate('Question?', context, coverage)
    assert result.attempts == 2 and result.claims and not result.used_fallback


def test_abstain(setup):
    context, coverage = setup
    result = IndependentAnswerGenerator(FakeLLM(output('Unanswerable', ()))).generate('Question?', context, coverage)
    assert result.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert not result.claims and result.attempts == 1


def test_no_evidence(setup):
    _, coverage = setup
    context = ContextResult([], (), (), 2, '[]')
    coverage = replace(coverage, evidence_passage_ids=())
    result = IndependentAnswerGenerator(FakeLLM()).generate('Question?', context, coverage)
    assert result.attempts == 0 and result.status == AnswerStatus.INSUFFICIENT_EVIDENCE


def test_multi_requirement_partial(setup):
    context, coverage = setup
    coverage = replace(coverage, requirements=coverage.requirements + (Requirement('R2', 'accuracy', 'accuracy'),),
                       assessments=coverage.assessments + (RequirementAssessment('R2', SupportStatus.INSUFFICIENT, (), 'missing'),))
    llm = FakeLLM(output(), output('Unanswerable', ()))
    result = IndependentAnswerGenerator(llm).generate('Epochs and accuracy?', context, coverage)
    assert result.status == AnswerStatus.PARTIAL and result.attempts == 2
    assert len(result.claims) == 1 and result.unresolved_requirement_ids == ('R1','R2')
    assert 'Answer only this requirement' in llm.prompts[1]


def test_context_mismatch(setup):
    context, coverage = setup
    with pytest.raises(ValueError):
        IndependentAnswerGenerator(FakeLLM()).generate('Question?', replace(context, evidence_text='[]'), coverage)
