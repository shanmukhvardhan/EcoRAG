import json
import pytest
from ecorag.core.schemas import Passage
from ecorag.online.requirement_types import Requirement
from ecorag.online.coverage_types import CoverageConfig, SupportStatus
from ecorag.online.grounded_coverage_assessor import GroundedCoverageAssessor

R = Requirement('R1', 'Which datasets and optimizer?', 'Which datasets and optimizer?')
P = Passage('persistent-id', 'doc', 'node', 'We used poems and lyrics.', ['Methods'], [], 0)

class Fake:
    def __init__(self, *rows):
        self.rows = list(rows)
        self.calls = 0
    def generate(self, prompt):
        self.calls += 1
        row = self.rows.pop(0)
        if isinstance(row, Exception):
            raise row
        return json.dumps({'assessments': [row]})

def row(**changes):
    return dict(dict(requirement_id='R1', status='uncertain', supporting_passage_ids=['P1'],
        rationale='Optimizer absent.', candidate_answer='poems and lyrics',
        quotations=[{'passage_id':'P1','quote':'poems and lyrics'}],
        missing_information='optimizer', recovery_query='Which optimizer?'), **changes)

def run(*rows):
    return GroundedCoverageAssessor(Fake(*rows), CoverageConfig(len(rows))).assess(R.question_component, [R], [P])

def test_partial():
    a = run(row()).assessments[0]
    assert a.status == SupportStatus.UNCERTAIN
    assert a.quotations[0].passage_id == 'persistent-id'
    assert a.recovery_query == 'Which optimizer?'

def test_supported():
    r = Requirement('R1', 'Which datasets?', 'Which datasets?')
    result = GroundedCoverageAssessor(Fake(row(status='supported', missing_information='', recovery_query=''))).assess(r.question_component,[r],[P])
    assert result.all_supported

@pytest.mark.parametrize('bad', [row(quotations=[{'passage_id':'P1','quote':'invented'}]), row(supporting_passage_ids=['P2']), row(quotations=[]), row(status='supported'), row(candidate_answer=[]), row(requirement_id='R2'), row(status='insufficient')])
def test_reject(bad):
    result = run(bad)
    assert result.used_fallback and result.estimated_coverage == 0

def test_retry():
    result = run(row(quotations=[]), row())
    assert result.attempts == 2 and not result.used_fallback

def test_query_guard():
    assert run(row(recovery_query='Adam optimizer')).assessments[0].recovery_query == R.focused_query

def test_empty():
    fake = Fake()
    result = GroundedCoverageAssessor(fake).assess(R.question_component,[R],[])
    assert result.insufficient_count == 1 and fake.calls == 0

def test_transport_error():
    with pytest.raises(RuntimeError):
        run(RuntimeError('provider failed'))
