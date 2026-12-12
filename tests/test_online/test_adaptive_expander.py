
import json

from dataclasses import replace

import pytest

from ecorag.online.adaptive_threshold import (
    ThresholdConfig,
    ThresholdPolicy,
)

from ecorag.online.retrieval import (
    HierarchicalRetriever,
)

from ecorag.online.retrieval_types import RetrievalConfig

from ecorag.online.requirement_types import Requirement

from ecorag.online.coverage_assessor import (
    EvidenceCoverageAssessor,
)

from ecorag.online.expansion_types import (
    ExpansionConfig,
    StopReason,
)

from ecorag.online.adaptive_expander import (
    AdaptiveExpander,
)

from ecorag.online.evidence_merger import (
    evidence_char_count,
)


QUESTION = "How many epochs and what accuracy?"


class FakeLLM:

    def __init__(self, *responses):

        self.responses = list(responses)

        self.prompts = []

    def generate(self, prompt):

        self.prompts.append(prompt)

        return self.responses.pop(0)


def make_response(
    first_status,
    first_ids,
    second_status,
    second_ids,
):

    return json.dumps({

        "assessments": [

            {
                "requirement_id": "R1",
                "status": first_status,
                "supporting_passage_ids": first_ids,
                "rationale": "Training evidence assessment.",
            },

            {
                "requirement_id": "R2",
                "status": second_status,
                "supporting_passage_ids": second_ids,
                "rationale": "Accuracy evidence assessment.",
            },
        ]
    })


def partial_response():

    return make_response(

        "supported", ["P1"],

        "insufficient", [],
    )


def complete_response():

    return make_response(

        "supported", ["P1"],

        "supported", ["P2"],
    )


@pytest.fixture
def requirements():

    return (

        Requirement(

            "R1",

            "Determine training epochs.",

            "How many epochs?",
        ),

        Requirement(

            "R2",

            "Determine achieved accuracy.",

            "What accuracy was achieved?",
        ),
    )


@pytest.fixture
def restricted_retrieval(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
):

    config = RetrievalConfig(

        threshold=ThresholdConfig(

            k_max=1,

            policy=ThresholdPolicy.ECORAG_BOUNDED,
        )
    )

    retriever = HierarchicalRetriever(

        synthetic_index,

        synthetic_embedding_model,

        config,
    )

    return retriever.retrieve(

        synthetic_document_id,

        QUESTION,
    )


@pytest.fixture
def partial_coverage(
    requirements,
    restricted_retrieval,
):

    assessor = EvidenceCoverageAssessor(

        FakeLLM(partial_response())
    )

    return assessor.assess(

        QUESTION,

        requirements,

        [
            item.passage
            for item in restricted_retrieval.passages
        ],
    )


def test_recovers_missing_accuracy(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    assessor = EvidenceCoverageAssessor(

        FakeLLM(complete_response())
    )

    expander = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        assessor,

        ExpansionConfig(
            branches_per_requirement=1
        ),
    )

    result = expander.expand(

        restricted_retrieval,

        partial_coverage,
    )

    assert result.initial_coverage.estimated_coverage == 0.5

    assert result.final_coverage.estimated_coverage == 1.0

    assert result.coverage_gain == 0.5

    assert result.recovered_passage_ids == ["P2"]

    assert result.stop_reason == StopReason.ALL_SUPPORTED

    assert result.embedding_calls == 1

    assert result.coverage_llm_calls == 1

    assert len(result.rounds) == 1

    assert result.rounds[0].explored_branch_ids == ["N2"]

    assert result.rounds[0].targeted_requirement_ids == ["R2"]

    assert [
        item.passage.passage_id
        for item in result.passages
    ] == ["P1", "P2"]


def test_sufficient_initial_evidence_skips_expansion(
    synthetic_index,
    synthetic_embedding_model,
    synthetic_document_id,
    requirements,
):

    retrieval = HierarchicalRetriever(

        synthetic_index,

        synthetic_embedding_model,

    ).retrieve(

        synthetic_document_id,

        QUESTION,
    )

    coverage = EvidenceCoverageAssessor(

        FakeLLM(complete_response())

    ).assess(

        QUESTION,

        requirements,

        [
            item.passage
            for item in retrieval.passages
        ],
    )

    llm = FakeLLM()

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(llm),

    ).expand(
        retrieval,
        coverage,
    )

    assert result.stop_reason == StopReason.ALL_SUPPORTED

    assert not result.expansion_performed

    assert result.similarity_evaluations == 0

    assert result.embedding_calls == 0

    assert result.coverage_llm_calls == 0

    assert llm.prompts == []


def test_no_candidates(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    retrieval = replace(

        restricted_retrieval,

        pruned_branch_ids=[],

        depth_limited_node_ids=[],

        result_limited_leaf_ids=[],
    )

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(FakeLLM()),

    ).expand(
        retrieval,
        partial_coverage,
    )

    assert result.stop_reason == StopReason.NO_CANDIDATES

    assert result.rounds == []

    assert result.final_coverage.estimated_coverage == 0.5


def test_node_budget(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(FakeLLM()),

        ExpansionConfig(
            max_node_evaluations=1
        ),

    ).expand(

        restricted_retrieval,

        partial_coverage,
    )

    assert result.similarity_evaluations == 1

    assert result.stop_reason == StopReason.NODE_BUDGET

    assert result.recovered_passage_ids == []


def test_no_progress(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    retrieval = replace(

        restricted_retrieval,

        pruned_branch_ids=["N4"],
    )

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(FakeLLM()),

    ).expand(

        retrieval,

        partial_coverage,
    )

    assert result.stop_reason == StopReason.NO_PROGRESS

    assert result.recovered_passage_ids == []

    assert result.coverage_llm_calls == 0


def test_initial_context_budget(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    limit = evidence_char_count(
        restricted_retrieval.passages
    )

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(FakeLLM()),

        ExpansionConfig(
            max_context_chars=limit
        ),

    ).expand(

        restricted_retrieval,

        partial_coverage,
    )

    assert result.stop_reason == StopReason.CONTEXT_BUDGET

    assert result.embedding_calls == 0

    assert result.rounds == []


def test_recovered_passage_exceeds_context_budget(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    limit = evidence_char_count(
        restricted_retrieval.passages
    ) + 1

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(FakeLLM()),

        ExpansionConfig(
            max_context_chars=limit,
            branches_per_requirement=1,
        ),

    ).expand(

        restricted_retrieval,

        partial_coverage,
    )

    assert result.stop_reason == StopReason.CONTEXT_BUDGET

    assert result.recovered_passage_ids == []

    assert result.coverage_llm_calls == 0


def test_max_rounds(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(
            FakeLLM(partial_response())
        ),

        ExpansionConfig(

            max_rounds=1,

            branches_per_requirement=1,
        ),

    ).expand(

        restricted_retrieval,

        partial_coverage,
    )

    assert result.stop_reason == StopReason.MAX_ROUNDS

    assert result.recovered_passage_ids == ["P2"]

    assert result.final_coverage.estimated_coverage == 0.5


def test_passage_budget(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(
            FakeLLM(partial_response())
        ),

        ExpansionConfig(
            max_new_passages=1
        ),

    ).expand(

        restricted_retrieval,

        partial_coverage,
    )

    assert result.stop_reason == StopReason.PASSAGE_BUDGET

    assert len(result.recovered_passage_ids) == 1


def test_two_rounds_and_embedding_cache(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    llm = FakeLLM(

        partial_response(),

        complete_response(),
    )

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(llm),

        ExpansionConfig(

            max_rounds=2,

            branches_per_requirement=1,
        ),

    ).expand(

        restricted_retrieval,

        partial_coverage,
    )

    assert len(result.rounds) == 2

    assert result.embedding_calls == 1

    assert result.coverage_llm_calls == 2

    assert result.stop_reason == StopReason.ALL_SUPPORTED

    assert result.recovered_passage_ids == ["P2", "P3"]


def test_coverage_must_match_evidence(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    retrieval = replace(

        restricted_retrieval,

        passages=[],
    )

    expander = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(FakeLLM()),
    )

    with pytest.raises(ValueError):

        expander.expand(
            retrieval,
            partial_coverage,
        )


def test_initial_evidence_not_modified(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    original = list(
        restricted_retrieval.passages
    )

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(
            FakeLLM(complete_response())
        ),

        ExpansionConfig(
            branches_per_requirement=1
        ),

    ).expand(

        restricted_retrieval,

        partial_coverage,
    )

    assert restricted_retrieval.passages == original

    assert result.passages[0] == original[0]


def test_all_similarity_evaluations_counted(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    partial_coverage,
):

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(
            FakeLLM(complete_response())
        ),

        ExpansionConfig(
            branches_per_requirement=1
        ),

    ).expand(

        restricted_retrieval,

        partial_coverage,
    )

    # Two branch comparisons and one child comparison.
    assert result.similarity_evaluations == 3

    assert result.rounds[0].similarity_evaluations == 3


def test_uncertain_requirement_is_targeted(
    synthetic_index,
    synthetic_embedding_model,
    restricted_retrieval,
    requirements,
):

    response = make_response(

        "supported", ["P1"],

        "uncertain", [],
    )

    coverage = EvidenceCoverageAssessor(

        FakeLLM(response)

    ).assess(

        QUESTION,

        requirements,

        [
            item.passage
            for item in restricted_retrieval.passages
        ],
    )

    result = AdaptiveExpander(

        synthetic_index,

        synthetic_embedding_model,

        EvidenceCoverageAssessor(
            FakeLLM(complete_response())
        ),

        ExpansionConfig(
            branches_per_requirement=1
        ),

    ).expand(

        restricted_retrieval,

        coverage,
    )

    assert result.recovered_passage_ids == ["P2"]

    assert result.final_coverage.all_supported


@pytest.mark.parametrize(
    "parameters",
    [
        {"max_rounds": 0},
        {"branches_per_requirement": 0},
        {"children_per_node": 0},
        {"max_node_evaluations": 0},
        {"max_new_passages": 0},
        {"max_context_chars": 0},
        {"min_branch_score": 1.5},
    ],
)
def test_invalid_config(parameters):

    with pytest.raises(ValueError):

        ExpansionConfig(**parameters)
