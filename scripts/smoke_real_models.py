
"""Smoke-test actual EcoRAG reasoning and embedding models."""

import json
import math
from pathlib import Path
from time import perf_counter

from ecorag.models.llm_client import OpenAICompatibleLLM

from ecorag.models.embedding_client import (
    OpenAICompatibleEmbeddingModel,
)

from ecorag.core.validation import validate_embedding

from ecorag.storage.in_memory import InMemoryDocumentIndex

from ecorag.online.requirement_decomposer import (
    RequirementDecomposer,
)

from ecorag.online.coverage_assessor import (
    EvidenceCoverageAssessor,
)

from ecorag.online.retrieval_types import RetrievedPassage

from ecorag.online.context_builder import ContextBuilder

from ecorag.online.answer_generator import (
    GroundedAnswerGenerator,
)

from ecorag.online.similarity import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE_URL = "http://127.0.0.1:11434/v1"

QUESTION = "How many epochs and what accuracy?"

BGE_REVISION = (
    "7907646426070047a77226ac3e684fbbe8410524f7b4a74d02"
    "837e43f2146bab"
)


def display_coverage(label, result):

    print(f"\n{label}")
    print("-" * 60)

    for item in result.assessments:

        print("Requirement:", item.requirement_id)
        print("Status:", item.status.value)
        print("Evidence:", item.supporting_passage_ids)
        print("Rationale:", item.rationale)
        print()

    print("Estimated coverage:", result.estimated_coverage)
    print("Attempts:", result.attempts)
    print("Fallback:", result.used_fallback)

    if result.error:
        print("Error:", result.error)


def main():

    started = perf_counter()

    print("=" * 60)
    print("ECORAG - REAL MODEL COMPONENT SMOKE TEST")
    print("=" * 60)

    llm = OpenAICompatibleLLM(
        model_name="qwen2.5:3b",
        base_url=BASE_URL,
        api_key="ollama",
        temperature=0.0,
        timeout=120.0,
    )

    embedding_model = OpenAICompatibleEmbeddingModel(
        model_name="bge-m3:latest",
        model_revision=BGE_REVISION,
        dimension=1024,
        base_url=BASE_URL,
        api_key="ollama",
        batch_size=4,
        normalize=True,
    )

    fixture_path = (
        PROJECT_ROOT
        / "tests"
        / "fixtures"
        / "synthetic_paper.json"
    )

    index = InMemoryDocumentIndex.from_json(
        fixture_path
    )

    p1 = index.get_passage("P1")
    p2 = index.get_passage("P2")
    p3 = index.get_passage("P3")

    print("\nQuestion:", QUESTION)

    # Stage 1: Real requirement decomposition.

    print("\n[1/5] Requirement decomposition")

    decomposer = RequirementDecomposer(llm)

    decomposition = decomposer.decompose(
        QUESTION
    )

    for requirement in decomposition.requirements:

        print("\nID:", requirement.requirement_id)

        print(
            "Component:",
            requirement.question_component,
        )

        print(
            "Focused query:",
            requirement.focused_query,
        )

    print("Attempts:", decomposition.attempts)
    print("Fallback:", decomposition.used_fallback)

    if decomposition.error:
        print("Error:", decomposition.error)

    # Stage 2: Real initial coverage assessment.
    # Deliberately provide only training evidence.

    print("\n[2/5] Initial evidence assessment")

    assessor = EvidenceCoverageAssessor(llm)

    initial = assessor.assess(
        QUESTION,
        decomposition.requirements,
        [p1],
    )

    display_coverage(
        "Initial evidence: P1",
        initial,
    )

    # Stage 3: Real embedding generation.
    # Rank controlled candidate passages.

    print("\n[3/5] Focused embedding verification")

    candidates = [p2, p3]

    vectors = embedding_model.embed_documents(
        [
            passage.original_text
            for passage in candidates
        ]
    )

    for vector in vectors:
        validate_embedding(
            vector,
            embedding_model.config,
        )

    scores = {}

    for requirement in initial.unresolved_requirements:

        query_vector = embedding_model.embed_query(
            requirement.focused_query
        )

        validate_embedding(
            query_vector,
            embedding_model.config,
        )

        print(
            "\nFocused query:",
            requirement.focused_query,
        )

        print("Embedding dimension:", len(query_vector))

        print(
            "L2 norm:",
            math.sqrt(
                sum(x * x for x in query_vector)
            ),
        )

        ranked = sorted(
            [
                (
                    passage.passage_id,
                    cosine_similarity(
                        query_vector,
                        vector,
                    ),
                )
                for passage, vector in zip(
                    candidates,
                    vectors,
                )
            ],
            key=lambda item: item[1],
            reverse=True,
        )

        scores[requirement.requirement_id] = ranked

        for passage_id, score in ranked:
            print(
                f"{passage_id}: {score:.6f}"
            )

    # Stage 4: Supply both relevant evidence passages.
    # This is controlled evidence injection, not automatic
    # hierarchical expansion.

    print("\n[4/5] Reassessment with additional evidence")

    final_coverage = assessor.assess(
        QUESTION,
        decomposition.requirements,
        [p1, p2],
    )

    display_coverage(
        "Combined evidence: P1 and P2",
        final_coverage,
    )

    # Stage 5: Real grounded answer generation.

    print("\n[5/5] Grounded answer generation")

    evidence = [
        RetrievedPassage(
            passage=passage,
            node_id=passage.node_id,
            score=1.0,
        )
        for passage in (p1, p2)
    ]

    context = ContextBuilder().build(
        evidence,
        final_coverage,
    )

    actual_final_coverage = assessor.assess(
        QUESTION,
        decomposition.requirements,
        [
            item.passage
            for item in context.passages
        ],
    )

    generator = GroundedAnswerGenerator(llm)

    answer = generator.generate(
        QUESTION,
        context,
        actual_final_coverage,
    )

    print("\nFinal answer:")
    print(answer.answer)

    print("\nAnswer status:", answer.status.value)
    print("Generation attempts:", answer.attempts)
    print("Generation fallback:", answer.used_fallback)

    print(
        "Citations:",
        [
            citation.passage_id
            for citation in answer.citations
        ],
    )

    print(
        "Unresolved:",
        answer.unresolved_requirement_ids,
    )

    elapsed = perf_counter() - started

    report = {
        "experiment": "real_model_component_smoke",
        "question": QUESTION,
        "llm_model": "qwen2.5:3b",
        "embedding_model": "bge-m3:latest",
        "embedding_revision": BGE_REVISION,
        "embedding_dimension": 1024,
        "requirements": [
            {
                "id": requirement.requirement_id,
                "component": requirement.question_component,
                "focused_query": requirement.focused_query,
            }
            for requirement in decomposition.requirements
        ],
        "decomposition_fallback": (
            decomposition.used_fallback
        ),
        "initial_coverage": initial.estimated_coverage,
        "expanded_coverage": (
            final_coverage.estimated_coverage
        ),
        "final_context_coverage": (
            actual_final_coverage.estimated_coverage
        ),
        "initial_assessment_fallback": (
            initial.used_fallback
        ),
        "expanded_assessment_fallback": (
            final_coverage.used_fallback
        ),
        "final_assessment_fallback": (
            actual_final_coverage.used_fallback
        ),
        "focused_similarity_scores": scores,
        "answer": answer.answer,
        "answer_status": answer.status.value,
        "generation_fallback": answer.used_fallback,
        "citations": [
            citation.passage_id
            for citation in answer.citations
        ],
        "elapsed_seconds": elapsed,
        "controlled_evidence_injection": True,
        "automatic_hierarchical_recovery": False,
    }

    print("\n" + "=" * 60)
    print("EXPERIMENT REPORT")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
