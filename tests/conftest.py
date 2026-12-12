"""Shared pytest fixtures for EcoRAG."""

from pathlib import Path

import pytest

from ecorag.core.schemas import EmbeddingConfig
from ecorag.core.serialization import load_index_json
from ecorag.storage.in_memory import InMemoryDocumentIndex


SYNTHETIC_DOCUMENT_ID = "SYN001"

SYNTHETIC_FIXTURE_PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "synthetic_paper.json"
)


class SyntheticEmbeddingModel:
    """Deterministic embedding stub for integration testing."""

    def __init__(self):
        self._config = EmbeddingConfig(
            model_name="synthetic-embedding",
            model_revision="v1",
            dimension=3,
            normalized=True,
            representation_version="node-semantic-v1",
            dtype="float32",
        )

        self._vectors = {
            "Methodology": [1.0, 0.0, 0.0],
            "Results": [0.0, 1.0, 0.0],
            "Limitations": [0.0, 0.0, 1.0],

            "How many epochs?": [
                1.0, 0.0, 0.0
            ],

            "What accuracy was achieved?": [
                0.0, 1.0, 0.0
            ],

            "What were the limitations?": [
                0.0, 0.0, 1.0
            ],

            "How many epochs and what accuracy?": [
                0.8, 0.6, 0.0
            ],
        }

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    def embed_query(self, text: str) -> list[float]:
        if text not in self._vectors:
            raise ValueError(
                f"Unknown synthetic input: {text}"
            )

        return self._vectors[text].copy()

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return [
            self.embed_query(text)
            for text in texts
        ]


@pytest.fixture
def synthetic_fixture_path():
    return SYNTHETIC_FIXTURE_PATH


@pytest.fixture
def synthetic_data():
    return load_index_json(
        SYNTHETIC_FIXTURE_PATH
    )


@pytest.fixture
def synthetic_index():
    return InMemoryDocumentIndex.from_json(
        SYNTHETIC_FIXTURE_PATH
    )


@pytest.fixture
def synthetic_embedding_model():
    return SyntheticEmbeddingModel()


@pytest.fixture
def synthetic_document_id():
    return SYNTHETIC_DOCUMENT_ID


@pytest.fixture
def synthetic_source_units():
    """Independent expected source text for provenance tests."""

    return {
        "U1": "The model was trained for 20 epochs.",
        "U2": "The model achieved 92% accuracy.",
        "U3": "The study used a small dataset.",
    }


@pytest.fixture
def synthetic_question_cases():
    """Test-only expected evidence labels.

    These labels must never be passed into retrieval
    or answer generation as runtime information.
    """

    return [
        {
            "question": "How many epochs?",
            "required_passage_ids": {"P1"},
        },
        {
            "question": "What accuracy was achieved?",
            "required_passage_ids": {"P2"},
        },
        {
            "question": "What were the limitations?",
            "required_passage_ids": {"P3"},
        },
        {
            "question": (
                "How many epochs and what accuracy?"
            ),
            "required_passage_ids": {"P1", "P2"},
        },
    ]
