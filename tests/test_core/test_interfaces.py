"""Tests for the EcoRAG shared interface protocols."""

import math

import pytest

from ecorag.core.interfaces import (
    DocumentIndex,
    DocumentIndexWriter,
    EmbeddingModel,
)

from ecorag.core.schemas import EmbeddingConfig


class SyntheticEmbeddingModel:
    """Deterministic embedding stub for interface testing.

    Vectors are manually assigned and do not represent
    actual learned semantic embeddings.
    """

    def __init__(self):
        self._config = EmbeddingConfig(
            model_name="synthetic-embedding",
            model_revision="v1",
            dimension=3,
            normalized=True,
            representation_version="node-semantic-v1",
        )

        self._vectors = {
            "Methodology": [1.0, 0.0, 0.0],
            "Results": [0.0, 1.0, 0.0],
            "Limitations": [0.0, 0.0, 1.0],
            "How many epochs?": [1.0, 0.0, 0.0],
            "What accuracy was achieved?": [
                0.0, 1.0, 0.0
            ],
            "How many epochs and what accuracy?": [
                0.8, 0.6, 0.0
            ],
        }

    @property
    def config(self) -> EmbeddingConfig:
        """Return the synthetic model configuration."""
        return self._config

    def embed_query(self, text: str) -> list[float]:
        """Return the predetermined embedding for a text."""

        if text not in self._vectors:
            raise ValueError(
                f"Unknown synthetic input: {text}"
            )

        return self._vectors[text].copy()

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Return embeddings in the original input order."""

        return [
            self.embed_query(text)
            for text in texts
        ]


def generate_query_embedding(
    query: str,
    model: EmbeddingModel,
) -> list[float]:
    """Demonstrate dependency injection."""

    return model.embed_query(query)


# --------------------------------------------------
# Initial embedding interface tests
# --------------------------------------------------

def test_synthetic_model_protocol():
    model = SyntheticEmbeddingModel()

    assert isinstance(model, EmbeddingModel)


def test_synthetic_model_configuration():
    model = SyntheticEmbeddingModel()

    assert model.config.dimension == 3
    assert model.config.normalized is True
    assert model.config.dtype == "float32"


def test_query_embedding():
    model = SyntheticEmbeddingModel()

    vector = model.embed_query("How many epochs?")

    assert vector == [1.0, 0.0, 0.0]
    assert len(vector) == model.config.dimension


def test_document_embedding_order():
    model = SyntheticEmbeddingModel()

    texts = [
        "Results",
        "Limitations",
        "Methodology",
    ]

    vectors = model.embed_documents(texts)

    assert vectors == [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ]


def test_empty_document_batch():
    model = SyntheticEmbeddingModel()

    assert model.embed_documents([]) == []


def test_embedding_normalization():
    model = SyntheticEmbeddingModel()

    vector = model.embed_query(
        "How many epochs and what accuracy?"
    )

    norm = math.sqrt(
        sum(value ** 2 for value in vector)
    )

    assert math.isclose(
        norm,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-6,
    )


def test_unknown_input_raises_error():
    model = SyntheticEmbeddingModel()

    with pytest.raises(ValueError):
        model.embed_query("Unknown question")


def test_embedding_copy_independence():
    model = SyntheticEmbeddingModel()

    vector = model.embed_query("Methodology")

    vector[0] = 999.0

    restored = model.embed_query("Methodology")

    assert restored == [1.0, 0.0, 0.0]


def test_dependency_injection():
    model = SyntheticEmbeddingModel()

    vector = generate_query_embedding(
        "What accuracy was achieved?",
        model,
    )

    assert vector == [0.0, 1.0, 0.0]


# --------------------------------------------------
# Structural test doubles
# --------------------------------------------------

class StructuralIndex:
    """Test double exposing the complete read interface.

    Used only for structural Protocol checks.
    This is not a functional document index.
    """

    def get_document(self, document_id):
        raise NotImplementedError

    def get_root(self, document_id):
        raise NotImplementedError

    def get_node(self, node_id):
        raise NotImplementedError

    def get_children(self, node_id):
        raise NotImplementedError

    def get_embedding(self, node_id):
        raise NotImplementedError

    def get_passage(self, passage_id):
        raise NotImplementedError

    def get_passages_for_node(self, node_id):
        raise NotImplementedError

    def iter_nodes(self, document_id):
        raise NotImplementedError

    def get_embedding_config(self, document_id):
        raise NotImplementedError

    def get_manifest(self, document_id):
        raise NotImplementedError


class StructuralWriter:
    """Test double exposing the complete write interface.

    Used only for structural Protocol checks.
    This is not a functional index writer.
    """

    def add_document(self, document):
        raise NotImplementedError

    def add_node(self, node):
        raise NotImplementedError

    def add_passage(self, passage):
        raise NotImplementedError

    def add_embedding(self, node_id, embedding):
        raise NotImplementedError

    def set_embedding_config(self, document_id, config):
        raise NotImplementedError

    def set_manifest(self, manifest):
        raise NotImplementedError

    def validate(self, document_id):
        raise NotImplementedError

    def commit(self):
        raise NotImplementedError


# --------------------------------------------------
# DocumentIndex tests
# --------------------------------------------------

def test_document_index_required_methods():
    expected_methods = {
        "get_document",
        "get_root",
        "get_node",
        "get_children",
        "get_embedding",
        "get_passage",
        "get_passages_for_node",
        "iter_nodes",
        "get_embedding_config",
        "get_manifest",
    }

    actual_methods = {
        name
        for name in vars(DocumentIndex)
        if not name.startswith("_")
    }

    assert actual_methods == expected_methods


def test_document_index_structural_compatibility():
    index = StructuralIndex()

    assert isinstance(index, DocumentIndex)


def test_incomplete_document_index():
    class PartialIndex:
        def get_node(self, node_id):
            raise NotImplementedError

    assert not isinstance(
        PartialIndex(),
        DocumentIndex,
    )


def test_document_index_cannot_be_instantiated():
    with pytest.raises(TypeError):
        DocumentIndex()


def test_read_interface_excludes_write_operations():
    write_operations = (
        "add_document",
        "add_node",
        "add_passage",
        "add_embedding",
        "set_embedding_config",
        "set_manifest",
        "validate",
        "commit",
    )

    for operation in write_operations:
        assert not hasattr(DocumentIndex, operation)


# --------------------------------------------------
# DocumentIndexWriter tests
# --------------------------------------------------

def test_writer_required_methods():
    expected_methods = {
        "add_document",
        "add_node",
        "add_passage",
        "add_embedding",
        "set_embedding_config",
        "set_manifest",
        "validate",
        "commit",
    }

    actual_methods = {
        name
        for name in vars(DocumentIndexWriter)
        if not name.startswith("_")
    }

    assert actual_methods == expected_methods


def test_writer_structural_compatibility():
    writer = StructuralWriter()

    assert isinstance(writer, DocumentIndexWriter)


def test_incomplete_writer():
    class PartialWriter:
        def add_document(self, document):
            raise NotImplementedError

    assert not isinstance(
        PartialWriter(),
        DocumentIndexWriter,
    )


def test_writer_cannot_be_instantiated():
    with pytest.raises(TypeError):
        DocumentIndexWriter()


def test_write_interface_excludes_read_operations():
    read_operations = (
        "get_document",
        "get_root",
        "get_node",
        "get_children",
        "get_embedding",
        "get_passage",
        "get_passages_for_node",
        "iter_nodes",
        "get_embedding_config",
        "get_manifest",
    )

    for operation in read_operations:
        assert not hasattr(
            DocumentIndexWriter,
            operation,
        )


# --------------------------------------------------
# EmbeddingModel contract tests
# --------------------------------------------------

def test_embedding_model_required_members():
    expected_members = {
        "config",
        "embed_query",
        "embed_documents",
    }

    actual_members = {
        name
        for name in vars(EmbeddingModel)
        if not name.startswith("_")
    }

    assert actual_members == expected_members


def test_embedding_model_config_property():
    assert isinstance(
        EmbeddingModel.config,
        property,
    )


def test_incomplete_embedding_model():
    class PartialEmbeddingModel:
        def embed_query(self, text):
            return [1.0, 0.0, 0.0]

    assert not isinstance(
        PartialEmbeddingModel(),
        EmbeddingModel,
    )


def test_embedding_model_cannot_be_instantiated():
    with pytest.raises(TypeError):
        EmbeddingModel()


# --------------------------------------------------
# Runtime Protocol limitation tests
# --------------------------------------------------

def test_runtime_check_does_not_guarantee_behaviour():
    index = StructuralIndex()

    assert isinstance(index, DocumentIndex)

    with pytest.raises(NotImplementedError):
        index.get_node("N1")


def test_reader_and_writer_are_distinct_contracts():
    index = StructuralIndex()
    writer = StructuralWriter()

    assert isinstance(index, DocumentIndex)
    assert isinstance(writer, DocumentIndexWriter)

    assert not isinstance(index, DocumentIndexWriter)
    assert not isinstance(writer, DocumentIndex)
