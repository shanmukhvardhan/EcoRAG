
"""Tests for transactional offline index construction."""

from copy import deepcopy

import pytest

from ecorag.core.schemas import EmbeddingConfig

from ecorag.core.validation import (
    SUPPORTED_SCHEMA_VERSION,
)

from ecorag.offline.embedding_builder import (
    EmbeddingBuildResult,
)

from ecorag.offline.index_builder import (
    IndexBuilder,
    IndexBuildResult,
)

from ecorag.storage.source_text import (
    InMemorySourceTextResolver,
)


class FakeEmbeddingModel:
    """Embedding model using the existing synthetic fixture config."""

    def __init__(self, config):
        self._config = config

    @property
    def config(self):
        return self._config

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [
            [1.0, 0.0, 0.0]
            for _ in texts
        ]


@pytest.fixture
def valid_index_inputs(
    synthetic_data,
    synthetic_source_units,
):
    """Prepare a complete synthetic index and source resolver."""

    data = deepcopy(synthetic_data)

    document = data["document"]
    nodes = list(data["nodes"].values())
    passages = list(data["passages"].values())

    config = data["manifest"].embedding_config

    model = FakeEmbeddingModel(config)

    embedding_result = EmbeddingBuildResult(
        embeddings=deepcopy(data["embeddings"]),
        model_config=config,
    )

    resolver = InMemorySourceTextResolver()

    for unit_id, text in synthetic_source_units.items():
        resolver.add_benchmark_unit(
            document.document_id,
            document.version,
            unit_id,
            text,
        )

    return (
        document,
        nodes,
        passages,
        embedding_result,
        model,
        resolver,
    )


def test_build_complete_index(valid_index_inputs):

    result = IndexBuilder().build(
        *valid_index_inputs
    )

    assert isinstance(result, IndexBuildResult)

    assert result.node_count == 7
    assert result.passage_count == 3
    assert result.embedding_count == 7


def test_index_root_is_accessible(valid_index_inputs):

    result = IndexBuilder().build(
        *valid_index_inputs
    )

    assert result.root.node_id == (
        result.index.get_document(
            result.document_id
        ).root_id
    )


def test_manifest_uses_supported_schema_version(
    valid_index_inputs,
):

    result = IndexBuilder().build(
        *valid_index_inputs
    )

    assert (
        result.manifest.schema_version
        == SUPPORTED_SCHEMA_VERSION
    )


def test_every_node_has_embedding(valid_index_inputs):

    result = IndexBuilder().build(
        *valid_index_inputs
    )

    nodes = list(
        result.index.iter_nodes(
            result.document_id
        )
    )

    assert len(nodes) == result.embedding_count

    for node in nodes:
        vector = result.index.get_embedding(
            node.node_id
        )

        assert len(vector) == (
            result.manifest.embedding_config.dimension
        )


def test_every_leaf_owns_evidence(valid_index_inputs):

    result = IndexBuilder().build(
        *valid_index_inputs
    )

    for node in result.index.iter_nodes(
        result.document_id
    ):

        if node.is_leaf:
            assert result.index.get_passages_for_node(
                node.node_id
            )


def test_internal_nodes_do_not_own_passages(
    valid_index_inputs,
):

    result = IndexBuilder().build(
        *valid_index_inputs
    )

    for node in result.index.iter_nodes(
        result.document_id
    ):

        if not node.is_leaf:
            assert result.index.get_passages_for_node(
                node.node_id
            ) == []


def test_duplicate_node_id_rejected(valid_index_inputs):

    (
        document,
        nodes,
        passages,
        embeddings,
        model,
        resolver,
    ) = valid_index_inputs

    nodes.append(deepcopy(nodes[0]))

    with pytest.raises(ValueError, match="Duplicate node ID"):

        IndexBuilder().build(
            document,
            nodes,
            passages,
            embeddings,
            model,
            resolver,
        )


def test_duplicate_passage_id_rejected(valid_index_inputs):

    (
        document,
        nodes,
        passages,
        embeddings,
        model,
        resolver,
    ) = valid_index_inputs

    passages.append(deepcopy(passages[0]))

    with pytest.raises(
        ValueError,
        match="Duplicate passage ID",
    ):

        IndexBuilder().build(
            document,
            nodes,
            passages,
            embeddings,
            model,
            resolver,
        )


def test_missing_embedding_rejected(valid_index_inputs):

    (
        document,
        nodes,
        passages,
        embedding_result,
        model,
        resolver,
    ) = valid_index_inputs

    corrupted = deepcopy(
        embedding_result.embeddings
    )

    corrupted.pop(next(iter(corrupted)))

    invalid_result = EmbeddingBuildResult(
        embeddings=corrupted,
        model_config=embedding_result.model_config,
    )

    with pytest.raises(ValueError, match="Embedding coverage"):

        IndexBuilder().build(
            document,
            nodes,
            passages,
            invalid_result,
            model,
            resolver,
        )


def test_missing_leaf_evidence_rejected(valid_index_inputs):

    (
        document,
        nodes,
        passages,
        embeddings,
        model,
        resolver,
    ) = valid_index_inputs

    leaf = next(
        node for node in nodes
        if node.is_leaf
    )

    invalid_passages = [
        passage
        for passage in passages
        if passage.node_id != leaf.node_id
    ]

    with pytest.raises(ValueError, match="no evidence"):

        IndexBuilder().build(
            document,
            nodes,
            invalid_passages,
            embeddings,
            model,
            resolver,
        )


def test_wrong_passage_owner_rejected(valid_index_inputs):

    (
        document,
        nodes,
        passages,
        embeddings,
        model,
        resolver,
    ) = valid_index_inputs

    invalid_passages = deepcopy(passages)

    internal_node = next(
        node for node in nodes
        if not node.is_leaf
    )

    # Preserve all existing leaf-owned passages.
    # Add a separate invalid passage assigned to an internal node.
    invalid_passage = deepcopy(passages[0])

    invalid_passage.passage_id = "P_INTERNAL_INVALID"
    invalid_passage.node_id = internal_node.node_id

    invalid_passages.append(invalid_passage)

    with pytest.raises(
        ValueError,
        match="internal node",
    ):

        IndexBuilder().build(
            document,
            nodes,
            invalid_passages,
            embeddings,
            model,
            resolver,
        )


def test_invalid_source_evidence_rejected(valid_index_inputs):

    (
        document,
        nodes,
        passages,
        embeddings,
        model,
        resolver,
    ) = valid_index_inputs

    invalid_passages = deepcopy(passages)

    invalid_passages[0].original_text = "Corrupted evidence"

    with pytest.raises(Exception):

        IndexBuilder().build(
            document,
            nodes,
            invalid_passages,
            embeddings,
            model,
            resolver,
        )


def test_invalid_model_configuration_rejected(valid_index_inputs):

    (
        document,
        nodes,
        passages,
        embeddings,
        model,
        resolver,
    ) = valid_index_inputs

    incompatible = EmbeddingConfig(
        model_name="different-model",
        model_revision="v1",
        dimension=3,
        normalized=True,
        representation_version="different-version",
    )

    invalid_model = FakeEmbeddingModel(incompatible)

    with pytest.raises(Exception):

        IndexBuilder().build(
            document,
            nodes,
            passages,
            embeddings,
            invalid_model,
            resolver,
        )


def test_failed_build_does_not_publish_index(valid_index_inputs):

    (
        document,
        nodes,
        passages,
        embeddings,
        model,
        resolver,
    ) = valid_index_inputs

    invalid_passages = deepcopy(passages)

    invalid_passages[0].original_text = "Corrupted"

    with pytest.raises(Exception):

        IndexBuilder().build(
            document,
            nodes,
            invalid_passages,
            embeddings,
            model,
            resolver,
        )
