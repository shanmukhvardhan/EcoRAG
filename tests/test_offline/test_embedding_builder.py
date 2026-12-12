
"""Tests for EcoRag node embedding generation."""

import math

import pytest

from ecorag.core.schemas import (
    EmbeddingConfig,
    Node,
    NodeType,
    StructureOrigin,
)

from ecorag.models.embedding_client import (
    OpenAICompatibleEmbeddingModel,
)

from ecorag.offline.embedding_builder import (
    NodeEmbeddingBuilder,
    node_semantic_representation,
)


class FakeEmbeddingModel:
    """Deterministic embedding test double."""

    def __init__(self, dimension=3):
        self._config = EmbeddingConfig(
            model_name="fake-embedding",
            model_revision="test-v1",
            dimension=dimension,
            normalized=True,
            representation_version="ecorag-node-semantic-v1",
        )

    @property
    def config(self):
        return self._config

    def embed_documents(self, texts):
        vectors = []

        for text in texts:
            vector = [0.0] * self.config.dimension
            vector[0] = 1.0
            vectors.append(vector)

        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class FakeEmbeddingAPI:

    def __init__(self, dimension=3):
        self.dimension = dimension
        self.last_input = None

    def create(self, model, input):

        self.last_input = input

        # Return deliberately reversed indexes.
        data = []

        for index, text in enumerate(input):

            vector = [0.0] * self.dimension
            vector[0] = float(index + 1)

            data.append(
                type(
                    "EmbeddingData",
                    (),
                    {
                        "index": index,
                        "embedding": vector,
                    },
                )()
            )

        return type(
            "EmbeddingResponse",
            (),
            {"data": data[::-1]},
        )()


class FakeClient:

    def __init__(self, dimension=3):
        self.embeddings = type(
            "Embeddings",
            (),
            {
                "create": FakeEmbeddingAPI(
                    dimension
                ).create
            },
        )()


def make_node(node_id, title, summary="", points=None):
    return Node(
        node_id=node_id,
        document_id="EMBED001",
        parent_id=None,
        depth=0,
        heading_level=None,
        local_title=title,
        title_path=[title],
        order_index=0,
        node_type=NodeType.ROOT,
        structure_origin=StructureOrigin.SYNTHETIC,
        summary=summary,
        key_points=points or [],
    )


def test_semantic_representation():

    node = make_node(
        "N1",
        "Introduction",
        "This section introduces the research.",
        ["Research objective", "Problem definition"],
    )

    text = node_semantic_representation(node)

    assert "Introduction" in text
    assert "Research objective" in text
    assert "This section introduces the research." in text


def test_title_only_representation():

    node = make_node("N1", "Introduction")

    assert node_semantic_representation(node) == "Introduction"


def test_embedding_generation():

    model = FakeEmbeddingModel()

    nodes = [
        make_node("N1", "Introduction"),
        make_node("N2", "Methodology"),
    ]

    result = NodeEmbeddingBuilder(model).build(nodes)

    assert result.count == 2
    assert len(result.embeddings["N1"]) == 3
    assert len(result.embeddings["N2"]) == 3


def test_embedding_order_preserved():

    model = FakeEmbeddingModel()

    nodes = [
        make_node("N1", "First"),
        make_node("N2", "Second"),
    ]

    result = NodeEmbeddingBuilder(model).build(nodes)

    assert list(result.embeddings) == ["N1", "N2"]


def test_empty_node_collection_rejected():

    with pytest.raises(ValueError):
        NodeEmbeddingBuilder(
            FakeEmbeddingModel()
        ).build([])


def test_duplicate_node_ids_rejected():

    nodes = [
        make_node("N1", "First"),
        make_node("N1", "Second"),
    ]

    with pytest.raises(ValueError):
        NodeEmbeddingBuilder(
            FakeEmbeddingModel()
        ).build(nodes)


def test_invalid_embedding_dimension_rejected():

    class BadModel(FakeEmbeddingModel):

        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

    with pytest.raises(ValueError):
        NodeEmbeddingBuilder(
            BadModel()
        ).build([
            make_node("N1", "Introduction")
        ])


def test_embedding_normalization_checked():

    class BadModel(FakeEmbeddingModel):

        def embed_documents(self, texts):
            return [[2.0, 0.0, 0.0] for _ in texts]

    with pytest.raises(ValueError):
        NodeEmbeddingBuilder(
            BadModel()
        ).build([
            make_node("N1", "Introduction")
        ])


def test_embedding_api_configuration():

    model = OpenAICompatibleEmbeddingModel(
        model_name="bge-m3",
        dimension=3,
        client=FakeClient(3),
    )

    assert model.config.model_name == "bge-m3"
    assert model.config.dimension == 3
    assert model.config.normalized


def test_embedding_api_batch():

    model = OpenAICompatibleEmbeddingModel(
        model_name="bge-m3",
        dimension=3,
        batch_size=2,
        client=FakeClient(3),
    )

    vectors = model.embed_documents([
        "First document",
        "Second document",
        "Third document",
    ])

    assert len(vectors) == 3
    assert all(len(vector) == 3 for vector in vectors)

    assert all(
        math.isclose(
            math.sqrt(sum(value * value for value in vector)),
            1.0,
            abs_tol=1e-6,
        )
        for vector in vectors
    )


def test_empty_embedding_batch():

    model = OpenAICompatibleEmbeddingModel(
        dimension=3,
        client=FakeClient(3),
    )

    assert model.embed_documents([]) == []


def test_zero_vector_rejected():

    model = OpenAICompatibleEmbeddingModel(
        dimension=3,
        client=FakeClient(3),
    )

    with pytest.raises(ValueError):
        model._normalize_vector([0.0, 0.0, 0.0])


def test_invalid_query_rejected():

    model = OpenAICompatibleEmbeddingModel(
        dimension=3,
        client=FakeClient(3),
    )

    with pytest.raises(ValueError):
        model.embed_query("")


def test_invalid_dimension_rejected():

    with pytest.raises(ValueError):
        OpenAICompatibleEmbeddingModel(
            dimension=0,
            client=FakeClient(3),
        )
