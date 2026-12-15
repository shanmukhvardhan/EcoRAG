
"""Tests for EcoRag node embedding generation and API validation."""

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
    NODE_REPRESENTATION_VERSION,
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
            representation_version=NODE_REPRESENTATION_VERSION,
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
    """Fake API returning indexed embedding objects."""

    def __init__(
        self,
        dimension=3,
        response_modifier=None,
    ):
        self.dimension = dimension
        self.last_input = None
        self.response_modifier = response_modifier

    def create(self, model, input):

        self.last_input = input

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

        data = data[::-1]

        if self.response_modifier is not None:
            data = self.response_modifier(data)

        return type(
            "EmbeddingResponse",
            (),
            {"data": data},
        )()


class FakeClient:

    def __init__(
        self,
        dimension=3,
        response_modifier=None,
    ):
        api = FakeEmbeddingAPI(
            dimension,
            response_modifier,
        )

        self.api = api

        self.embeddings = type(
            "Embeddings",
            (),
            {"create": api.create},
        )()


def make_node(
    node_id,
    title,
    summary="",
    points=None,
    title_path=None,
):
    return Node(
        node_id=node_id,
        document_id="EMBED001",
        parent_id=None,
        depth=0,
        heading_level=None,
        local_title=title,
        title_path=title_path or [title],
        order_index=0,
        node_type=NodeType.ROOT,
        structure_origin=StructureOrigin.SYNTHETIC,
        summary=summary,
        key_points=points or [],
    )


def make_api_model(
    dimension=3,
    batch_size=8,
    response_modifier=None,
):
    client = FakeClient(
        dimension,
        response_modifier,
    )

    model = OpenAICompatibleEmbeddingModel(
        model_name="bge-m3",
        model_revision="test-v1",
        dimension=dimension,
        batch_size=batch_size,
        client=client,
    )

    return model, client


# ==================================================
# Semantic representation tests
# ==================================================

def test_semantic_representation():

    node = make_node(
        "N1",
        "Introduction",
        "This section introduces the research.",
        ["Research objective", "Problem definition"],
        ["Research Paper", "Introduction"],
    )

    text = node_semantic_representation(node)

    assert "Research Paper > Introduction" in text
    assert "Research objective" in text
    assert "This section introduces the research." in text


def test_title_path_representation():

    node = make_node(
        "N1",
        "Data Collection",
        title_path=[
            "Research Paper",
            "Methodology",
            "Data Collection",
        ],
    )

    text = node_semantic_representation(node)

    assert text == (
        "Title path: Research Paper > Methodology > Data Collection"
    )


def test_title_only_representation():

    node = make_node("N1", "Introduction")

    assert (
        node_semantic_representation(node)
        == "Title path: Introduction"
    )


def test_same_local_title_different_paths():

    first = make_node(
        "N1",
        "Data Collection",
        title_path=[
            "Research Paper",
            "Methodology",
            "Data Collection",
        ],
    )

    second = make_node(
        "N2",
        "Data Collection",
        title_path=[
            "Research Paper",
            "Results",
            "Data Collection",
        ],
    )

    first_text = node_semantic_representation(first)
    second_text = node_semantic_representation(second)

    assert first.local_title == second.local_title
    assert first_text != second_text

    assert "Methodology" in first_text
    assert "Results" in second_text


def test_empty_title_path_rejected():

    node = make_node("N1", "Introduction")
    node.title_path = []

    with pytest.raises(ValueError, match="title path"):
        node_semantic_representation(node)


def test_representation_version():

    assert NODE_REPRESENTATION_VERSION == (
        "ecorag-node-semantic-v2-title-path"
    )

    assert (
        FakeEmbeddingModel().config.representation_version
        == NODE_REPRESENTATION_VERSION
    )


def test_old_representation_version_rejected():

    model = FakeEmbeddingModel()

    model.config.representation_version = (
        "ecorag-node-semantic-v1"
    )

    with pytest.raises(ValueError, match="representation_version"):
        NodeEmbeddingBuilder(model)


# ==================================================
# Node embedding builder tests
# ==================================================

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


def test_nonfinite_embedding_rejected():

    class BadModel(FakeEmbeddingModel):

        def embed_documents(self, texts):
            return [[float("nan"), 0.0, 0.0] for _ in texts]

    with pytest.raises(ValueError):
        NodeEmbeddingBuilder(
            BadModel()
        ).build([
            make_node("N1", "Introduction")
        ])


def test_embedding_model_wrong_count_rejected():

    class BadModel(FakeEmbeddingModel):

        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0]]

    with pytest.raises(RuntimeError):
        NodeEmbeddingBuilder(
            BadModel()
        ).build([
            make_node("N1", "First"),
            make_node("N2", "Second"),
        ])


# ==================================================
# API configuration and batch tests
# ==================================================

def test_embedding_api_configuration():

    model, client = make_api_model()

    assert model.config.model_name == "bge-m3"
    assert model.config.dimension == 3
    assert model.config.normalized

    assert (
        model.config.representation_version
        == NODE_REPRESENTATION_VERSION
    )


def test_embedding_api_batch():

    model, client = make_api_model(
        batch_size=2,
    )

    vectors = model.embed_documents([
        "First document",
        "Second document",
        "Third document",
    ])

    assert len(vectors) == 3

    assert all(
        len(vector) == 3
        for vector in vectors
    )

    assert all(
        math.isclose(
            math.sqrt(sum(value * value for value in vector)),
            1.0,
            abs_tol=1e-6,
        )
        for vector in vectors
    )


def test_api_response_order_restored():

    model, client = make_api_model()

    vectors = model.embed_documents([
        "First document",
        "Second document",
        "Third document",
    ])

    assert vectors[0][0] == pytest.approx(1.0)
    assert vectors[1][0] == pytest.approx(1.0)
    assert vectors[2][0] == pytest.approx(1.0)


def test_empty_embedding_batch():

    model, client = make_api_model()

    assert model.embed_documents([]) == []


def test_zero_vector_rejected():

    model, client = make_api_model()

    with pytest.raises(ValueError):
        model._normalize_vector([0.0, 0.0, 0.0])


def test_invalid_query_rejected():

    model, client = make_api_model()

    with pytest.raises(ValueError):
        model.embed_query("")


def test_invalid_dimension_rejected():

    with pytest.raises(ValueError):
        OpenAICompatibleEmbeddingModel(
            dimension=0,
            client=FakeClient(3),
        )


# ==================================================
# API response index validation tests
# ==================================================

def test_duplicate_response_index_rejected():

    def modify(data):
        data[1].index = data[0].index
        return data

    model, client = make_api_model(
        response_modifier=modify,
    )

    with pytest.raises(RuntimeError, match="Duplicate"):
        model.embed_documents([
            "First",
            "Second",
        ])


def test_missing_response_index_rejected():

    def modify(data):
        data.pop()
        return data

    model, client = make_api_model(
        response_modifier=modify,
    )

    with pytest.raises(RuntimeError):
        model.embed_documents([
            "First",
            "Second",
        ])


def test_out_of_range_response_index_rejected():

    def modify(data):
        data[0].index = 99
        return data

    model, client = make_api_model(
        response_modifier=modify,
    )

    with pytest.raises(RuntimeError, match="out of range"):
        model.embed_documents([
            "First",
            "Second",
        ])


def test_negative_response_index_rejected():

    def modify(data):
        data[0].index = -1
        return data

    model, client = make_api_model(
        response_modifier=modify,
    )

    with pytest.raises(RuntimeError, match="out of range"):
        model.embed_documents([
            "First",
            "Second",
        ])


def test_noninteger_response_index_rejected():

    def modify(data):
        data[0].index = "0"
        return data

    model, client = make_api_model(
        response_modifier=modify,
    )

    with pytest.raises(RuntimeError, match="invalid index"):
        model.embed_documents([
            "First",
            "Second",
        ])


def test_boolean_response_index_rejected():

    def modify(data):
        data[0].index = True
        return data

    model, client = make_api_model(
        response_modifier=modify,
    )

    with pytest.raises(RuntimeError, match="invalid index"):
        model.embed_documents([
            "First",
            "Second",
        ])


def test_nonfinite_api_embedding_rejected():

    def modify(data):
        data[0].embedding = [
            float("nan"),
            0.0,
            0.0,
        ]
        return data

    model, client = make_api_model(
        response_modifier=modify,
    )

    with pytest.raises(ValueError, match="non-finite"):
        model.embed_documents([
            "First",
            "Second",
        ])


def test_api_response_dimension_rejected():

    model, client = make_api_model(
        dimension=3,
    )

    model._config.dimension = 4

    with pytest.raises(ValueError, match="Expected 4 dimensions"):
        model.embed_documents([
            "First",
        ])


def test_empty_api_response_data_rejected():

    def modify(data):
        return []

    model, client = make_api_model(
        response_modifier=modify,
    )

    with pytest.raises(RuntimeError):
        model.embed_documents([
            "First",
        ])


def test_api_normalization_can_be_disabled():

    client = FakeClient(3)

    model = OpenAICompatibleEmbeddingModel(
        model_name="bge-m3",
        dimension=3,
        normalize=False,
        client=client,
    )

    vector = model._normalize_vector([
        2.0,
        0.0,
        0.0,
    ])

    assert vector == [2.0, 0.0, 0.0]
    assert model.config.normalized is False
