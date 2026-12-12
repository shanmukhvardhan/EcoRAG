"""Generate the reproducible EcoRAG synthetic index fixture."""

import hashlib
from pathlib import Path

from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
    BenchmarkSourceSpan,
    EmbeddingConfig,
    IndexManifest,
    SourceType,
    StructureCase,
    NodeType,
    StructureOrigin,
)

from ecorag.core.validation import SUPPORTED_SCHEMA_VERSION
from ecorag.core.serialization import save_index_json


DOCUMENT_ID = "SYN001"
DOCUMENT_TITLE = "Synthetic Research Paper"

OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "synthetic_paper.json"
)


def build_synthetic_data() -> dict:
    """Construct deterministic synthetic document records."""

    source_units = {
        "U1": "The model was trained for 20 epochs.",
        "U2": "The model achieved 92% accuracy.",
        "U3": "The study used a small dataset.",
    }

    source_text = "\n\n".join(source_units.values())

    content_hash = hashlib.sha256(
        source_text.encode("utf-8")
    ).hexdigest()

    document = Document(
        document_id=DOCUMENT_ID,
        version="1",
        content_hash=content_hash,
        root_id="N0",
        title=DOCUMENT_TITLE,
        source_name="synthetic_paper",
        source_type=SourceType.SYNTHETIC,
        structure_case=StructureCase.B,
        source_metadata={
            "synthetic": True,
            "fixture_version": "1",
        },
    )

    root = Node(
        node_id="N0",
        document_id=DOCUMENT_ID,
        parent_id=None,
        depth=0,
        heading_level=None,
        local_title=DOCUMENT_TITLE,
        title_path=[DOCUMENT_TITLE],
        order_index=0,
        node_type=NodeType.ROOT,
        structure_origin=StructureOrigin.SYNTHETIC,
        children_ids=["N1", "N2", "N3"],
        summary=(
            "Research methodology, evaluation results "
            "and study limitations."
        ),
        key_points=[
            "20 training epochs",
            "92% accuracy",
            "Small dataset",
        ],
    )

    specifications = [
        {
            "section_id": "N1",
            "leaf_id": "N4",
            "section_title": "Methodology",
            "leaf_title": "Training chunk",
            "summary": "Model training procedure.",
            "key_point": "20 epochs",
            "passage_id": "P1",
            "source_unit_id": "U1",
            "order_index": 0,
            "embedding": [1.0, 0.0, 0.0],
        },
        {
            "section_id": "N2",
            "leaf_id": "N5",
            "section_title": "Results",
            "leaf_title": "Accuracy chunk",
            "summary": "Model evaluation results.",
            "key_point": "92% accuracy",
            "passage_id": "P2",
            "source_unit_id": "U2",
            "order_index": 1,
            "embedding": [0.0, 1.0, 0.0],
        },
        {
            "section_id": "N3",
            "leaf_id": "N6",
            "section_title": "Limitations",
            "leaf_title": "Dataset chunk",
            "summary": "Study limitations.",
            "key_point": "Small dataset",
            "passage_id": "P3",
            "source_unit_id": "U3",
            "order_index": 2,
            "embedding": [0.0, 0.0, 1.0],
        },
    ]

    nodes = {"N0": root}
    passages = {}

    embeddings = {
        "N0": [0.8, 0.6, 0.0],
    }

    for spec in specifications:
        section_path = [
            DOCUMENT_TITLE,
            spec["section_title"],
        ]

        section = Node(
            node_id=spec["section_id"],
            document_id=DOCUMENT_ID,
            parent_id="N0",
            depth=1,
            heading_level=1,
            local_title=spec["section_title"],
            title_path=section_path.copy(),
            order_index=spec["order_index"],
            node_type=NodeType.SECTION,
            structure_origin=StructureOrigin.EXPLICIT,
            children_ids=[spec["leaf_id"]],
            summary=spec["summary"],
            key_points=[spec["key_point"]],
        )

        leaf = Node(
            node_id=spec["leaf_id"],
            document_id=DOCUMENT_ID,
            parent_id=section.node_id,
            depth=2,
            heading_level=None,
            local_title=spec["leaf_title"],
            title_path=section_path + [
                spec["leaf_title"]
            ],
            order_index=0,
            node_type=NodeType.CONTENT_CHUNK,
            structure_origin=StructureOrigin.SEMANTIC_SPLIT,
            summary=spec["summary"],
            key_points=[spec["key_point"]],
        )

        source_unit_id = spec["source_unit_id"]
        original_text = source_units[source_unit_id]

        passage = Passage(
            passage_id=spec["passage_id"],
            document_id=DOCUMENT_ID,
            node_id=leaf.node_id,
            original_text=original_text,
            normalized_text=original_text,
            section_path=section_path.copy(),
            source_spans=[
                BenchmarkSourceSpan(
                    source_unit_id=source_unit_id,
                    char_start=0,
                    char_end=len(original_text),
                    paragraph_id=source_unit_id,
                    section_id=section.node_id,
                )
            ],
            order_index=0,
        )

        nodes[section.node_id] = section
        nodes[leaf.node_id] = leaf

        passages[passage.passage_id] = passage

        embeddings[section.node_id] = (
            spec["embedding"].copy()
        )

        embeddings[leaf.node_id] = (
            spec["embedding"].copy()
        )

    config = EmbeddingConfig(
        model_name="synthetic-embedding",
        model_revision="v1",
        dimension=3,
        normalized=True,
        representation_version="node-semantic-v1",
        dtype="float32",
    )

    manifest = IndexManifest(
        schema_version=SUPPORTED_SCHEMA_VERSION,
        document_id=DOCUMENT_ID,
        document_version=document.version,
        embedding_config=config,
    )

    return {
        "document": document,
        "nodes": nodes,
        "passages": passages,
        "embeddings": embeddings,
        "manifest": manifest,
    }


def main() -> None:
    data = build_synthetic_data()

    save_index_json(
        OUTPUT_PATH,
        **data,
    )

    print(f"Fixture created: {OUTPUT_PATH}")
    print(f"Document: {data['document'].document_id}")
    print(f"Nodes: {len(data['nodes'])}")
    print(f"Passages: {len(data['passages'])}")
    print(f"Embeddings: {len(data['embeddings'])}")


if __name__ == "__main__":
    main()
