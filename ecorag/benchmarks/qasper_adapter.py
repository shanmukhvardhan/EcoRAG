"""Convert QASPER documents into EcoRag hierarchies."""

import hashlib
import json
from dataclasses import dataclass

from ecorag.core.schemas import (
    Document,
    Node,
    Passage,
    BenchmarkSourceSpan,
    SourceType,
    StructureCase,
    NodeType,
    StructureOrigin,
)

from ecorag.core.validation import (
    validate_hierarchy,
    validate_index_provenance,
)

from ecorag.offline.hierarchy_builder import (
    HierarchyBuildResult,
)

from ecorag.offline.passage_builder import (
    PassageBuildResult,
    split_text_ranges,
)

from ecorag.storage.source_text import (
    InMemorySourceTextResolver,
)


@dataclass(frozen=True)
class BenchmarkSourceUnit:
    source_unit_id: str
    original_text: str
    kind: str
    section_path: tuple[str, ...]


@dataclass(frozen=True)
class QasperAdapterResult:
    document: Document
    hierarchy: HierarchyBuildResult
    passages: PassageBuildResult
    source_units: tuple[BenchmarkSourceUnit, ...]


class QasperDocumentAdapter:

    def adapt(
        self,
        record,
        max_chars=600,
        version="qasper-v0.3",
    ):
        if type(max_chars) is not int or max_chars <= 0:
            raise ValueError("max_chars must be positive.")

        paper_id = record["document_id"]
        document_id = f"qasper:{paper_id}"
        title = record["title"].strip() or paper_id
        root_id = f"{document_id}::root"

        # Explicit whitelist: gold labels never enter the hash.
        content = {
            key: record[key]
            for key in (
                "title",
                "abstract",
                "full_text",
                "figures_and_tables",
            )
        }

        content_hash = hashlib.sha256(
            json.dumps(
                content,
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()

        has_headings = any(
            (section.get("section_name") or "").strip()
            for section in record["full_text"]
        )

        document = Document(
            document_id=document_id,
            version=version,
            content_hash=content_hash,
            root_id=root_id,
            title=title,
            source_name=paper_id,
            source_type=SourceType.BENCHMARK,
            structure_case=(
                StructureCase.B
                if has_headings
                else StructureCase.C
            ),
            page_count=None,
            source_metadata={
                "dataset": "QASPER",
                "dataset_version": "0.3",
                "arxiv_id": paper_id,
            },
        )

        root = Node(
            node_id=root_id,
            document_id=document_id,
            parent_id=None,
            depth=0,
            heading_level=None,
            local_title=title,
            title_path=[title],
            order_index=0,
            node_type=NodeType.ROOT,
            structure_origin=StructureOrigin.SYNTHETIC,
        )

        nodes = [root]
        passages = []
        source_units = []
        unit_to_leaf = {}
        sections = {}

        resolver = InMemorySourceTextResolver()

        def add_node(
            parent,
            node_id,
            local_title,
            node_type,
            origin,
            heading_level=None,
            metadata=None,
        ):
            node = Node(
                node_id=node_id,
                document_id=document_id,
                parent_id=parent.node_id,
                depth=parent.depth + 1,
                heading_level=heading_level,
                local_title=local_title,
                title_path=[
                    *parent.title_path,
                    local_title,
                ],
                order_index=len(nodes),
                node_type=node_type,
                structure_origin=origin,
                metadata=metadata or {},
            )

            parent.children_ids.append(node_id)
            nodes.append(node)

            return node

        def ensure_section(path, explicit_paths):
            parent = root

            for depth in range(1, len(path) + 1):
                prefix = tuple(path[:depth])

                if prefix not in sections:
                    explicit = prefix in explicit_paths

                    sections[prefix] = add_node(
                        parent=parent,
                        node_id=(
                            f"{document_id}::section::"
                            f"{len(sections):04d}"
                        ),
                        local_title=prefix[-1],
                        node_type=NodeType.HEADING,
                        origin=(
                            StructureOrigin.EXPLICIT
                            if explicit
                            else StructureOrigin.SYNTHETIC
                        ),
                        heading_level=depth,
                        metadata={
                            "synthetic_parent": not explicit,
                        },
                    )

                parent = sections[prefix]

            return parent

        def add_source(unit_id, text, kind, path):
            if not isinstance(text, str):
                raise TypeError("Source text must be a string.")

            unit = BenchmarkSourceUnit(
                source_unit_id=unit_id,
                original_text=text,
                kind=kind,
                section_path=tuple(path),
            )

            source_units.append(unit)

            resolver.add_benchmark_unit(
                document_id,
                version,
                unit_id,
                text,
            )

            # Preserve empty source units, but do not
            # create evidence-free hierarchy leaves.
            if not text.strip():
                return

            parent = ensure_section(
                path,
                explicit_paths,
            )

            local_title = " ".join(text.split())[:100]

            leaf = add_node(
                parent=parent,
                node_id=f"{unit_id}::content",
                local_title=local_title,
                node_type=NodeType.CONTENT_CHUNK,
                origin=StructureOrigin.SYNTHETIC,
                metadata={
                    "source_unit_id": unit_id,
                    "source_kind": kind,
                },
            )

            unit_to_leaf[unit_id] = leaf.node_id

            for chunk_index, (start, end) in enumerate(
                split_text_ranges(text, max_chars)
            ):
                chunk = text[start:end]

                if not chunk.strip():
                    continue

                passages.append(
                    Passage(
                        passage_id=(
                            f"{unit_id}::"
                            f"{chunk_index:04d}"
                        ),
                        document_id=document_id,
                        node_id=leaf.node_id,
                        original_text=chunk,
                        section_path=leaf.title_path[:-1],
                        source_spans=[
                            BenchmarkSourceSpan(
                                source_unit_id=unit_id,
                                char_start=start,
                                char_end=end,
                            )
                        ],
                        order_index=len(passages),
                        normalized_text=None,
                    )
                )

        def section_path(section, index):
            raw_name = section.get("section_name") or ""

            parts = tuple(
                part.strip()
                for part in raw_name.split(":::")
                if part.strip()
            )

            return parts or (
                f"Untitled section {index + 1}",
            )

        explicit_paths = {
            section_path(section, index)
            for index, section in enumerate(
                record["full_text"]
            )
            if (section.get("section_name") or "").strip()
        }

        # Abstract.
        add_source(
            f"{document_id}:abstract",
            record["abstract"],
            "abstract",
            ("Abstract",),
        )

        # Original document paragraphs.
        for section_index, section in enumerate(
            record["full_text"]
        ):
            path = section_path(
                section,
                section_index,
            )

            for paragraph_index, text in enumerate(
                section["paragraphs"]
            ):
                unit_id = (
                    f"{document_id}:section:"
                    f"{section_index}:paragraph:"
                    f"{paragraph_index}"
                )

                add_source(
                    unit_id,
                    text,
                    "paragraph",
                    path,
                )

        # Figure and table captions, not image contents.
        for index, item in enumerate(
            record["figures_and_tables"]
        ):
            add_source(
                f"{document_id}:float:{index}",
                item["caption"],
                "caption",
                ("Figures and Tables",),
            )

        if not passages:
            raise ValueError(
                f"No usable evidence in {document_id}."
            )

        validate_hierarchy(
            document,
            {
                node.node_id: node
                for node in nodes
            },
        )

        validate_index_provenance(
            document,
            {
                passage.passage_id: passage
                for passage in passages
            },
            resolver,
        )

        return QasperAdapterResult(
            document=document,
            hierarchy=HierarchyBuildResult(
                root_id=root_id,
                nodes=tuple(nodes),
                block_to_leaf=unit_to_leaf,
            ),
            passages=PassageBuildResult(
                passages=tuple(passages),
                resolver=resolver,
            ),
            source_units=tuple(source_units),
        )