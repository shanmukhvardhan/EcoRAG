
"""End-to-end offline PDF processing pipeline for EcoRag."""

from dataclasses import dataclass
from pathlib import Path
import hashlib

from ecorag.core.schemas import (
    Document,
    SourceType,
)

from ecorag.core.interfaces import EmbeddingModel

from ecorag.models.llm_client import TextGenerator

from ecorag.offline.pdf_extractor import (
    PDFExtractor,
    PDFExtractionResult,
)

from ecorag.offline.pdf_provenance import (
    register_pdf_source_blocks,
    build_pdf_source_metadata,
)

from ecorag.offline.structure_detector import (
    StructureAssessment,
    assess_document_structure,
)

from ecorag.offline.hierarchy_builder import (
    HierarchyBuildResult,
    build_document_hierarchy,
)

from ecorag.offline.passage_builder import (
    PassageBuildResult,
    build_passages,
)

from ecorag.offline.recursive_splitter import (
    RecursiveSplitResult,
    recursively_split_hierarchy,
)

from ecorag.offline.semantic_enricher import (
    SemanticEnrichmentResult,
    SemanticEnricher,
)

from ecorag.offline.embedding_builder import (
    EmbeddingBuildResult,
    NodeEmbeddingBuilder,
)

from ecorag.offline.index_builder import (
    IndexBuilder,
    IndexBuildResult,
)

from ecorag.storage.source_text import (
    InMemorySourceTextResolver,
)


@dataclass(frozen=True)
class OfflinePipelineResult:
    """Complete result of offline PDF processing."""

    document: Document
    extraction: PDFExtractionResult
    assessment: StructureAssessment
    hierarchy: HierarchyBuildResult
    passages: PassageBuildResult
    recursive_split: RecursiveSplitResult
    enrichment: SemanticEnrichmentResult
    embeddings: EmbeddingBuildResult
    index_result: IndexBuildResult
    source_resolver: InMemorySourceTextResolver

    @property
    def index(self):
        return self.index_result.index

    @property
    def node_count(self) -> int:
        return self.index_result.node_count

    @property
    def passage_count(self) -> int:
        return self.index_result.passage_count

    @property
    def embedding_count(self) -> int:
        return self.index_result.embedding_count


class OfflinePipeline:
    """Orchestrate the complete EcoRag offline pipeline."""

    def __init__(
        self,
        llm: TextGenerator,
        embedding_model: EmbeddingModel,
        *,
        pdf_extractor: PDFExtractor | None = None,
        passage_max_chars: int = 1200,
        recursive_max_chars: int = 1200,
        embedding_batch_size: int = 8,
        enrichment_max_tokens: int = 1200,
        password: str | None = None,
    ):
        if llm is None:
            raise ValueError("An LLM is required.")

        if embedding_model is None:
            raise ValueError("An embedding model is required.")

        if type(passage_max_chars) is not int or passage_max_chars <= 0:
            raise ValueError("passage_max_chars must be positive.")

        if type(recursive_max_chars) is not int or recursive_max_chars <= 0:
            raise ValueError("recursive_max_chars must be positive.")

        if type(embedding_batch_size) is not int or embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be positive.")

        if type(enrichment_max_tokens) is not int or enrichment_max_tokens <= 0:
            raise ValueError("enrichment_max_tokens must be positive.")

        self.llm = llm
        self.embedding_model = embedding_model

        self.pdf_extractor = (
            pdf_extractor
            if pdf_extractor is not None
            else PDFExtractor()
        )

        self.passage_max_chars = passage_max_chars
        self.recursive_max_chars = recursive_max_chars
        self.embedding_batch_size = embedding_batch_size
        self.enrichment_max_tokens = enrichment_max_tokens
        self.password = password

    @staticmethod
    def _calculate_content_hash(path: Path) -> str:
        """Calculate SHA-256 of the original PDF bytes."""

        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def process_pdf(
        self,
        pdf_path: str | Path,
        document_id: str,
        document_version: str,
        *,
        title: str | None = None,
    ) -> OfflinePipelineResult:
        """Process a PDF and produce a validated in-memory index."""

        path = Path(pdf_path).expanduser().resolve()

        if not path.exists():
            raise FileNotFoundError(path)

        if not path.is_file():
            raise ValueError(f"Not a PDF file: {path}")

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be nonempty.")

        if (
            not isinstance(document_version, str)
            or not document_version.strip()
        ):
            raise ValueError("document_version must be nonempty.")

        # A1: PDF extraction.
        extraction = self.pdf_extractor.extract(
            path,
            password=self.password,
        )

        # A3: Structure assessment.
        assessment = assess_document_structure(
            path,
            extraction,
        )

        # Construct the complete document identity.
        document_title = (
            title.strip()
            if isinstance(title, str) and title.strip()
            else extraction.title
        )

        document = Document(
            document_id=document_id,
            version=document_version,
            content_hash=self._calculate_content_hash(path),
            root_id=f"{document_id}::root",
            title=document_title,
            source_name=path.name,
            source_type=SourceType.PDF,
            structure_case=assessment.structure_case,
            page_count=extraction.page_count,
            source_metadata=build_pdf_source_metadata(
                extraction
            ),
        )

        # A2: Register original extracted source blocks.
        registered_resolver = InMemorySourceTextResolver()

        register_pdf_source_blocks(
            extraction,
            document_id,
            document_version,
            registered_resolver,
        )

        # A4: Build initial hierarchy.
        hierarchy = build_document_hierarchy(
            document,
            extraction,
            assessment,
        )

        # A4: Build original evidence passages.
        passage_result = build_passages(
            document,
            extraction,
            hierarchy,
            max_chars=self.passage_max_chars,
        )

        # Verify that passage construction preserved original blocks.
        for block in extraction.text_blocks:

            original = registered_resolver.get_pdf_block_text(
                document_id,
                document_version,
                block.page_index,
                block.block_id,
            )

            reconstructed_source = (
                passage_result.resolver.get_pdf_block_text(
                    document_id,
                    document_version,
                    block.page_index,
                    block.block_id,
                )
            )

            if original != reconstructed_source:
                raise RuntimeError(
                    f"Source registration mismatch: {block.block_id}"
                )

        # Recursive splitting.
        recursive_result = recursively_split_hierarchy(
            document,
            hierarchy,
            passage_result,
            max_chars=self.recursive_max_chars,
        )

        # A5: Bottom-up semantic enrichment.
        enrichment = SemanticEnricher(
            self.llm,
            max_tokens=self.enrichment_max_tokens,
        ).enrich(
            document,
            recursive_result.nodes,
            recursive_result.passages,
        )

        # A6: Generate embeddings for every enriched node.
        embedding_result = NodeEmbeddingBuilder(
            self.embedding_model,
            batch_size=self.embedding_batch_size,
        ).build(
            list(enrichment.nodes)
        )

        # A7.1: Validate and publish the index.
        index_result = IndexBuilder().build(
            document=document,
            nodes=enrichment.nodes,
            passages=recursive_result.passages,
            embedding_result=embedding_result,
            embedding_model=self.embedding_model,
            resolver=recursive_result.resolver,
        )

        return OfflinePipelineResult(
            document=document,
            extraction=extraction,
            assessment=assessment,
            hierarchy=hierarchy,
            passages=passage_result,
            recursive_split=recursive_result,
            enrichment=enrichment,
            embeddings=embedding_result,
            index_result=index_result,
            source_resolver=recursive_result.resolver,
        )
