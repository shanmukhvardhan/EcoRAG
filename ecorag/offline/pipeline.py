
"""End-to-end offline PDF processing pipeline for EcoRag.

Supports:
- PDF extraction and source registration.
- Case A, B and C structure assessment.
- Optional Case C semantic hierarchy induction.
- Original evidence passage construction.
- Recursive hierarchy splitting.
- Bounded bottom-up semantic enrichment.
- Node embedding generation.
- Validated index construction.
"""

from dataclasses import dataclass
from pathlib import Path
import hashlib

from ecorag.core.schemas import (
    Document,
    SourceType,
    StructureCase,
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

from ecorag.offline.semantic_segmenter import (
    SemanticSegmenter,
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
        enable_case_c_induction: bool = False,
        semantic_segmenter: SemanticSegmenter | None = None,
    ):
        if llm is None:
            raise ValueError("An LLM is required.")

        if embedding_model is None:
            raise ValueError("An embedding model is required.")

        if (
            type(passage_max_chars) is not int
            or passage_max_chars <= 0
        ):
            raise ValueError(
                "passage_max_chars must be positive."
            )

        if (
            type(recursive_max_chars) is not int
            or recursive_max_chars <= 0
        ):
            raise ValueError(
                "recursive_max_chars must be positive."
            )

        if (
            type(embedding_batch_size) is not int
            or embedding_batch_size <= 0
        ):
            raise ValueError(
                "embedding_batch_size must be positive."
            )

        if (
            type(enrichment_max_tokens) is not int
            or enrichment_max_tokens <= 0
        ):
            raise ValueError(
                "enrichment_max_tokens must be positive."
            )

        if type(enable_case_c_induction) is not bool:
            raise ValueError(
                "enable_case_c_induction must be a boolean."
            )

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

        # Case C induction remains opt-in for reproducibility.
        self.enable_case_c_induction = (
            enable_case_c_induction
        )

        self.semantic_segmenter = (
            semantic_segmenter
            if semantic_segmenter is not None
            else SemanticSegmenter()
        )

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

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):
            raise ValueError(
                "document_id must be nonempty."
            )

        if (
            not isinstance(document_version, str)
            or not document_version.strip()
        ):
            raise ValueError(
                "document_version must be nonempty."
            )

        # -----------------------------------------------------
        # A1: PDF extraction.
        # -----------------------------------------------------
        extraction = self.pdf_extractor.extract(
            path,
            password=self.password,
        )

        # -----------------------------------------------------
        # A3: Structure assessment.
        # -----------------------------------------------------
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

        # -----------------------------------------------------
        # A2: Register original extracted source blocks.
        # -----------------------------------------------------
        registered_resolver = InMemorySourceTextResolver()

        register_pdf_source_blocks(
            extraction,
            document_id,
            document_version,
            registered_resolver,
        )

        # -----------------------------------------------------
        # A13: Optional Case C semantic hierarchy induction.
        # -----------------------------------------------------
        semantic_segments = None

        if (
            self.enable_case_c_induction
            and assessment.structure_case == StructureCase.C
        ):

            # Preserve the original source-block reading order.
            block_texts = [
                block.original_text
                for block in extraction.text_blocks
            ]

            block_embeddings = []

            # Generate temporary embeddings for segmentation.
            # These are separate from final indexed embeddings.
            for start in range(
                0,
                len(block_texts),
                self.embedding_batch_size,
            ):

                batch = block_texts[
                    start:start + self.embedding_batch_size
                ]

                vectors = (
                    self.embedding_model.embed_documents(
                        batch
                    )
                )

                if len(vectors) != len(batch):
                    raise ValueError(
                        "Case C embedding count mismatch."
                    )

                block_embeddings.extend(vectors)

            # Identify semantic boundaries and contiguous groups.
            semantic_segments = (
                self.semantic_segmenter.segment(
                    block_texts,
                    block_embeddings,
                )
            )

            print(
                "Case C semantic induction: "
                f"{len(block_texts)} blocks -> "
                f"{len(semantic_segments)} sections"
            )

        # -----------------------------------------------------
        # A4: Build initial hierarchy.
        # -----------------------------------------------------
        hierarchy = build_document_hierarchy(
            document,
            extraction,
            assessment,
            semantic_segments=semantic_segments,
        )

        # -----------------------------------------------------
        # A4: Build original evidence passages.
        # -----------------------------------------------------
        passage_result = build_passages(
            document,
            extraction,
            hierarchy,
            max_chars=self.passage_max_chars,
        )

        # Verify that passage construction preserved original
        # source blocks exactly.
        for block in extraction.text_blocks:

            original = (
                registered_resolver.get_pdf_block_text(
                    document_id,
                    document_version,
                    block.page_index,
                    block.block_id,
                )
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
                    f"Source registration mismatch: "
                    f"{block.block_id}"
                )

        # -----------------------------------------------------
        # Recursive splitting.
        # -----------------------------------------------------
        recursive_result = recursively_split_hierarchy(
            document,
            hierarchy,
            passage_result,
            max_chars=self.recursive_max_chars,
        )

        # -----------------------------------------------------
        # A5: Bounded bottom-up semantic enrichment.
        # -----------------------------------------------------
        enrichment = SemanticEnricher(
            self.llm,
            max_tokens=self.enrichment_max_tokens,
        ).enrich(
            document,
            recursive_result.nodes,
            recursive_result.passages,
        )

        # -----------------------------------------------------
        # A6: Generate embeddings for every enriched node.
        # -----------------------------------------------------
        embedding_result = NodeEmbeddingBuilder(
            self.embedding_model,
            batch_size=self.embedding_batch_size,
        ).build(
            list(enrichment.nodes)
        )

        # -----------------------------------------------------
        # A7.1: Validate and publish the index.
        # -----------------------------------------------------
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
