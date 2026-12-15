"""End-to-end offline indexing for QASPER documents."""

from dataclasses import dataclass

from ecorag.benchmarks.qasper_adapter import (
    QasperDocumentAdapter,
    QasperAdapterResult,
)

from ecorag.offline.semantic_enricher import (
    SemanticEnricher,
    SemanticEnrichmentResult,
)

from ecorag.offline.embedding_builder import (
    NodeEmbeddingBuilder,
    EmbeddingBuildResult,
)

from ecorag.offline.index_builder import (
    IndexBuilder,
    IndexBuildResult,
)


@dataclass(frozen=True)
class BenchmarkPipelineResult:
    adapted: QasperAdapterResult
    enrichment: SemanticEnrichmentResult
    embeddings: EmbeddingBuildResult
    index_result: IndexBuildResult

    @property
    def document(self):
        return self.adapted.document

    @property
    def index(self):
        return self.index_result.index

    @property
    def source_resolver(self):
        return self.adapted.passages.resolver

    @property
    def source_units(self):
        return self.adapted.source_units

    @property
    def node_count(self):
        return self.index_result.node_count

    @property
    def passage_count(self):
        return self.index_result.passage_count

    @property
    def embedding_count(self):
        return self.index_result.embedding_count


class BenchmarkOfflinePipeline:

    def __init__(
        self,
        llm,
        embedding_model,
        *,
        passage_max_chars=600,
        embedding_batch_size=2,
        enrichment_max_tokens=600,
    ):
        self.llm = llm
        self.embedding_model = embedding_model
        self.passage_max_chars = passage_max_chars
        self.embedding_batch_size = embedding_batch_size
        self.enrichment_max_tokens = enrichment_max_tokens

    def process_document(
        self,
        record,
        version="qasper-v0.3",
    ):
        adapted = QasperDocumentAdapter().adapt(
            record,
            max_chars=self.passage_max_chars,
            version=version,
        )

        enrichment = SemanticEnricher(
            self.llm,
            max_tokens=self.enrichment_max_tokens,
        ).enrich(
            adapted.document,
            adapted.hierarchy.nodes,
            adapted.passages.passages,
        )

        embeddings = NodeEmbeddingBuilder(
            self.embedding_model,
            batch_size=self.embedding_batch_size,
        ).build(enrichment.nodes)

        index_result = IndexBuilder().build(
            document=adapted.document,
            nodes=enrichment.nodes,
            passages=adapted.passages.passages,
            embedding_result=embeddings,
            embedding_model=self.embedding_model,
            resolver=adapted.passages.resolver,
        )

        return BenchmarkPipelineResult(
            adapted=adapted,
            enrichment=enrichment,
            embeddings=embeddings,
            index_result=index_result,
        )