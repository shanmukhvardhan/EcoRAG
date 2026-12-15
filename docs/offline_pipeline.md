# EcoRag — Offline Pipeline

## 1. Document information

| Field | Value |
|---|---|
| Project | EcoRag |
| Component | Offline document processing and semantic indexing |
| Responsibility | Developer A |
| Implementation branch | `feature/qasper-integration` |
| Reference implementation commit | `54f8e5026ffb1feb93a80183cc1503358170bb84` |
| Status | Implemented and engineering-validated |
| Last updated | 2026-12-15 |

## 2. Purpose

The offline pipeline transforms long documents into hierarchical semantic indexes containing original evidence, generated semantic representations, embeddings and source provenance.

These indexes support the online pipeline's hierarchical retrieval, requirement-level evidence assessment, adaptive cross-section expansion and grounded answer generation.

The offline pipeline prepares the searchable document representation. It does not independently perform question answering or determine whether a question's evidence requirements have been satisfied.

## 3. Research foundation

RAPTOR serves as a research reference and planned comparison baseline. HiSem-RAG provides the methodological foundation for hierarchical semantic document processing.

EcoRag extends hierarchical retrieval through requirement-level evidence assessment and targeted recovery of missing evidence from previously unselected document sections.

Optional semantic hierarchy induction for weakly structured documents is a secondary extension.

## 4. Supported document inputs

### 4.1 PDF documents

PDF documents are processed using PyMuPDF. Extracted text blocks retain source-page identifiers, block identifiers and available positional information.

Document structure is assessed using table-of-contents information, heading numbering, typography and other structural signals.

### 4.2 QASPER benchmark documents

QASPER documents are processed directly from their structured JSON representation.

The adapter processes document titles, abstracts, section paths, paragraphs and figure or table captions.

Benchmark questions and gold answer annotations are separated from the document indexing process.

## 5. PDF processing workflow

1. Extract document text and source metadata.
2. Assess document structure.
3. Construct the document hierarchy.
4. Construct evidence passages.
5. Apply recursive content splitting where required.
6. Generate bottom-up semantic representations.
7. Generate node embeddings.
8. Construct and validate the document index.
9. Persist the index and original source text.
10. Reload and validate the persisted bundle.

The primary orchestration module is `ecorag/offline/pipeline.py`.

## 6. Document structure cases

| Case | Document characteristics | Processing strategy |
|---|---|---|
| A | Table of contents and usable body headings | Structure-aware hierarchy construction |
| B | Usable headings without a table of contents | Heading-based hierarchy construction |
| C | No usable headings | Flat hierarchy or optional semantic hierarchy induction |

Case C semantic hierarchy induction is optional and disabled by default.

The implemented semantic segmenter uses adjacent text-block embedding similarity to identify potential topic boundaries.

Default segmentation parameters:

- Cosine similarity threshold: 0.55
- Minimum blocks per segment: 2
- Maximum blocks per segment: 12
- Short-block threshold: 80 characters

The final segment may contain fewer than the configured minimum number of blocks.

Inferred sections use synthetic headings and preserve their original evidence leaves.

## 7. Hierarchical representation

The document hierarchy contains:

- A document root.
- Explicit or inferred section nodes.
- Content-chunk leaves.
- Evidence passages associated with content nodes.

Each node maintains its hierarchical relationship and title path.

Original evidence remains accessible through passage source spans. Generated summaries are not substitutes for original evidence.

## 8. Semantic enrichment

Semantic enrichment proceeds bottom-up.

Leaf nodes are enriched using their original evidence passages. Internal nodes are enriched using semantic representations generated for their children.

Each enriched node contains a generated summary and key knowledge points.

The implemented reliability mechanisms include:

- Structured JSON output validation.
- JSON extraction and limited repair.
- Bounded response retries.
- Character-based prompt budgeting.
- Multi-stage leaf enrichment.
- Multi-stage parent aggregation.
- Aggregation convergence detection.
- Budget-aware intermediate compression recovery.

The default production prompt budget is 12,000 characters.

Compression recovery is activated when ordinary aggregation fails to make sufficient progress. It requests compact intermediate representations and validates their size before further aggregation.

Original source passages are not modified by semantic compression.

## 9. Embedding generation

The validated real-model configuration uses BGE-M3 with 1,024-dimensional normalized embeddings.

The node embedding representation combines:

- Full hierarchical title path.
- Generated semantic summary.
- Generated key knowledge points.

Representation version:

`ecorag-node-semantic-v2-title-path`

Embedding validation checks dimensional consistency, finite values and normalization.

Temporary embeddings used for Case C boundary detection are distinct from the final indexed node embeddings.

## 10. Evidence provenance

PDF passages retain references to original PDF text blocks and character ranges.

Benchmark passages retain references to original benchmark source units and character ranges.

The source resolver reconstructs evidence from the stored original source text.

Provenance validation verifies that indexed evidence corresponds to its referenced source content.

Generated semantic representations support navigation and retrieval. Original source passages remain the authoritative evidence for grounded answering.

## 11. Index persistence

The offline pipeline constructs validated document indexes using the in-memory storage implementation.

Persistent bundles contain:

| File | Purpose |
|---|---|
| `index.json` | Document metadata, hierarchy, passages, embeddings and index metadata |
| `source_text.json` | Original source text required for evidence reconstruction |

The PDF source-text format uses schema version 1.0.0.

The benchmark source-text format uses schema version 1.1.0.

Bundle validation checks document identity, source compatibility, hierarchy consistency, embedding coverage and evidence provenance.

## 12. QASPER integration

The QASPER pipeline consists of document loading, document adaptation, semantic enrichment, embedding generation and validated index construction.

The adapter preserves original paragraph and caption text and reconstructs nested section paths.

Gold evidence mapping is performed separately from indexing.

Evidence mapping supports exact and whitespace-normalized matching, caption evidence matching and explicit reporting of unmatched or ambiguous evidence.

The frozen pilot configuration contains three validation documents representing short, medium and long document categories.

The pilot contains nine questions and 186 indexed passages.

Frozen benchmark bundles must remain unchanged during comparative online evaluation.

## 13. Offline module reference

All paths in this table are relative to `ecorag/offline/`.

| Module | Responsibility |
|---|---|
| `pdf_extractor.py` | PDF text extraction and source metadata |
| `pdf_provenance.py` | PDF source registration and provenance support |
| `structure_detector.py` | Table-of-contents and heading assessment |
| `hierarchy_builder.py` | Document hierarchy construction |
| `passage_builder.py` | Original evidence passage construction |
| `recursive_splitter.py` | Recursive content splitting |
| `semantic_segmenter.py` | Optional Case C semantic segmentation |
| `semantic_enricher.py` | Bottom-up semantic enrichment and recovery |
| `prompt_budget.py` | Prompt budgeting and bounded partitioning |
| `embedding_builder.py` | Node embedding generation and validation |
| `index_builder.py` | Validated document index construction |
| `pipeline.py` | PDF offline pipeline orchestration |
| `benchmark_pipeline.py` | Benchmark offline pipeline orchestration |

## 14. Supporting modules

| Module | Responsibility |
|---|---|
| `ecorag/benchmarks/qasper_loader.py` | QASPER dataset loading and annotation isolation |
| `ecorag/benchmarks/qasper_adapter.py` | Benchmark document conversion |
| `ecorag/benchmarks/qasper_evidence.py` | Gold evidence mapping |
| `ecorag/models/llm_client.py` | Language model communication |
| `ecorag/models/embedding_client.py` | Embedding model communication |
| `ecorag/core/schemas.py` | Shared data structures |
| `ecorag/core/interfaces.py` | Shared component interfaces |
| `ecorag/core/validation.py` | Shared validation mechanisms |
| `ecorag/core/serialization.py` | Shared serialization support |
| `ecorag/storage/in_memory.py` | In-memory document index |
| `ecorag/storage/source_text.py` | Original source-text resolution |
| `ecorag/storage/source_text_json.py` | Source-text serialization |
| `ecorag/storage/index_bundle.py` | Validated bundle persistence and loading |

## 15. Online integration

The offline pipeline provides a validated document index and source-text resolver to the online pipeline.

The online pipeline uses these resources for hierarchical retrieval, evidence coverage assessment, adaptive expansion, context construction and grounded answer generation.

The integration must preserve shared document identifiers, node identifiers, passage identifiers, source spans and embedding compatibility.

Changes to shared contracts require coordination between both developers.

## 16. Verified implementation status

At reference commit `54f8e50`, the recorded full regression result is:

- Passed: 975
- Skipped: 3
- Failed: 0

Additional engineering validation includes:

- Full real-model indexing of the RAPTOR paper.
- Three successfully indexed QASPER pilot documents.
- Controlled real-model Case C hierarchy induction.
- Controlled real-model bounded enrichment.
- Explicit verification of compression recovery activation.
- Original evidence preservation and provenance validation.

These results establish implementation functionality under the tested conditions. They do not establish general question-answering superiority or research effectiveness.

## 17. Known limitations

- Semantic summaries can omit information or introduce factual drift.
- Character-based prompt budgets do not guarantee tokenizer-level context compliance.
- Case C induction has limited controlled real-model validation.
- Short-block retrieval behavior requires further empirical investigation.
- QASPER heading-level gold evidence requires a separate evaluation policy.
- The three-document QASPER pilot is insufficient for broad research conclusions.
- Complete integration with the latest online development branch requires a combined regression run.

## 18. Related documentation

The following companion documents are planned:

- `offline_architecture.md`
- `offline_experimental_results.md`
- `offline_reproducibility.md`
- `offline_limitations.md`
- `developer_a_handoff.md`

Existing project-wide decisions, progress records and upstream attribution remain maintained in their respective shared documentation files.