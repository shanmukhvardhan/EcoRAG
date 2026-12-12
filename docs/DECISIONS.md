# EcoRAG — Architectural Decision Record

This document records implementation decisions,
their status and outstanding integration issues.

## DEC-001: Research architecture

Status: Established project direction

EcoRAG uses hierarchical retrieval with
requirement-level evidence assessment and targeted
cross-section expansion.

RAPTOR is a comparison baseline.

HiSem-RAG is the methodological and source-code
foundation.

## DEC-002: Shared data schemas

Status: Overall design approved by Developer A;
provenance refinements pending.

Shared schemas:

- Document
- Node
- Passage
- PDFSourceSpan
- BenchmarkSourceSpan
- EmbeddingConfig
- IndexManifest

Original evidence is stored in Passage objects.

Generated summaries and key points belong to Node
objects and must not replace original evidence.

Passage.node_id is the authoritative ownership
relationship.

## DEC-003: Shared interfaces

Status: Overall design approved by Developer A.

Interfaces:

- DocumentIndex
- DocumentIndexWriter
- EmbeddingModel

Read access, index construction and embedding
generation are separated through shared protocols.

## DEC-004: Hierarchy integrity

Status: Implemented; detailed joint review pending.

A finalized index requires:

- Exactly one root.
- Valid parent and child references.
- Reciprocal parent-child relationships.
- No cycles.
- Reachability from the root.
- Consistent depth.
- Consistent title paths.
- Unique sibling order indices.

## DEC-005: Evidence ownership

Status: Implemented; detailed joint review pending.

Original evidence passages belong directly
to leaf nodes.

Every finalized leaf must own evidence.

Passage ordering is defined relative to
the owning node.

Internal summaries are not original evidence.

## DEC-006: Validation strategy

Status: Implemented; detailed joint review pending.

Validation is fail-fast.

Specific validation exceptions inherit from
ValidationError.

Validation must not mutate index records.

## DEC-007: Embedding compatibility

Status: Implemented; detailed joint review pending.

Embedding configuration records:

- Model name.
- Model revision.
- Vector dimension.
- Normalization policy.
- Representation version.
- Numerical dtype.

The current implementation requires exact
configuration equality.

Every finalized node requires an embedding.

Embedding vectors must be finite and nonzero.

Current normalization tolerance: 1e-6.

Precision-specific tolerance and actual dtype
enforcement require further review.

## DEC-008: Index serialization

Status: Implemented; detailed joint review pending.

JSON is used for reproducible interchange,
synthetic fixtures and development persistence.

Schema version: 1.0.0.

Serialization explicitly reconstructs enums,
source spans and nested embedding configuration.

Indices are validated before export and
after reconstruction.

JSON file saving uses atomic replacement.

JSON is not a replacement for the planned
production storage architecture.

## DEC-009: In-memory storage

Status: Implemented; detailed joint review pending.

InMemoryDocumentIndex implements both shared
reader and writer protocols.

Construction is staged.

Commit validates all staged documents before
publication.

Failed commits preserve the committed state.

Rollback discards staged records.

Read objects and inserted records are detached
through deep copying.

One active revision per logical document ID
is currently supported.

Node and passage identifiers must be unique
within the index.

Concurrent transaction safety and revision
replacement are not implemented.

## DEC-010: Synthetic testing

Status: Implemented and tested.

The synthetic fixture contains:

- One document.
- Seven hierarchy nodes.
- Three evidence passages.
- Seven deterministic embeddings.

Synthetic evidence:

- P1: 20 training epochs.
- P2: 92% accuracy.
- P3: Small dataset.

Expected evidence labels are test-only data.

The fixture establishes controlled conditions
for testing missing-evidence recovery.

Synthetic tests do not establish real-world
retrieval or answer quality.

## DEC-011: PDF provenance

Status: Proposed; awaiting joint confirmation.

Proposed refinements:

- Optional extraction_method in PDFSourceSpan.
- Supported values: native, ocr and None.
- Per-page rotation and geometry recorded
  through Document.source_metadata.
- Explicit PyMuPDF coordinate convention.
- Multiple source spans for evidence spanning
  separate visual regions.

Exact coordinate conventions require confirmation
against Developer A's extraction implementation.

## DEC-012: Source-text resolution

Status: Pending.

A shared mechanism is required to retrieve
original source block or paragraph text.

It must support:

- Document identity and revision.
- PDF page and block identifiers.
- Benchmark source-unit identifiers.
- Half-open character offsets.
- Source bounds verification.
- Exact evidence reconstruction.

The current integration tests verify source
reconstruction using test-only source units.

Production source resolution remains unimplemented.

## DEC-013: Retrieval independence

Status: Established project direction.

The online pipeline consumes the shared
DocumentIndex and EmbeddingModel interfaces.

No independent coarse document-section
preselection stage is introduced.

The targeted expansion mechanism must search
previously unselected branches according to
missing evidence requirements.

## Outstanding decisions

- PDF extraction provenance conventions.
- Production source-text resolver.
- Exact section-path policy.
- Document revision replacement.
- Durable SQLite and FAISS storage design.
- Embedding precision enforcement.
- Concurrent access guarantees.
- Final review of SC4 through SC8.
- Final shared-contract version approval.




## DEC-014: Final provenance contract refinement

Status: Implemented; final joint review pending.

Developer A and Developer B agree on:

- Optional PDFSourceSpan.extraction_method.
- Supported extraction methods: native, ocr and None.
- Page-specific geometry and rotation stored in
  Document.source_metadata.
- Multiple PDFSourceSpan records for disjoint
  source regions.

SourceTextResolver is introduced as a separate
read-only protocol.

Source lookup includes document identity and
document revision.

PDF source lookup additionally requires page_index
and block_id.

Benchmark source lookup requires source_unit_id.

Source text must be returned without normalization
or whitespace modification.

Character offsets are zero-based and half-open.

Passage reconstruction concatenates source
substrings in recorded order without implicit
separators.

Original evidence must exactly match reconstructed
source text when provenance validation is invoked.

The existing DocumentIndex, DocumentIndexWriter
and EmbeddingModel protocols remain unchanged.

InMemorySourceTextResolver provides initial
development support.

Outstanding:

- Final PDF coordinate-space conventions.
- Agreement on multi-span separator handling.
- Durable source-text persistence.
- Mandatory provenance verification in the offline
  publication workflow.
- Independent verification and final contract freeze.

## Online Retrieval Design Decisions

### Reference and bounded retrieval policies

Maintain separate HISEM_REFERENCE and ECORAG_BOUNDED threshold policies.

The reference policy preserves the inspected upstream threshold formulation and candidate-selection behavior. The bounded policy introduces numerical safeguards and strict candidate limits.

The bounded policy is an engineering variant and must not be silently substituted for the original baseline.

### Original evidence preservation

Generated summaries are used for semantic navigation but are not treated as original source evidence.

Retrieved evidence consists of Passage objects retaining original text, source spans and authoritative node ownership.

### Retrieval instrumentation

Record selected nodes, threshold-pruned branches, depth-limited nodes, result-limited leaves, candidate scores and similarity evaluation counts.

This information supports subsequent requirement-level evidence assessment and targeted cross-section expansion.

### Model deployment

Initial prototype configuration:

- LLM: Qwen2.5-3B.
- Embedding model: BGE-M3.
- Embedding dimension: 1024.
- Backend: Ollama.
- Private shared inference access: Tailscale Serve.

Both local model APIs have been successfully verified.

Qwen2.5-3B is a temporary prototype substitution for the originally planned larger LLM. Model comparisons will be conducted after establishing the working pipeline.

Cross-machine embedding compatibility and Developer A's remote inference remain pending verification.

## Adaptive Cross-Section Expansion Decisions

Expansion is triggered only when initial evidence coverage contains unresolved requirements.

Both uncertain and insufficient requirements are eligible for targeted recovery.

Recovery candidates originate from the existing hierarchical retrieval trace, including threshold-pruned branches, unexplored children of depth-limited nodes and result-limited leaves.

No independent coarse retrieval stage is introduced.

The initial expansion configuration is:

- Maximum rounds: 2.
- Branches per requirement: 2.
- Children per node: 2.
- Maximum additional node similarity evaluations: 50.
- Maximum additional passages: 10.
- Evidence character budget: 6000.
- Minimum branch similarity: 0.0.

These values are provisional pilot defaults, not experimentally optimized settings.

Existing evidence is retained during expansion. New evidence is deduplicated by authoritative passage ID.

Coverage is reassessed after productive expansion rounds. Coverage is permitted to decrease when newly discovered evidence introduces ambiguity or contradiction.

The controller returns unresolved requirements explicitly when recovery terminates without sufficient evidence.

Final context selection, token budgeting and final evidence coverage reassessment will be implemented during answer generation and pipeline orchestration.

## Final Context and Grounded Answer Generation Decisions

The final generation context prioritizes original evidence associated with supported requirements.

The initial context configuration permits eight passages and 4000 serialized evidence characters. These limits are provisional engineering defaults.

Original passages are not truncated during final context selection.

Final coverage assessment is always performed against the actual evidence selected for generation.

Answer claims must reference supported requirements and cite only passage identifiers approved for their respective requirements.

Physical source locations are resolved programmatically from original passage provenance rather than generated by the language model.

Uncertain and insufficient requirements are explicitly disclosed.

A COMPLETE answer status indicates structurally valid claims for all assessed supported requirements. It does not independently establish factual correctness.

Character-based context limits are temporary safeguards. Exact prompt-token budgeting remains an integration requirement.

The unified EcoRAGPipeline exposes intermediate retrieval, coverage, expansion, context and answer results together with computational efficiency metrics.