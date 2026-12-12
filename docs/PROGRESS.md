# EcoRAG — Development Progress

## Project

Evidence-Coverage-Aware Hierarchical
Retrieval-Augmented Generation with Adaptive
Cross-Section Expansion for Long-Document
Question Answering.

## Developers

- Developer A: Offline pipeline.
- Developer B: Online pipeline and shared
  foundation implementation.

## Phase 0: Development environment

Status: Established

- Shared GitHub repository.
- Feature branch workflow.
- Python virtual environments.
- VS Code development environment.
- Pinned HiSem-RAG source inspection.
- Initial collaboration conventions.

## Shared foundation

Working branch: feature/shared-contracts

### SC1 — Package scaffold

Status: Completed

Commit: 5f897eb

### SC2 — Shared schemas

Status: Implemented, tested and pushed.

Commit: c6bb2f8

Verified tests: 35

### SC3 — Shared interfaces

Status: Implemented, tested and pushed.

Commit: c853807

Verified interface tests: 25

### SC4 — Index validation

Status: Implemented, tested and pushed.

Commit: 1b2da87

Verified validation tests: 112

### SC5 — Serialization

Status: Implemented, tested and pushed.

Commit: c94aaa4

Verified serialization tests: 59

### SC6 — In-memory index

Status: Implemented, tested and pushed.

Commit: 5f27ec5

Verified storage tests: 69

### SC7 — Synthetic fixture

Status: Implemented, tested and pushed.

Commit: 421a190

Fixture:

tests/fixtures/synthetic_paper.json

Generator:

scripts/generate_synthetic_fixture.py

Records:

- Documents: 1
- Nodes: 7
- Passages: 3
- Embeddings: 7

### SC8 — Integration testing

Status: Implemented, tested and pushed.

Commit: 421a190

Verified integration tests: 47

### SC9 — Documentation and contract refinement

Status: In progress.

Documentation:

- docs/UPSTREAM.md
- docs/DECISIONS.md
- docs/PROGRESS.md

Pending provenance and source-resolution decisions.

### SC10 — Peer review and merge

Status: Pending.

Developer A has approved the overall SC2 and
SC3 architecture.

Detailed review of SC4 through SC8 and final
contract refinements remain pending.

## Latest verified test results

Date: 2026-12-12

Commit: 421a190

| Test group | Passed |
|---|---:|
| Schemas | 35 |
| Interfaces | 25 |
| Validation | 112 |
| Serialization | 59 |
| In-memory storage | 69 |
| Integration | 47 |
| Total | 347 |

Failures: 0

Full suite execution time: 1.26 seconds.

Environment:

- Windows
- Python 3.11.9
- pytest 9.2.0
- pluggy 1.7.0

Dependency check: No broken requirements.

Working tree: Clean at verified commit.

Remote feature branch: Synchronized.

## Developer A: Upcoming implementation

- PDF extraction and source mapping.
- Table of contents and heading detection.
- Structured and weakly structured hierarchy
  construction.
- Semantic splitting.
- Knowledge enrichment.
- Embedding generation.
- Persistent indexing.

## Developer B: Upcoming implementation

- B1: Cosine similarity.
- Adaptive threshold reproduction.
- Hierarchical retrieval.
- Requirement decomposition.
- Evidence assessment.
- Targeted cross-section expansion.
- Evidence merging and reassessment.
- Citation-aware answer generation.

## Evaluation

Planned primary dataset: QASPER.

Planned comparisons:

- Flat RAG.
- RAPTOR.
- Original HiSem-RAG.
- Wider retrieval configurations.
- Unconditional expansion.
- Targeted expansion.

Planned metrics:

- Evidence completeness.
- Retrieval quality.
- Answer quality.
- Computational efficiency.

No research effectiveness results have been
established yet.

## Current blockers and limitations

- Final provenance contract confirmation.
- Production source-text resolution.
- Joint review of validation and storage policies.
- Shared foundation pull request and merge.
- Actual offline document processing.
- Actual online retrieval.
- Real model inference.
- Benchmark evaluation.



## SC9.1 — Provenance contract refinement

Implementation submitted for verification.

Files:

- ecorag/core/schemas.py
- ecorag/core/interfaces.py
- ecorag/core/validation.py
- ecorag/storage/source_text.py
- tests/test_core/test_provenance.py

Implemented:

- Native and OCR extraction provenance.
- Revision-aware source-text resolver.
- Original PDF block and benchmark unit storage.
- Source offset bounds validation.
- Exact evidence reconstruction.
- Passage and index provenance verification.
- Backward-compatible PDFSourceSpan reconstruction.

Existing shared reader, writer and embedding
protocols are preserved.

Developer A may prepare A1 in parallel.

Final test count, commit and peer review are
to be recorded after verification.

## B1–B3: Hierarchical Retrieval Engine

### Status

Implemented, locally tested, committed and pushed. Peer review and branch integration pending.

### Implementation

- B1: Numerically stable cosine similarity.
- B2: HiSem-RAG reference adaptive threshold and separate EcoRAG bounded policy.
- B3: Recursive hierarchical retrieval through shared DocumentIndex and EmbeddingModel interfaces.
- Original evidence passage collection and provenance preservation.
- Selection traces and previously unselected branch tracking.
- Separate tracking of depth-limited nodes and result-limited leaves.
- Similarity evaluation counting.

### Verification

- Similarity tests: 15 passed.
- Adaptive threshold tests: 21 passed.
- Retrieval tests: 13 passed.
- Complete regression suite: 447 passed in 1.33 seconds.
- Failed tests: 0.

### Repository

- Branch: feature/online-retrieval
- Implementation commit: b7a42f7

### Limitations

- Retrieval integration currently verified using synthetic embeddings and documents.
- Real BGE-M3 retrieval integration remains pending.
- Original HiSem-RAG baseline fidelity requires further comparison.
- Evidence coverage assessment and targeted recovery are not yet implemented.
- No benchmark effectiveness claims have been established.

## B4–B5: Requirement Decomposition and Evidence Coverage

### Status

Implemented and locally tested.

### Completed functionality

- Injectable language model protocol.
- Strict structured JSON response validation.
- Atomic question requirement decomposition.
- Focused queries for missing evidence recovery.
- Requirement-level supported, uncertain and insufficient classifications.
- Supporting passage identifier validation.
- Evidence-based assessment rationales.
- Estimated requirement coverage calculation.
- Unresolved requirement identification.
- Bounded structured-output retries.
- Conservative fallback behavior.
- Initial retrieval-to-coverage integration.

### Verification

- JSON output validation: 18 tests passed.
- Requirement decomposition: 24 tests passed.
- Evidence coverage assessment: 25 tests passed.
- Complete regression suite: 514 tests passed in 1.48 seconds.
- Failed tests: 0.

### Limitations

- Semantic assessment behavior currently tested using deterministic fake LLM responses.
- Real Qwen2.5-3B assessment quality remains unverified.
- Estimated requirement coverage is not equivalent to gold evidence completeness.
- Prompt token budgeting remains pending.
- Targeted cross-section expansion has not yet been implemented.

## B6: Adaptive Cross-Section Expansion

### Status

Implemented, locally tested, committed and pushed.

### Completed functionality

- Requirement-focused query embedding generation.
- Ranking previously unselected hierarchy branches.
- Targeted recursive branch exploration.
- Recovery from threshold-pruned, depth-limited and result-limited regions.
- Original evidence merging and passage-ID deduplication.
- Preservation of original evidence and source provenance.
- Coverage reassessment following productive expansion rounds.
- Configurable expansion budgets and stopping conditions.
- Focused query embedding caching.
- Expansion history and computational efficiency instrumentation.

### Verification

- Branch ranking: 8 tests passed.
- Evidence merging: 14 tests passed.
- Adaptive expansion: 21 tests passed.
- Complete regression suite: 557 passed in 1.71 seconds.
- Failed tests: 0.

### Controlled integration demonstration

Initial evidence: P1.

Initial estimated coverage: 50%.

Unresolved requirement: R2 — Achieved accuracy.

Recovered branch: N2 — Results.

Recovered evidence: P2.

Final estimated coverage: 100%.

Additional similarity evaluations: 3.

Additional embedding calls: 1.

Additional coverage assessment calls: 1.

Termination: ALL_SUPPORTED.

This demonstration uses synthetic embeddings and deterministic mock LLM assessments. It is an implementation verification result, not an experimental effectiveness claim.

### Repository

Branch: feature/adaptive-expansion

Implementation commit: 4663904

### Limitations

- Real-model recovery effectiveness remains unverified.
- Character-based evidence budgets are not exact token budgets.
- Fixed child breadth is a provisional recovery strategy.
- Candidate ordering may introduce bias under tight budgets.
- No-progress termination may leave useful unexplored branches.
- Final context reranking and reassessment remain pending.
- QASPER benchmark evaluation remains pending.

## B7–B8: Grounded Answer Generation and Online Pipeline Integration

### Status

Implemented, locally tested, committed and pushed.

### Completed functionality

- Requirement-aware final evidence selection.
- Preservation of complete supporting evidence groups where possible.
- Configurable passage and serialized evidence character budgets.
- Final context evidence coverage reassessment.
- Structured requirement-level answer generation.
- Citation identifier validation and original source provenance resolution.
- Explicit unresolved requirement disclosure.
- Complete, partial, insufficient-evidence and generation-failed answer statuses.
- Unified EcoRAGPipeline interface.
- End-to-end runtime metrics and stage latency instrumentation.

### Verification

- Context builder: 15 tests passed.
- Grounded answer generation: 19 tests passed.
- Complete QA pipeline: 10 tests passed.
- Complete regression suite: 601 passed in 1.96 seconds.
- Failed tests: 0.

### Controlled end-to-end integration

The synthetic integration test demonstrates initial evidence retrieval, requirement-level assessment, targeted missing-evidence recovery, final context reassessment and grounded answer generation.

Initial estimated coverage: 50%.

Expanded estimated coverage: 100%.

Final estimated coverage: 100%.

Additional recovered passage: P2.

Total similarity evaluations: 8.

Embedding calls: 2.

LLM calls: 5.

Expansion rounds: 1.

The final context loss test additionally verifies that removed evidence causes unresolved requirements to be disclosed.

These are deterministic implementation verification results, not real-model benchmark effectiveness results.

### Repository

Branch: feature/online-pipeline-integration

Implementation commit: 51fefe1

### Remaining work

- Real model client integration.
- Offline and online branch integration.
- Cross-machine embedding compatibility verification.
- Full prompt-token budgeting.
- Actual PDF question answering.
- QASPER evaluation.
- Baseline comparisons and ablation studies.

## Real-Model Automatic Adaptive Retrieval — Experiment 001

### Status

Successfully executed the complete EcoRAG online pipeline using actual Qwen2.5-3B and BGE-M3 inference on a controlled synthetic document hierarchy.

### Model configuration

- LLM: Qwen2.5-3B.
- Embedding model: BGE-M3.
- Embedding dimension: 1024.
- Normalized embeddings: True.
- Representation version: ecorag-node-semantic-v1.
- Initial hierarchical retrieval k_max: 1.

### Actual results

- Hierarchy nodes: 7.
- Real node embeddings: 7.
- Initial retrieved passage: P1.
- Initially unresolved requirement: R2 — Accuracy value.
- Automatically recovered branch: N2 — Results.
- Automatically recovered passage: P2.
- Initial estimated coverage: 0.5.
- Expanded estimated coverage: 1.0.
- Final estimated coverage: 1.0.
- Expansion rounds: 1.
- Initial similarity evaluations: 5.
- Additional similarity evaluations: 3.
- Total similarity evaluations: 8.
- Online embedding calls: 2.
- LLM calls: 5.
- Online pipeline latency: 7.094662 seconds.
- Complete script execution time: 18.332043 seconds.
- Stopping condition: all_supported.

### Actual answer

20 [P1]

92% [P2]

Both requested values and their associated citations were correct.

### Significance

This experiment demonstrates automatic requirement-conditioned evidence recovery from a previously unselected hierarchy branch using actual language model and embedding model inference.

No missing evidence was manually injected.

### Limitations

The document hierarchy and existing semantic summaries are synthetic. Initial retrieval was deliberately restricted to one candidate per sibling group. The evidence assessor classified the absent accuracy evidence as uncertain rather than insufficient.

The experiment verifies controlled real-model functionality but does not establish general retrieval effectiveness, benchmark performance or superiority over existing methods.

Formal QASPER evaluation and baseline comparisons remain pending.