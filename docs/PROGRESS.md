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