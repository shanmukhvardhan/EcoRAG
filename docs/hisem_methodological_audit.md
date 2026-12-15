# EcoRAG — HiSem-RAG Methodological Fidelity Audit

## 1. Audit objective

This audit establishes the relationship between the original HiSem-RAG methodology, the reconstructed HiSem-RAG foundation and the proposed EcoRAG system.

The objective is to ensure methodological transparency, reproducibility, appropriate research attribution and fair comparative evaluation.

## 2. Reference information

- Repository: https://github.com/CharmingDaiDai/HiSem-RAG
- Audited revision: `d25bbed5b64a380213bef3479d2c2f75fb7e494a`
- Research paper: https://doi.org/10.3390/app16020903
- Upstream licence: CC BY-NC-SA 4.0
- Audit date: 2026-12-15
- Reviewer: Developer A
- EcoRAG development branch: `feature/qasper-integration`

The original repository was independently cloned and checked out at the pinned revision. No upstream source modifications were performed.

## 3. Research system definitions

### 3.1 Original HiSem-RAG

The authors' released implementation, processed document artifacts and original experimental configuration.

### 3.2 Reconstructed HiSem-RAG

EcoRAG's reconstruction of the documented HiSem-RAG methodology using the released source code, research paper, observed artifact structure, QASPER dataset and locally available models.

The reconstructed offline indexing implementation must not be represented as the authors' exact implementation.

### 3.3 Proposed EcoRAG

The reconstructed HiSem-RAG foundation extended with:

- Requirement decomposition.
- Requirement-level evidence assessment.
- Missing evidence identification.
- Adaptive cross-section expansion.
- Evidence merging and reassessment.
- Grounded answer generation.

Optional semantic hierarchy induction for weakly structured documents constitutes a separate proposed extension.

## 4. Original repository inventory

The audited repository contains:

- `MyNode.py`
- `main.py`
- `xinference_utils.py`
- `evaluate.py`
- `config.yaml`
- `requirements.txt`
- `README.md`
- `LICENSE`
- `EleQA/`

The complete executable offline indexing pipeline corresponding to Algorithm 1 was not located in the tracked source at the audited revision.

The released implementation instead provides preprocessed hierarchical document artifacts and executable retrieval and evaluation components.

This limitation motivates reconstruction of the offline indexing methodology.

## 5. Original methodological principles

The documented HiSem-RAG methodology includes:

1. Hierarchical title recognition.
2. Section-based tree construction.
3. Recursive splitting of lengthy content.
4. Top-down title-path enhancement.
5. Bottom-up semantic knowledge aggregation.
6. Semantic embedding-based similarity computation.
7. Distribution-aware adaptive threshold retrieval.
8. Original-content context construction.
9. LLM-based answer generation.

Semantic representations guide retrieval, while original document content provides the evidence used for answer generation.

The original hierarchy granularity, representation format, splitting policy and context assembly must be preserved or explicitly documented as reconstruction deviations.

## 6. Released EleQA artifact audit

An independent read-only audit was executed across all released JSON files.

### 6.1 Document statistics

| Metric | Observed value |
|---|---:|
| Processed documents | 368 |
| Total nodes | 24,751 |
| Leaf nodes | 19,263 |
| Internal nodes | 5,488 |
| Nodes with knowledge summaries | 24,751 |
| Nodes with nonempty page content | 24,247 |
| Nodes with populated embeddings | 0 |
| Missing parent references detected | 0 |
| Missing child references detected | 0 |
| Invalid root counts detected | 0 |
| Audit execution errors | 0 |

The released artifacts contain an embedding field, but no populated embedding vectors were detected.

This observation applies to the released artifacts and does not imply that the original runtime system lacks embedding generation.

At least 4,984 internal nodes contain nonempty page content, based on the total number of content-bearing nodes and leaf nodes.

Consequently, the reconstruction must investigate internal-node content ownership rather than assume that original content exists exclusively in leaves.

### 6.2 Hierarchy levels

| Level | Nodes |
|---|---:|
| 0 | 368 |
| 1 | 3,164 |
| 2 | 8,969 |
| 3 | 11,840 |
| 4 | 410 |
| Total | 24,751 |

### 6.3 Observed node schema

Every audited node contains the following fields:

- `id`
- `parent_id`
- `level`
- `title`
- `block_number`
- `knowledge_summary`
- `page_content`
- `children`
- `embedding`
- `metadata`

The reconstruction must distinguish the authors' artifact schema from EcoRAG's independently developed shared schemas.

### 6.4 Question statistics

| Metric | Observed value |
|---|---:|
| Question files | 6 |
| Total questions | 22,260 |
| True/false questions | 7,700 |
| Single-choice questions | 7,069 |
| Multiple-choice questions | 1 |
| Fill-in-the-blank questions | 7,490 |
| Error-marked questions | 103 |
| Questions associated with excluded documents | 103 |
| Questions eligible under the audit filters | 22,054 |
| Referenced documents | 368 |
| Missing referenced documents | 0 |

The eligible-question count was calculated by excluding error-marked questions and questions associated with document IDs `77980` and `64056`.

This is the count produced by the audit filters, not an independently reproduced experimental sample size from the research paper.

### 6.5 Audit limitations

The audit verified JSON readability, field presence, basic references, root counts and aggregate statistics.

It did not establish complete graph integrity, semantic correctness, content uniqueness, original-document completeness or reproduction of the authors' reported experimental scores.

## 7. Existing EcoRAG implementation

The independently developed offline implementation includes:

- PDF extraction and cleaning.
- Original source-page mapping.
- Table-of-contents and heading detection.
- Hierarchical document construction.
- Passage construction and recursive splitting.
- Bottom-up semantic enrichment.
- Full title-path semantic representations.
- BGE-M3 embedding generation.
- Validated index persistence.
- QASPER dataset adaptation.
- Benchmark evidence mapping.
- Explicit source-span provenance.
- Bounded semantic aggregation.
- Compression recovery for stalled aggregation.
- Optional Case C semantic hierarchy induction.

These components remain available for reuse where compatible with the reconstructed HiSem-RAG methodology.

Their existence does not establish exact methodological fidelity.

## 8. Known methodological differences

| Component | Original HiSem-RAG reference | Existing EcoRAG implementation |
|---|---|---|
| Offline indexing | Documented methodology and released artifacts | Independently implemented pipeline |
| Hierarchy | Section-oriented semantic hierarchy | Structural nodes and content-unit leaves |
| Semantic representation | Upstream title and knowledge-summary representation | Full title path, summary and key points |
| Splitting | Published token-based threshold | Existing character-based passage configuration |
| Generation model | Original GLM configuration | Locally available Qwen models |
| Embedding model | BGE-M3 | BGE-M3 |
| Evaluation dataset | EleQA and LongQA | QASPER |
| Evidence provenance | Original node content | Explicit source spans |
| Evidence recovery | Similarity-based retrieval | Requirement-aware targeted expansion |
| Weak-structure induction | Complete implementation unavailable in audited source | Optional Case C extension |

These differences must be controlled or disclosed in comparative experiments.

## 9. Reconstruction progress

Developer B reported the construction of a separate HiSem-compatible section-level artifact builder on:

`feature/hisem-faithful-foundation`

Reported implementation files:

- `ecorag/offline/hisem_artifacts.py`
- `scripts/run_hisem_indexing.py`
- `tests/test_offline/test_hisem_artifacts.py`

Reported preliminary results:

- Three QASPER pilot documents reconstructed.
- Hierarchical node count reduced from 174 to 36.
- All 138 original source units preserved.
- Six artifact tests passed.

These results are Developer B's reported findings and have not yet been independently verified by Developer A.

Real-model semantic enrichment validation and implementation-specific fidelity review remain pending.

A smaller hierarchy does not independently establish improved retrieval accuracy, answer quality or computational efficiency.

## 10. Existing integration verification

Developer A independently reviewed the existing integration revision:

`a513dcd35c2b65bc3803526eef9e2141ad614e03`

Verified results:

- 1,008 tests passed.
- 3 tests skipped.
- Zero test failures.
- Four persisted real-model index bundles loaded.
- 623 nodes validated.
- 642 passages validated.
- 623 embeddings validated.
- 637,952 embedding values numerically checked.
- Original evidence provenance verified.
- All eight persisted bundle files matched their archived originals.

This approval applies to the specified integration revision only.

It does not constitute approval of the subsequent reconstructed HiSem-RAG foundation.

## 11. Final research evaluation strategy

The planned evaluation sequence is:

1. Establish the reconstructed HiSem-RAG foundation.
2. Implement the RAPTOR comparison baseline.
3. Evaluate baselines on consistent QASPER documents and questions.
4. Integrate the proposed EcoRAG evidence-recovery contribution.
5. Conduct comparative experiments and ablation studies.

Evaluation should measure:

- Initial evidence retrieval recall.
- Evidence recovery after expansion.
- Final-context evidence completeness.
- Answer quality.
- Computational efficiency.
- Failure rates.

Model configurations, retrieval budgets, dataset versions, source mappings and evaluation policies must be recorded.

The contribution must be evaluated against an otherwise equivalent reconstructed foundation without the proposed evidence-recovery mechanisms.

## 12. Research attribution and licensing

The pinned upstream repository identifies its licence as CC BY-NC-SA 4.0.

Original attribution and applicable licence notices must be preserved when upstream material is reused or adapted.

The existing `docs/UPSTREAM.md` remains the primary upstream traceability record.

A final licence compliance review is required before public distribution of adapted material.

## 13. Preservation requirements

- Preserve the existing offline implementation.
- Preserve previously verified integration revisions.
- Preserve frozen QASPER index bundles.
- Do not regenerate historical experimental artifacts.
- Store reconstructed artifacts separately.
- Do not silently change shared schemas or embedding representations.
- Keep original and modified baseline configurations distinguishable.
- Require joint approval before merging the reconstructed foundation.

## 14. Outstanding verification

Before approving the reconstructed foundation:

- Inspect the exact reconstructed implementation revision.
- Verify hierarchy granularity and content ownership.
- Verify title and semantic representation fidelity.
- Verify recursive splitting and ordering.
- Verify real-model semantic enrichment.
- Verify original evidence preservation.
- Verify retrieval and context compatibility.
- Execute the combined regression suite.
- Record reconstruction decisions and known deviations.

Broader comparative evaluation, short-block retrieval diagnostics and generalization of Case C hierarchy induction remain outstanding research activities.

## 15. Audit conclusion

The original HiSem-RAG reference audit is complete within its stated scope.

The existing EcoRAG offline implementation and previously reviewed integration revision remain preserved and validated.

The reconstructed HiSem-RAG foundation requires independent implementation-specific verification before final joint approval.

The primary proposed EcoRAG contribution remains requirement-level evidence assessment and adaptive cross-section expansion for long-document question answering.

No claims of improved research performance are made solely from this audit.