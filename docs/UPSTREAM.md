# EcoRAG — Upstream Research and Source Traceability

## 1. Research references

### RAPTOR

- Title: RAPTOR: Recursive Abstractive Processing
  for Tree-Organized Retrieval.
- Paper: https://arxiv.org/abs/2401.18059
- Role: Research reference and comparison baseline.

### HiSem-RAG

- Role: Methodological and source-code foundation.
- Repository:
  https://github.com/CharmingDaiDai/HiSem-RAG
- Pinned commit:
  d25bbed5b64a380213bef3479d2c2f75fb7e494a
- License: CC BY-NC-SA 4.0.

Original license notices and research attribution
must be preserved when adapting upstream code.

## 2. Upstream source inspection

The developers inspected the pinned HiSem-RAG
repository during Phase 0.

### MyNode.py

Inspected mechanisms:

- Hierarchical node representation.
- Parent and child identifiers.
- Title and knowledge summary representation.
- Embedding generation.
- Dictionary serialization and reconstruction.

EcoRAG adapts these concepts through its shared
Document, Node and Passage schemas.

### main.py

Inspected mechanisms:

- ExperimentConfig.
- load_nodes_from_file().
- calculate_adaptive_threshold().
- is_leaf_node().
- compute_cosine_similarity().
- hierarchical_search().
- process_single_document().

The original retrieval implementation must be
preserved for baseline reproduction.

EcoRAG-specific retrieval changes must be
implemented separately and documented.

### xinference_utils.py

Inspected mechanisms:

- EmbeddingTool.
- LLMTool.
- Batched embedding generation.
- OpenAI-compatible inference interfaces.

EcoRAG introduces a shared EmbeddingModel protocol
to support interchangeable implementations.

### config.yaml

Inspected configuration areas:

- Embedding model settings.
- Generation model settings.
- Adaptive threshold parameters.
- Retrieval depth and result limits.
- Experiment execution settings.

## 3. Offline indexing limitation

The developers did not locate the complete
executable indexing pipeline corresponding to
HiSem-RAG Algorithm 1 in the tracked source
at the pinned commit.

The offline indexing mechanism will therefore
be reproduced from the paper where executable
implementation is unavailable.

This limitation applies to the inspected revision,
not necessarily every version of the repository.

## 4. Implementation classification

| EcoRAG component | Classification |
|---|---|
| Hierarchical node representation | ADAPT |
| Shared data schemas | ADAPT + DEVELOP |
| Shared interface protocols | DEVELOP |
| Index integrity validation | DEVELOP |
| Explicit JSON reconstruction | ADAPT + DEVELOP |
| In-memory index | DEVELOP |
| Synthetic testing infrastructure | DEVELOP |
| Original hierarchical retrieval | BASELINE |
| Adaptive threshold reproduction | ADAPT |
| Requirement-level evidence assessment | PROPOSED CONTRIBUTION |
| Targeted cross-section expansion | PROPOSED CONTRIBUTION |
| Weak-structure hierarchy induction | PROPOSED EXTENSION |

## 5. Research integrity

- Preserve the pinned upstream revision.
- Preserve original baseline behaviour.
- Document differences between reproduction
  and modified implementations.
- Do not report synthetic tests as research results.
- Do not fabricate experimental measurements.
- Evaluate proposed contributions against
  appropriate comparison baselines.

## 6. Outstanding upstream verification

- Complete generation-path inspection.
- Real embedding endpoint verification.
- Real generation endpoint verification.
- Original baseline reproduction experiments.
- Final upstream license compliance review.