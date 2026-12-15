# EcoRag — Offline Architecture

## 1. Architecture information

| Field | Value |
|---|---|
| Project | EcoRag |
| Component | Offline architecture |
| Responsibility | Developer A |
| Reference commit | `54f8e5026ffb1feb93a80183cc1503358170bb84` |
| Architecture status | Implemented |
| Last updated | 2026-12-15 |

## 2. Architectural objectives

The offline architecture is designed to:

- Preserve original document evidence.
- Represent long documents hierarchically.
- Generate semantic representations for retrieval navigation.
- Support structured and weakly structured documents.
- Maintain traceable source provenance.
- Bound semantic enrichment operations.
- Provide validated indexes to the online retrieval pipeline.
- Support reproducible benchmark evaluation.

## 3. Overall system architecture

```mermaid
flowchart TD
    A[PDF Document] --> B[PDF Extraction]
    B --> C[Structure Detection]
    C --> D[Hierarchy Construction]
    D --> E[Evidence Passage Construction]
    E --> F[Recursive Splitting]

    G[QASPER Dataset] --> H[Dataset Loader]
    H --> I[Document Adapter]
    I --> J[Benchmark Hierarchy and Passages]

    H --> K[Gold Annotations]
    K --> L[Separate Evaluation Path]

    F --> M[Bottom-Up Semantic Enrichment]
    J --> M
    M --> N[Node Embedding Generation]
    N --> O[Validated Index Construction]
    O --> P[Persistent Index Bundle]

    P --> Q[Hierarchical Retrieval]
    R[User Question] --> S[Requirement Decomposition]
    S --> Q
    Q --> T[Evidence Coverage Assessment]
    T --> U{Missing Evidence}
    U -->|Yes| V[Adaptive Cross-Section Expansion]
    V --> W[Evidence Merging and Context Construction]
    U -->|No| W
    W --> X[Final Coverage Assessment]
    X --> Y[Grounded Answer Generation]
    Y --> L
```

The offline pipeline ends at validated index persistence.

The online pipeline consumes the resulting document index and source resolver. Gold annotations are reserved for evaluation rather than runtime retrieval or answer generation.

## 4. PDF structure detection

```mermaid
flowchart TD
    A[Extracted PDF Blocks] --> B[Inspect Table of Contents]
    A --> C[Detect Heading Candidates]
    B --> D[Structure Assessment]
    C --> D

    D --> E{Usable Headings}
    E -->|Yes| F{Table of Contents Present}
    F -->|Yes| G[Case A]
    F -->|No| H[Case B]
    E -->|No| I[Case C]

    G --> J[ToC and Heading-Based Hierarchy]
    H --> K[Heading-Based Hierarchy]
    I --> L{Semantic Induction Enabled}
    L -->|No| M[Flat Content Hierarchy]
    L -->|Yes| N[Semantic Segmentation]
    N --> O[Inferred Section Hierarchy]

    J --> P[Validated Document Hierarchy]
    K --> P
    M --> P
    O --> P
```

### 4.1 Case A

Documents containing a table of contents and usable body headings are processed using structural information from both sources.

### 4.2 Case B

Documents containing usable headings but no table of contents are processed using detected heading levels and document order.

### 4.3 Case C

Documents without usable headings use a flat hierarchy by default.

Optional semantic hierarchy induction creates inferred sections from adjacent content-block similarities.

### 4.4 Structural reliability

Heading detection incorporates numbering patterns, typography, text length and table-of-contents matching.

The reliability improvements reduce false heading detection caused by ordinary sentences beginning with A or I, figure captions and table captions.

Explicit table-of-contents matches can override caption exclusion.

Original heading and caption content remains available as evidence.

## 5. Semantic hierarchy induction

```mermaid
flowchart TD
    A[Ordered Original Text Blocks] --> B[Temporary Block Embeddings]
    B --> C[Adjacent Cosine Similarity]
    C --> D[Apply Boundary Rules]
    D --> E[Contiguous Semantic Segments]
    E --> F[Create Inferred Section Nodes]
    F --> G[Attach Original Content Leaves]
    G --> H[Validate Hierarchy]
    H --> I[Continue Offline Indexing]
```

For adjacent block embeddings u and v, cosine similarity is calculated as:

$$
\operatorname{sim}(u,v)=
\frac{u\cdot v}{\|u\|_2\|v\|_2}
$$

A semantic boundary can be introduced when adjacent similarity falls below the configured threshold and the segment-size and short-block conditions permit it.

A maximum segment-size rule also limits segment growth.

| Parameter | Default |
|---|---:|
| Similarity threshold | 0.55 |
| Minimum segment blocks | 2 |
| Maximum segment blocks | 12 |
| Short-block threshold | 80 characters |
| Enabled by default | No |

The final segment may contain fewer than two blocks.

Temporary segmentation embeddings are not stored as final node embeddings.

Inferred section titles are synthetic labels. Original evidence text and source provenance remain unchanged.

## 6. Hierarchical data representation

```mermaid
flowchart TD
    R[Document Root]
    R --> S1[Section 1]
    R --> S2[Section 2]
    S1 --> SS1[Subsection 1.1]
    S1 --> L1[Content Leaf]
    SS1 --> L2[Content Leaf]
    SS1 --> L3[Content Leaf]
    S2 --> L4[Content Leaf]

    L1 --> P1[Evidence Passage]
    L2 --> P2[Evidence Passage]
    L2 --> P3[Evidence Passage]
    L3 --> P4[Evidence Passage]
    L4 --> P5[Evidence Passage]
```

The hierarchy represents document structure independently of generated semantic content.

Document roots and section nodes support hierarchical navigation.

Content leaves retain access to original evidence passages.

Node relationships include parent identifiers, child identifiers, depth, document order and hierarchical title paths.

## 7. Evidence provenance architecture

```mermaid
flowchart LR
    A[Original PDF Block] --> B[PDF Source Resolver]
    C[Original Benchmark Unit] --> D[Benchmark Source Resolver]

    B --> E[Source Span Resolution]
    D --> E

    F[Indexed Evidence Passage] --> G[Stored Source Spans]
    G --> E
    E --> H[Reconstructed Original Evidence]
    H --> I[Provenance Validation]
    F --> I
```

PDF source references identify original text blocks and character ranges.

Benchmark source references identify original benchmark source units and character ranges.

Source spans allow evidence reconstruction independently of generated summaries.

The indexed passage text must remain consistent with the corresponding original source content.

Document identifiers and versions prevent accidental source resolution against incompatible document revisions.

## 8. Bottom-up semantic enrichment

```mermaid
flowchart BT
    A[Original Evidence A] --> D[Leaf Summary A]
    B[Original Evidence B] --> E[Leaf Summary B]
    C[Original Evidence C] --> F[Leaf Summary C]

    D --> G[Section Summary 1]
    E --> G
    F --> H[Section Summary 2]

    G --> I[Document Root Summary]
    H --> I
```

Leaf representations are generated from original evidence passages.

Internal representations are generated from the summaries and key knowledge points of their children.

Postorder processing ensures that child representations are available before their parents are enriched.

The language model produces structured JSON containing a summary and key points.

JSON parsing, validation, limited repair and bounded retries improve processing reliability.

## 9. Bounded semantic enrichment

Large evidence inputs may exceed the configured prompt character budget.

Instead of silently truncating original evidence, the implementation partitions it into bounded batches and generates intermediate semantic representations.

```mermaid
flowchart TD
    A[Original Evidence] --> B[Render Leaf Prompt]
    B --> C{Within Prompt Budget}
    C -->|Yes| D[Single Enrichment Call]
    C -->|No| E[Partition Original Evidence]
    E --> F[Generate Batch Representations]
    F --> G[Bounded Semantic Aggregation]
    D --> H[Validated Semantic Representation]
    G --> H
```

The production prompt character budget is 12,000 characters.

Prompt length is measured after rendering the complete prompt.

The budget is character-based rather than tokenizer-based.

Original source fragments are retained independently of generated intermediate representations.

## 10. Budget-aware compression recovery

Ordinary aggregation may fail to reduce intermediate representation size sufficiently.

The implementation detects insufficient convergence and conditionally activates compression recovery.

```mermaid
flowchart TD
    A[Intermediate Representations] --> B[Render Aggregation Prompt]
    B --> C{Within Budget}
    C -->|Yes| D[Final Aggregation]
    C -->|No| E[Partition into Bounded Groups]
    E --> F[Generate Group Representations]
    F --> G{Sufficient Progress}
    G -->|Yes| B
    G -->|No| H{Compression Recovery Enabled}
    H -->|No| I[Explicit Failure]
    H -->|Yes| J[Calculate Compression Target]
    J --> K[Compress Prior Representations]
    K --> L{Serialized Size Valid}
    L -->|Yes| B
    L -->|No| M{Retry Available}
    M -->|Yes| K
    M -->|No| I
    D --> N[Validated Semantic Representation]
```

A dynamic compression target is calculated from the available prompt space.

Conceptually:

$$
T=\left\lfloor\frac{B-H}{2}\right\rfloor
$$

Where:

- B is the configured prompt character budget.
- H represents the rendered prompt overhead used in the target calculation.
- T is the approximate target content size per compact representation.

The actual rendered representation size is validated before further aggregation.

Compression operates on temporary semantic representations, not original evidence.

Bounded retries, aggregation-round limits and explicit failure safeguards remain necessary.

The controlled real-model experiment verified successful recovery from a previously observed convergence failure.

It did not establish guaranteed convergence for arbitrary documents.

## 11. Node embedding architecture

```mermaid
flowchart LR
    A[Full Title Path] --> D[Node Semantic Representation]
    B[Generated Summary] --> D
    C[Generated Key Points] --> D
    D --> E[BGE-M3 Embedding Model]
    E --> F[1024-Dimensional Vector]
    F --> G[Embedding Validation]
    G --> H[Indexed Node Embedding]
```

The representation version is:

`ecorag-node-semantic-v2-title-path`

The full hierarchical title path provides contextual information beyond the local node title.

The embedding builder validates vector dimensions, finite values and normalization.

Embedding compatibility must be preserved between offline indexing and online query retrieval.

## 12. Index construction and persistence

```mermaid
flowchart TD
    A[Document Metadata] --> E[Index Builder]
    B[Hierarchy Nodes] --> E
    C[Evidence Passages] --> E
    D[Node Embeddings] --> E

    E --> F[Transactional In-Memory Index]
    F --> G[Hierarchy and Embedding Validation]
    H[Source Resolver] --> I[Provenance Validation]
    G --> I

    I --> J[Validated Index]
    J --> K[index.json]
    H --> L[source_text.json]

    K --> M[Bundle Reload]
    L --> M
    M --> N[Validated Loaded Bundle]
```

Persistent index bundles contain the indexed document representation and original source text.

The bundle loading process restores the index and source resolver and verifies their compatibility.

The source-text schema distinguishes PDF and benchmark sources.

Frozen benchmark bundles must not be regenerated independently for different retrieval configurations.

## 13. QASPER architecture and gold isolation

```mermaid
flowchart TD
    A[QASPER JSON Dataset] --> B[Dataset Loader]

    B --> C[Document Content]
    B --> D[Question Records]
    B --> E[Gold Answer Annotations]

    C --> F[Document Adapter]
    F --> G[Hierarchy and Original Source Units]
    G --> H[Benchmark Offline Pipeline]
    H --> I[Frozen Index Bundle]

    D --> J[Online QA Pipeline]
    I --> J

    E --> K[Gold Evidence Mapper]
    G --> K

    K --> L[Evaluation References]
    J --> M[Predicted Answers and Retrieved Evidence]
    M --> N[Evaluation]
    L --> N
```

Document content, runtime questions and gold annotations follow separate processing paths.

The indexing process receives document content without gold answer annotations.

Gold evidence mapping is used for evaluation.

Heading-level gold evidence requires separate treatment because a heading reference is not necessarily equivalent to all evidence passages under that heading.

## 14. Offline-to-online integration contract

| Resource | Integration purpose |
|---|---|
| Document identity and version | Select the correct indexed document |
| Hierarchical nodes | Navigate document sections |
| Node embeddings | Semantic retrieval |
| Evidence passages | Original evidence retrieval |
| Source spans | Trace evidence to its origin |
| Source resolver | Reconstruct authoritative evidence |
| Embedding configuration | Maintain retrieval compatibility |
| Index metadata | Support validation and reproducibility |

The online pipeline must distinguish generated semantic navigation information from authoritative source evidence.

Adaptive cross-section expansion operates over the existing indexed hierarchy. It does not require modifying the original offline index during question answering.

## 15. Architectural invariants

The implementation is designed to preserve the following properties:

1. Original evidence remains independent of generated summaries.
2. Every indexed passage has valid source provenance.
3. Hierarchy relationships remain consistent.
4. Indexed embeddings are compatible with the configured embedding representation.
5. Semantic enrichment respects configured character budgets.
6. Recovery operations have bounded termination conditions.
7. Gold annotations remain isolated from runtime model inputs.
8. Persisted index bundles can be reloaded and validated.
9. Comparative benchmark experiments use consistent frozen document indexes.

## 16. Research contribution boundaries

The primary proposed EcoRag contribution is requirement-level evidence assessment combined with targeted cross-section evidence recovery.

The offline architecture provides the hierarchical and provenance-aware foundation required by that contribution.

Optional Case C hierarchy induction is a secondary extension.

Bounded enrichment and compression recovery are engineering reliability mechanisms. Their successful implementation should not independently be presented as evidence of improved question-answering accuracy.

## 17. Architecture limitations

- Generated semantic representations may omit technical facts.
- Temporary representation labels can influence generated summaries.
- Character-based prompt limits do not establish tokenizer-level context safety.
- Semantic segmentation uses local adjacent-block similarity and may miss broader topic relationships.
- Case C validation is currently limited to a controlled synthetic document.
- Compression recovery cannot guarantee convergence for arbitrary model outputs.
- The architecture does not establish superiority over RAPTOR, HiSem-RAG or flat retrieval without comparative evaluation.

## 18. Related implementation documentation

See `offline_pipeline.md` for the module reference and implementation overview.

Experimental results, reproducibility instructions, limitations and the integration handoff are maintained in separate companion documents.