# EcoRag — Offline Experimental Results

## 1. Scope and reference revision

| Field | Value |
|---|---|
| Component | Offline document processing and semantic indexing |
| Responsibility | Developer A |
| Branch | `feature/qasper-integration` |
| Reference revision | `54f8e5026ffb1feb93a80183cc1503358170bb84` |
| Date | 2026-12-15 |
| Evaluation type | Controlled engineering validation |

This record consolidates reported execution results from Developer A. Earlier experiments used earlier implementation revisions; the reference revision identifies the final offline implementation, not the code used for every experiment. These results do not establish comparative question-answering effectiveness.

## 2. Model configuration

| Parameter | Configuration |
|---|---|
| Language model | `qwen2.5:3b` |
| Embedding model | `bge-m3:latest` |
| Embedding dimension | 1024 |
| Normalization | L2 normalization |
| Node representation | `ecorag-node-semantic-v2-title-path` |
| Model serving | Ollama, OpenAI-compatible API |

Expected LLM digest: `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`.

Expected embedding digest: `7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab`.

Model availability was checked in the real-model scripts. Expected revisions were recorded; this is not equivalent to independently verifying the live digest during every run.

## 3. Full-document PDF indexing

### 3.1 RAPTOR paper

Input: `data/raw/2401.18059v1.pdf`.

Implementation milestone: A8, commit `d6feaf5`.

| Metric | Observed result |
|---|---:|
| PDF pages | 23 |
| Extracted blocks | 421 |
| Hierarchy nodes | 449 |
| Content leaves | 421 |
| Evidence passages | 456 |
| Enriched nodes | 449 |
| Node embeddings | 449 |
| Embedding dimensions | 1024 |
| LLM calls | 449 |
| Recorded enrichment retries | 0 |

The completed run passed bundle reload, provenance, embedding coverage and leaf validation. Earlier attempts encountered interruption and malformed JSON; the final successful run followed JSON recovery improvements.

Bundle: `data/indexed/raptor_real_model_v2/`.

Execution command used:

```powershell
python scripts/run_real_model_smoke_test.py --pdf data/raw/2401.18059v1.pdf --output data/indexed/raptor_real_model_v2
```

The experiment validates real-document indexing, not RAPTOR baseline performance. Indexing the RAPTOR paper is distinct from implementing or evaluating the RAPTOR retrieval algorithm.

## 4. QASPER pilot indexing

### 4.1 Dataset and selection

The pilot uses QASPER v0.3 validation data. Three documents were selected deterministically by nonempty body paragraph count, representing short, median and approximately 90th-percentile document lengths.

Manifest: `configs/benchmarks/qasper_pilot_v0.3.json`.

| Category | Paper ID | Body paragraphs | Questions |
|---|---|---:|---:|
| Short | 1909.09534 | 7 | 3 |
| Medium | 1909.09067 | 43 | 2 |
| Long | 2002.12612 | 70 | 4 |
| Total | — | 120 | 9 |

### 4.2 Real-model indexing results

| Category | Nodes | Passages | Source units | Embeddings | LLM calls | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Short | 14 | 19 | 8 | 14 | 14 | 64.69 |
| Medium | 59 | 58 | 47 | 59 | 59 | 157.08 |
| Long | 101 | 109 | 83 | 101 | 101 | 290.51 |
| Total | 174 | 186 | 138 | 174 | 174 | 512.28 |

All three bundles passed reported reload and provenance checks. No enrichment retries were recorded. These timings are single-run measurements, not statistically established scaling results.

The frozen bundles were produced before the later Case C and compression recovery changes. They must remain unchanged for comparative online experiments.

### 4.3 Gold evidence mapping audit

| Metric | Observed result |
|---|---:|
| Documents | 3 |
| Questions | 9 |
| Answer annotations | 16 |
| Gold evidence entries | 40 |
| Exact matches with passages | 36 |
| Unmatched entries | 4 |
| Mapping rate | 90% |
| Failed documents | 0 |

The four unmatched entries refer to two section headings, each appearing twice: `Methodology ::: US dataset` and `Methodology ::: Italian dataset`. They belong to question `ae90c5567746fe25af2fcea0cc5f355751e05c71`.

Heading-level evidence requires a separate evaluation policy. All descendant passages must not automatically be treated as gold evidence. The 90% figure is an annotation mapping rate, not retrieval recall or answer accuracy.

The gold-isolation regression tests verify that adding a sentinel gold annotation does not change indexing prompts or embedding inputs in the tested fixture.

### 4.4 Artifacts

- Frozen bundles: `data/indexed/qasper_pilot_v0.3/`.
- Pilot handoff archive: `data/qasper_pilot_handoff.zip`.
- Indexing and audit scripts: `scripts/run_qasper_indexing.py` and `scripts/audit_qasper_evidence.py`.
- Relevant milestones: `715c0bd`, `d6c5ce2`, `18505f4`.

## 5. Case C semantic hierarchy induction

### 5.1 Experimental design

A controlled heading-free synthetic PDF contained nine original blocks across three topics: machine learning, marine ecology and solar energy. The same source document was indexed with semantic induction disabled and enabled.

| Parameter | Value |
|---|---:|
| Similarity threshold | 0.55 |
| Minimum segment blocks | 2 |
| Maximum segment blocks | 12 |
| Short-block threshold | 80 characters |

Expected boundary start indices (zero-based): `[3, 6]`.

Detected boundary start indices: `[3, 6]`.

### 5.2 Adjacent-block similarities

| Adjacent blocks (one-based) | Cosine similarity | Expected topic boundary |
|---|---:|---|
| 1–2 | 0.754506 | No |
| 2–3 | 0.718688 | No |
| 3–4 | 0.444288 | Yes |
| 4–5 | 0.815629 | No |
| 5–6 | 0.754280 | No |
| 6–7 | 0.471999 | Yes |
| 7–8 | 0.738267 | No |
| 8–9 | 0.731226 | No |

Boundary precision, recall and F1 were each 1.0 on this fixture (two true-positive boundaries, no false positives or false negatives).

### 5.3 Index comparison

| Metric | Flat Case C | Induced Case C |
|---|---:|---:|
| Nodes | 10 | 13 |
| Inferred sections | 0 | 3 |
| Content leaves | 9 | 9 |
| Passages | 9 | 9 |
| Embeddings | 10 | 13 |
| LLM calls | 10 | 13 |
| Recorded retries | 0 | 0 |
| Time (s) | 26.740 | 24.388 |

Original evidence, source spans, provenance, leaf ownership and bundle reload were verified. The original source-text files had identical SHA-256 hashes.

The single-run timing difference does not demonstrate a speed improvement. The perfect boundary score applies only to this synthetic fixture. Generated summaries also exhibited semantic drift, including an unsupported claim about stable solar energy supply during low sunlight.

Script: `scripts/run_case_c_real_model_demo.py`.

Report: `data/experiments/case_c_real_model_001/experiment_report.json`.

Validation commit: `b155a84`.

## 6. Bounded semantic enrichment

### 6.1 Experimental design

Three controlled cases were tested: a small leaf, an oversized leaf and an oversized parent. The experimental prompt budget was deliberately reduced to 3000 characters to exercise batching. The production default is 12000 characters.

| Configuration | Experiment 001 | Experiment 002 | Experiment 003 |
|---|---:|---:|---:|
| Prompt budget (characters) | 3000 | 3000 | 3000 |
| Maximum output tokens | 200 | 600 | 600 |
| Maximum JSON retries | 1 | 1 | 1 |
| Maximum aggregation rounds | 16 | 16 | 16 |
| Compression recovery enabled | No | No | Yes |

### 6.2 Results across iterations

| Metric | Experiment 001 | Experiment 002 | Experiment 003 |
|---|---:|---:|---:|
| Small leaf | Pass | Pass | Pass |
| Oversized leaf | Fail | Fail | Pass |
| Oversized parent | Pass | Pass | Pass |
| Passed cases | 2 | 2 | 3 |
| Failed cases | 1 | 1 | 0 |
| LLM calls | 10 | 15 | 18 |
| Recorded retries | 1 | 0 | 0 |
| Prompt budget violations | 0 | 0 | 0 |
| Total time (s) | 26.532 | 38.741 | 49.367 |

Experiment 001 failed because the oversized-leaf responses did not contain complete valid JSON objects. Both responses ended abruptly inside a JSON string, suggesting output truncation; finish-reason metadata was not recorded.

Experiment 002 increased the output allowance to 600 tokens. JSON generation succeeded, but ordinary aggregation failed to reduce the intermediate representations sufficiently. The convergence guard correctly terminated the operation.

Experiment 003 introduced budget-aware compression recovery and successfully completed all three cases. Model output variability was not controlled through repeated trials, so this comparison is an engineering demonstration rather than a statistical causal estimate.

### 6.3 Experiment 003 detailed results

| Metric | Small leaf | Oversized leaf | Oversized parent |
|---|---:|---:|---:|
| Unbounded prompt characters | 1067 | 5160 | 7207 |
| Maximum actual prompt characters | 1067 | 3000 | 2646 |
| LLM calls | 1 | 10 | 7 |
| Recorded retries | 0 | 0 | 0 |
| Time (s) | 6.706 | 27.377 | 15.284 |
| Structured output | Pass | Pass | Pass |

The oversized leaf contained 4142 original evidence characters. Three source batches reconstructed that evidence exactly. The oversized parent contained 12 children, submitted through four first-round batches. All original child representations remained unchanged.

### 6.4 Verified recovery activation

| Calls | Operation | Prompt characters |
|---|---|---|
| 1–3 | Leaf batch enrichment | 3000, 3000, 1196 |
| 4–7 | Ordinary aggregation | 2507, 2652, 2469, 2372 |
| 8–9 | Explicit compression | 2575, 2478 |
| 10 | Final aggregation | 2459 |

The actual prompts for calls 8 and 9 explicitly requested compression to at most 897 characters across the summary and key points. Call 10 aggregated the two accepted compressed representations using an ordinary aggregation prompt. Its rendered length left 541 characters of budget headroom.

Recorded retries count JSON recovery retries, not all additional compression tasks. The two explicit compression calls are included in the total LLM call count.

### 6.5 Semantic retention limitations

The final oversized-leaf summary retained the document count, embedding dimension, hierarchical structure, broad evaluation concepts, source preservation and gold annotation isolation. It omitted details such as finite-value and unit-length validation. It also introduced the unsupported characterization that the experiment used a compressed representation of 120 research documents.

Manual inspection of the oversized-parent summaries found 6, 12 and 9 explicitly named modules out of 12 in experiments 001, 002 and 003 respectively. This is a descriptive name-retention count, not a validated semantic accuracy metric. Differences cannot be attributed solely to compression recovery.

Original source evidence remains authoritative; generated representations are navigation aids.

### 6.6 Artifacts and reproducibility

Script: `scripts/run_bounded_enrichment_demo.py`.

Reports and traces are retained under:

- `data/experiments/bounded_enrichment_real_model_001/`
- `data/experiments/bounded_enrichment_real_model_002/`
- `data/experiments/bounded_enrichment_real_model_003/`

Final implementation commit: `54f8e50`.

The current script and implementation reproduce the configuration of experiment 003, not the historical configurations of experiments 001 and 002. Historical scripts, implementation revisions and raw traces should be preserved separately. Exact output reproduction is not guaranteed.

## 7. Automated regression results

| Test suite | Passed | Skipped |
|---|---:|---:|
| Bounded enrichment | 21 | 0 |
| Prompt budget | 9 | 0 |
| Offline pipeline | 353 | 3 |
| Benchmark integration | 19 | 0 |
| Full project | 975 | 3 |

These suites overlap and must not be added together. The final full regression reported zero failures and completed in 6.70 seconds before commit `54f8e50`.

```powershell
python -m pytest -q
```

The result applies to Developer A's branch at the recorded implementation state, not the latest combined integration branch.

## 8. Conclusions and outstanding validation

The recorded experiments demonstrate functional real-model PDF indexing, benchmark indexing, controlled semantic hierarchy induction and recovery from an observed bounded aggregation failure. Original evidence preservation was verified under the tested conditions.

Outstanding research and engineering validation includes:

- Larger and more diverse real-document Case C evaluation.
- Short-block retrieval diagnostics.
- Tokenizer-level production context-window validation.
- Systematic semantic retention and factual consistency evaluation.
- Repeated runs to quantify variability and latency.
- Heading-level QASPER evidence evaluation policy.
- Combined regression with Developer B's latest online implementation.
- Comparative question-answering evaluation against flat RAG, RAPTOR, HiSem-RAG and wider-retrieval configurations.

No claim of improved question-answering accuracy or baseline superiority is supported by these offline engineering experiments alone.

## 9. Evidence retention policy

Keep the original reports, model traces, frozen index bundles and configuration records. The `data/` directory is Git-ignored; these artifacts therefore require separate archival and team handoff. Record checksums and code revisions when transferring artifacts. Do not overwrite historical experiment directories or regenerate frozen benchmark indexes during baseline comparison.
