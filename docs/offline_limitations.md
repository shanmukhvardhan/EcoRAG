# EcoRag — Offline Limitations and Future Work

Reference implementation: `54f8e5026ffb1feb93a80183cc1503358170bb84`.

## 1. Scope of verified claims

The offline implementation passed 975 automated tests (3 skipped) and completed controlled real-model indexing, segmentation and bounded enrichment experiments. These results demonstrate engineering functionality under tested conditions, not general superiority over flat RAG, RAPTOR or HiSem-RAG.

## 2. Known limitations

| Area | Limitation | Consequence |
|---|---|---|
| PDF extraction | Reading order, complex layouts and image-only content are not comprehensively validated | Evidence may be missing or incorrectly ordered |
| Structure detection | Heuristic heading and ToC rules can misclassify unusual layouts | Hierarchical navigation may be imperfect |
| Case C | Adjacent-block similarity and fixed thresholds are local heuristics | Topic boundaries may be missed or over-segmented |
| Semantic enrichment | Generated summaries can omit or distort facts | Retrieval navigation can lose useful signals |
| Compression recovery | Bounded recovery does not guarantee convergence | Some inputs can still fail explicitly |
| Prompt budgeting | Character counts are not tokenizer counts | Effective context-window compliance is not established |
| Embeddings | Short-block retrieval diagnostic remains outstanding | Benefit of full title-path context is not quantified |
| Benchmark mapping | Heading references and ambiguous evidence need explicit evaluation policies | Recall estimates depend on mapping policy |
| Benchmark scope | Three pilot documents and nine questions | Insufficient for broad research conclusions |
| Reproducibility | Model outputs and latency may vary | Single-run measurements are not general performance estimates |
| Integration | Latest combined online/offline regression is pending | Offline branch success does not establish final integrated readiness |

## 3. Semantic information loss

Experiment 003 recovered from the observed aggregation stall using two explicit compression calls followed by ordinary final aggregation. All prompts respected the 3000-character experimental budget and original evidence reconstruction was exact.

However, finite-value and unit-length validation details were omitted from the final oversized-leaf representation. The final summary also introduced the unsupported characterization of a compressed representation of 120 research documents. Temporary representation labels may have influenced that wording.

The oversized-parent final summary explicitly named 9 of 12 synthetic modules, compared with 12 of 12 in experiment 002. This is a manual name-retention observation, not a comprehensive semantic accuracy metric. It cannot be attributed solely to compression because model output variability and the execution path differ.

Original evidence remains authoritative. Generated summaries support navigation, but preserving source text does not guarantee that retrieval will select every relevant passage.

## 4. Bounded recovery limitations

The recovery mechanism activates after insufficient aggregation progress. It requests shorter intermediate representations and validates rendered size. It retains explicit failure conditions and bounded aggregation rounds.

An individually oversized intermediate item, insufficient room for the compression instruction, repeated noncompliant output or a subsequent stall can still cause failure. Compression attempts are separate from recorded JSON retries. The successful controlled run is not a proof of convergence for arbitrary documents.

Future work: tokenizer-aware budgeting, output-token reservation, explicit semantic retention checks, more robust intermediate labels and stress tests across document lengths and models.

## 5. Case C validation boundaries

The controlled nine-block synthetic document contained three deliberately distinct topics. Expected and detected boundaries were both [3, 6], yielding boundary precision, recall and F1 of 1.0 for this fixture.

The experiment does not establish boundary accuracy on naturally occurring weakly structured documents or downstream QA improvement. Case C remains optional and disabled by default. The flat and induced indexes preserve the same original evidence in the controlled experiment.

Future work: annotated natural documents, threshold sensitivity analysis, short-block handling and controlled downstream retrieval comparisons.

## 6. QASPER evidence and evaluation

The pilot audit mapped 36 of 40 evidence entries. Four unmatched entries were heading-level references to two methodology subsections, repeated across annotations. A heading reference must not automatically be interpreted as every descendant passage being gold evidence.

Caption evidence is represented as text; visual reasoning over the underlying figures is not implemented by the benchmark adapter. Multiple annotations, ambiguous matches, unanswerable questions and evidence-free annotations require explicit evaluation policies.

Keep frozen indexes and source mappings consistent across configurations. Do not use gold evidence to select runtime retrieval branches or tune individual test questions.

## 7. Research evaluation still required

The primary contribution is requirement-level evidence assessment and targeted recovery of missing evidence from previously unselected sections. Offline reliability experiments do not independently validate that contribution.

Planned comparisons include flat RAG, RAPTOR, original HiSem-RAG and wider-retrieval configurations. Evaluate evidence completeness, retrieval quality, answer quality and computational efficiency under comparable conditions. Report failures, model limitations, budgets and dataset coverage alongside aggregate scores.

## 8. Priorities and release conditions

| Priority | Work |
|---|---|
| Immediate | Reviewed branch integration, combined regression and artifact verification |
| Evaluation | Freeze benchmark policies and run comparable baselines |
| Reliability | Validate production token budgets and short-block retrieval |
| Research extension | Broader Case C and semantic retention evaluation |

The decision to stop adding offline features before the review is a scope-management choice, not a claim that the limitations are resolved. Preserve existing interfaces and frozen bundles while completing integration.
