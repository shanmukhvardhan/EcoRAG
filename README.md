# EcoRag

## Project Title

Evidence-Coverage-Aware Hierarchical Retrieval-Augmented Generation with Adaptive Cross-Section Expansion for Long-Document Question Answering

## Overview

EcoRag is a final-year B.Tech research project investigating evidence-aware hierarchical retrieval for long-document question answering.

The system aims to identify insufficient evidence for individual question requirements and selectively recover complementary evidence from previously unselected document branches.

## Research Foundations

- RAPTOR (ICLR 2024) — Selected research reference and hierarchical retrieval comparison baseline.
- HiSem-RAG (Applied Sciences, 2026) — Methodological and intended source-code foundation, subject to software licence verification.

## Proposed Contributions

- Requirement-level evidence coverage assessment.
- Adaptive cross-section evidence expansion.
- Bounded iterative retrieval and evidence reassessment.
- Experimental hierarchy induction for weakly structured documents.

## System Architecture

### Offline Pipeline

- PDF text extraction and source mapping
- Document structure detection
- Hierarchical tree construction
- Bidirectional semantic enrichment
- BGE-M3 embeddings
- Persistent semantic indexing

### Online Pipeline

- Query processing and embedding
- Adaptive hierarchical retrieval
- Requirement-level evidence assessment
- Targeted cross-section expansion
- Evidence merging and reassessment
- Grounded answer generation with citations

## Developer Responsibilities

| Developer | Responsibilities |
|---|---|
| Developer A | Offline pipeline, document intelligence and semantic indexing |
| Developer B | Online pipeline, intelligent retrieval and evidence recovery |
| Both | Integration, evaluation, testing and application development |

## Planned Technology Stack

Python, PyMuPDF, BGE-M3, NumPy, FAISS, SQLite, Transformers, FastAPI, Streamlit, Git and GitHub.

## Research Evaluation

The primary planned evaluation dataset is QASPER. The proposed system will be compared against flat RAG, RAPTOR, HiSem-RAG and wider-retrieval configurations.

## Development Status

Phase 0 — Shared workspace and development environment setup.

The proposed architecture and research contributions are subject to implementation and experimental validation.

## Research References

- RAPTOR: https://arxiv.org/abs/2401.18059
- HiSem-RAG: https://doi.org/10.3390/app16020903
- HiSem-RAG upstream repository: https://github.com/CharmingDaiDai/HiSem-RAG

## Licensing

Project licensing and upstream source-code reuse conditions will be verified before incorporating third-party implementations.

## Collaboration

Development follows a learn-by-implementing methodology using feature branches, pull requests, peer review and reproducible testing.
