"""Select a deterministic QASPER validation pilot."""

import json
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent),
)

from ecorag.benchmarks.qasper_loader import (
    QasperDatasetLoader,
)

from ecorag.benchmarks.qasper_adapter import (
    QasperDocumentAdapter,
)


dataset = QasperDatasetLoader(
    "data/benchmarks/qasper/qasper-dev-v0.3.json"
)

candidates = []

for paper_id in dataset.list_document_ids():
    record = dataset.get_document(paper_id)

    paragraph_count = sum(
        bool(text.strip())
        for section in record["full_text"]
        for text in section["paragraphs"]
    )

    candidates.append({
        "paper_id": paper_id,
        "paragraph_count": paragraph_count,
    })

candidates.sort(
    key=lambda item: (
        item["paragraph_count"],
        item["paper_id"],
    )
)

selected = [
    ("short", candidates[0]),
    ("medium", candidates[len(candidates) // 2]),
    ("long", candidates[(len(candidates) * 9) // 10]),
]

manifest = {
    "dataset": "QASPER",
    "version": "0.3",
    "split": "validation",
    "purpose": "engineering_pilot",
    "passage_max_chars": 600,
    "documents": [],
}

for category, item in selected:
    paper_id = item["paper_id"]

    record = dataset.get_document(paper_id)

    adapted = QasperDocumentAdapter().adapt(record)

    questions = dataset.get_questions(paper_id)

    entry = {
        "category": category,
        "paper_id": paper_id,
        "document_id": adapted.document.document_id,
        "content_hash": adapted.document.content_hash,
        "title": record["title"],
        "paragraph_count": item["paragraph_count"],
        "node_count": adapted.hierarchy.node_count,
        "passage_count": adapted.passages.passage_count,
        "question_ids": [
            question["question_id"]
            for question in questions
        ],
    }

    manifest["documents"].append(entry)

    print(
        category,
        paper_id,
        "paragraphs:", entry["paragraph_count"],
        "nodes:", entry["node_count"],
        "passages:", entry["passage_count"],
        "questions:", len(questions),
    )

path = Path(
    "data/benchmarks/qasper/pilot_manifest.json"
)

path.write_text(
    json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("\nManifest saved:", path)

print(
    "Estimated minimum enrichment calls:",
    sum(
        item["node_count"]
        for item in manifest["documents"]
    ),
)