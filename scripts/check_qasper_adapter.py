"""CPU-only QASPER adapter verification."""

import sys
from collections import Counter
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

from ecorag.benchmarks.qasper_evidence import (
    QasperEvidenceMapper,
)


dataset = QasperDatasetLoader(
    "data/benchmarks/qasper/qasper-dev-v0.3.json"
)

paper_id = "1912.01214"

record = dataset.get_document(paper_id)

result = QasperDocumentAdapter().adapt(record)

questions = dataset.get_questions(paper_id)

gold = dataset.get_gold_annotations(paper_id)

mapper = QasperEvidenceMapper(
    result.source_units,
    result.passages.passages,
)

mapped = mapper.map_annotations(gold)

statuses = Counter(
    match.status
    for annotation in mapped
    for match in annotation["matches"]
)

owners = {
    passage.node_id
    for passage in result.passages.passages
}

assert all(
    node.node_id in owners
    for node in result.hierarchy.nodes
    if node.is_leaf
)

assert all(
    node.node_id not in owners
    for node in result.hierarchy.nodes
    if not node.is_leaf
)

assert "qas" not in record
assert all("answers" not in q for q in questions)

for unit in result.source_units:
    restored = result.passages.resolver.get_benchmark_unit_text(
        result.document.document_id,
        result.document.version,
        unit.source_unit_id,
    )

    assert restored == unit.original_text

print("=" * 60)
print("ECORAG QASPER ADAPTER VERIFICATION")
print("=" * 60)

print("Dataset documents:", len(dataset))
print("Document:", result.document.document_id)
print("Title:", result.document.title)
print("Nodes:", result.hierarchy.node_count)
print("Leaves:", result.hierarchy.leaf_count)
print("Source units:", len(result.source_units))
print("Passages:", result.passages.passage_count)
print("Questions:", len(questions))
print("Gold annotations:", len(mapped))
print("Evidence mapping:", dict(statuses))

print("\nHierarchy validation: PASSED")
print("Source preservation: PASSED")
print("Passage provenance: PASSED")
print("Leaf evidence ownership: PASSED")
print("Gold label separation: PASSED")

print("\nQASPER ADAPTER VERIFICATION COMPLETED")