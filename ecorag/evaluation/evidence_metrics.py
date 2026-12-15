"""Paragraph/source-unit set metrics, not passage-count metrics."""
from dataclasses import dataclass
from collections.abc import Iterable
from ecorag.core.schemas import BenchmarkSourceSpan

@dataclass(frozen=True)
class EvidenceScore:
    precision: float
    recall: float
    f1: float

def evidence_score(predicted: Iterable[str], gold: Iterable[str]) -> EvidenceScore:
    p, g = set(predicted), set(gold)
    if not p and not g:
        return EvidenceScore(1.0, 1.0, 1.0)
    overlap = len(p & g)
    return EvidenceScore(overlap / len(p) if p else 0.0,
                         overlap / len(g) if g else 0.0,
                         2 * overlap / (len(p) + len(g)))

def source_units(spans: Iterable[BenchmarkSourceSpan]) -> frozenset[str]:
    units = set()
    for span in spans:
        if not isinstance(span, BenchmarkSourceSpan):
            raise ValueError("Benchmark evaluation requires benchmark source spans.")
        units.add(span.source_unit_id)
    return frozenset(units)

def retrieved_units(items) -> frozenset[str]:
    return source_units(span for item in items for span in item.passage.source_spans)
