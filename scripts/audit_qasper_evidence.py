"""Audit QASPER evidence mapping without model inference."""

import argparse
import json
import sys

from collections import Counter
from dataclasses import asdict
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


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scope",
        choices=["pilot", "validation", "train"],
        default="pilot",
    )

    args = parser.parse_args()

    root = Path("data/benchmarks/qasper")

    split = (
        "train"
        if args.scope == "train"
        else "dev"
    )

    dataset = QasperDatasetLoader(
        root / f"qasper-{split}-v0.3.json"
    )

    if args.scope == "pilot":
        manifest = json.loads(
            Path(
                "configs/benchmarks/"
                "qasper_pilot_v0.3.json"
            ).read_text(encoding="utf-8")
        )

        document_ids = [
            item["paper_id"]
            for item in manifest["documents"]
        ]

    else:
        document_ids = dataset.list_document_ids()

    totals = Counter()
    statuses = Counter()
    reports = []
    failures = []

    for paper_id in document_ids:
        try:
            record = dataset.get_document(paper_id)

            assert "qas" not in record

            adapted = QasperDocumentAdapter().adapt(
                record
            )

            questions = dataset.get_questions(
                paper_id
            )

            assert all(
                "answers" not in item
                for item in questions
            )

            gold = dataset.get_gold_annotations(
                paper_id
            )

            mapper = QasperEvidenceMapper(
                adapted.source_units,
                adapted.passages.passages,
            )

            mapped = mapper.map_annotations(gold)

            document_statuses = Counter()

            totals["documents"] += 1
            totals["questions"] += len(questions)
            totals["annotations"] += len(mapped)

            annotations = []

            for annotation in mapped:
                matches = annotation["matches"]

                if not matches:
                    totals[
                        "annotations_without_evidence"
                    ] += 1

                for match in matches:
                    statuses[match.status] += 1

                    document_statuses[
                        match.status
                    ] += 1

                    totals["evidence_entries"] += 1

                    if match.passage_ids:
                        totals[
                            "entries_with_passages"
                        ] += 1

                    if (
                        match.status in {
                            "exact_match",
                            "normalized_match",
                            "float_match",
                        }
                        and match.passage_ids
                    ):
                        totals[
                            "uniquely_mapped_entries"
                        ] += 1

                annotations.append({
                    **annotation,
                    "matches": [
                        asdict(match)
                        for match in matches
                    ],
                })

            reports.append({
                "paper_id": paper_id,
                "document_id": (
                    adapted.document.document_id
                ),
                "content_hash": (
                    adapted.document.content_hash
                ),
                "questions": questions,
                "gold_annotations": gold,
                "mapped_annotations": annotations,
                "mapping_statuses": dict(
                    document_statuses
                ),
            })

            print(
                paper_id,
                dict(document_statuses),
            )

        except Exception as exc:
            failures.append({
                "paper_id": paper_id,
                "error": str(exc),
            })

            print("FAILED:", paper_id, exc)

    denominator = totals["evidence_entries"]

    mapping_rate = (
        totals["entries_with_passages"]
        / denominator
        if denominator
        else None
    )

    unique_rate = (
        totals["uniquely_mapped_entries"]
        / denominator
        if denominator
        else None
    )

    report = {
        "dataset": "QASPER",
        "version": "0.3",
        "scope": args.scope,
        "selected_documents": len(document_ids),
        "totals": dict(totals),
        "mapping_statuses": dict(statuses),
        "mapping_rate": mapping_rate,
        "unique_mapping_rate": unique_rate,
        "failures": failures,
        "documents": reports,
    }

    output = root / (
        f"gold_evidence_audit_{args.scope}.json"
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("QASPER EVIDENCE AUDIT")
    print("=" * 60)

    print("Totals:", dict(totals))
    print("Mapping statuses:", dict(statuses))
    print("Mapping rate:", mapping_rate)
    print("Unique mapping rate:", unique_rate)
    print("Failed documents:", len(failures))
    print("Report:", output)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()