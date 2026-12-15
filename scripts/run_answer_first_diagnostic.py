
"""Replay frozen evidence using the experimental answer-first assessor."""

import argparse
import json
import time
import urllib.request

from dataclasses import asdict
from pathlib import Path

from ecorag.core.schemas import (
    Passage,
    BenchmarkSourceSpan,
)

from ecorag.models.llm_client import (
    OpenAICompatibleLLM,
)

from ecorag.online.requirement_types import Requirement

from ecorag.online.answer_first_assessor import (
    AnswerFirstEvidenceAssessor,
)


def restore_passage(item):

    data = dict(item["passage"])

    spans = []

    for span in data["source_spans"]:

        span_data = dict(span)

        if span_data.pop("source_type") != "benchmark":
            raise ValueError(
                "Expected benchmark evidence."
            )

        spans.append(
            BenchmarkSourceSpan(**span_data)
        )

    data["source_spans"] = spans

    return Passage(**data)


def model_revision(server, model_name):

    with urllib.request.urlopen(
        server.rstrip("/") + "/api/tags",
        timeout=30,
    ) as response:

        models = json.load(response)["models"]

    for model in models:

        if model["name"] == model_name:
            return model["digest"]

    raise ValueError(
        f"Model not installed: {model_name}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "qwen2.5:3b",
            "qwen2.5:7b",
        ],
    )

    parser.add_argument(
        "--server",
        default="http://127.0.0.1:11434",
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "experiments/qasper/"
            "ecorag_adaptive_pilot_002.json"
        ),
    )

    parser.add_argument(
        "--stage",
        choices=[
            "initial",
            "expanded",
            "final",
            "all",
        ],
        default="final",
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)

    source = json.loads(
        args.source.read_text(
            encoding="utf-8"
        )
    )

    revision = model_revision(
        args.server,
        args.model,
    )

    llm = OpenAICompatibleLLM(
        model_name=args.model,
        base_url=args.server.rstrip("/") + "/v1",
        api_key="ollama",
        temperature=0.0,
        timeout=300.0,
        json_mode=True,
    )

    assessor = AnswerFirstEvidenceAssessor(llm)

    stages = (
        ("initial", "expanded", "final")
        if args.stage == "all"
        else (args.stage,)
    )

    results = []

    for row in source["results"]:

        diagnostic = row["diagnostics"]

        requirements = tuple(
            Requirement(**item)
            for item in diagnostic[
                "decomposition"
            ]["requirements"]
        )

        for stage in stages:

            evidence = diagnostic[
                f"{stage}_passages"
            ]

            passages = [
                restore_passage(item)
                for item in evidence
            ]

            metadata_start = len(
                llm.generation_metadata
            )

            start = time.perf_counter()

            coverage = assessor.assess(
                row["question"],
                requirements,
                passages,
            )

            elapsed = time.perf_counter() - start

            print("\n" + "=" * 60)
            print("Question:", row["question"])
            print("Stage:", stage)

            print(
                "Original 3B:",
                [
                    item["status"]
                    for item in diagnostic[
                        f"{stage}_coverage"
                    ]["assessments"]
                ],
            )

            for assessment in coverage.assessments:

                print(
                    "Answer-first:",
                    assessment.status.value,
                )

                print(
                    "Details:",
                    assessment.rationale,
                )

            print(
                "Fallback:",
                coverage.used_fallback,
            )

            print(
                "Seconds:",
                round(elapsed, 2),
                flush=True,
            )

            results.append({
                "document_id": row["document_id"],
                "question_id": row["question_id"],
                "question": row["question"],
                "stage": stage,
                "original_coverage": diagnostic[
                    f"{stage}_coverage"
                ],
                "answer_first_coverage": asdict(
                    coverage
                ),
                "estimated_coverage":
                    coverage.estimated_coverage,
                "seconds": elapsed,
                "generation_metadata":
                    llm.generation_metadata[
                        metadata_start:
                    ],
                "evidence": evidence,
            })

    if not results:
        raise ValueError(
            "No assessments were executed."
        )

    report = {
        "experiment":
            "explicit_answer_first_assessment",

        "model": args.model,

        "model_revision": revision,

        "temperature": 0.0,

        "json_mode": True,

        "source": str(args.source),

        "stage": args.stage,

        "assessment_count": len(results),

        "fallback_count": sum(
            row["answer_first_coverage"][
                "used_fallback"
            ]
            for row in results
        ),

        "mean_estimated_coverage": sum(
            row["estimated_coverage"]
            for row in results
        ) / len(results),

        "mean_seconds": sum(
            row["seconds"]
            for row in results
        ) / len(results),

        "results": results,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nASSESSMENTS:", report["assessment_count"])

    print("FALLBACKS:", report["fallback_count"])

    print(
        "ESTIMATED COVERAGE:",
        report["mean_estimated_coverage"],
    )

    print("MEAN SECONDS:", report["mean_seconds"])

    print("SAVED:", args.output)


if __name__ == "__main__":
    main()
