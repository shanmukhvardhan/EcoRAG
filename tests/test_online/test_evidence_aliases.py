
from dataclasses import replace

import pytest

from ecorag.online.evidence_aliases import EvidenceAliases


def test_alias_round_trip(synthetic_index):

    original = synthetic_index.get_passage("P1")

    passage = replace(
        original,
        passage_id="DOCUMENT::PAGE::BLOCK::0001",
    )

    aliases = EvidenceAliases([passage])

    assert aliases.alias(
        passage.passage_id
    ) == "P1"

    assert aliases.resolve(
        "P1"
    ) == passage.passage_id


def test_multiple_passage_aliases(synthetic_index):

    passages = [
        synthetic_index.get_passage("P1"),
        synthetic_index.get_passage("P2"),
    ]

    aliases = EvidenceAliases(passages)

    assert aliases.resolve("P1") == "P1"
    assert aliases.resolve("P2") == "P2"


def test_unknown_alias_rejected(synthetic_index):

    passage = synthetic_index.get_passage("P1")

    aliases = EvidenceAliases([passage])

    with pytest.raises(ValueError):

        aliases.resolve("P999")


def test_duplicate_passage_rejected(synthetic_index):

    passage = synthetic_index.get_passage("P1")

    with pytest.raises(ValueError):

        EvidenceAliases([passage, passage])


def test_original_evidence_preserved(synthetic_index):

    passage = synthetic_index.get_passage("P1")

    aliases = EvidenceAliases([passage])

    record = aliases.records([passage])[0]

    assert record["original_text"] == (
        passage.original_text
    )

    assert record["section_path"] == (
        passage.section_path
    )
