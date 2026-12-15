
"""Temporary evidence identifiers for structured LLM prompts."""

from collections.abc import Sequence

from ecorag.core.schemas import Passage


class EvidenceAliases:
    """Map prompt-local aliases to persistent passage identifiers."""

    def __init__(
        self,
        passages: Sequence[Passage],
    ) -> None:

        self.alias_to_id: dict[str, str] = {}
        self.id_to_alias: dict[str, str] = {}

        for position, passage in enumerate(
            passages,
            start=1,
        ):

            passage_id = passage.passage_id

            if passage_id in self.id_to_alias:
                raise ValueError(
                    "Duplicate passage identifier."
                )

            alias = f"P{position}"

            self.alias_to_id[alias] = passage_id
            self.id_to_alias[passage_id] = alias

    def alias(self, passage_id: str) -> str:

        return self.id_to_alias[passage_id]

    def resolve(self, alias: str) -> str:

        if alias not in self.alias_to_id:
            raise ValueError(
                f"Unknown evidence alias: {alias}"
            )

        return self.alias_to_id[alias]

    def records(
        self,
        passages: Sequence[Passage],
    ) -> list[dict]:

        return [
            {
                "passage_id": self.alias(
                    passage.passage_id
                ),
                "section_path": passage.section_path,
                "original_text": passage.original_text,
            }
            for passage in passages
        ]
