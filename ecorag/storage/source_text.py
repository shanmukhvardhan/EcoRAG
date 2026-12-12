"""In-memory original source-text storage for EcoRAG.

Source records are scoped to document identity and revision.
Original source text is preserved without modification.
"""


class InMemorySourceTextResolver:
    """Development implementation of SourceTextResolver."""

    def __init__(self):
        self._pdf_blocks: dict[
            tuple[str, str, int, str],
            str,
        ] = {}

        self._benchmark_units: dict[
            tuple[str, str, str],
            str,
        ] = {}

    @staticmethod
    def _validate_identifier(
        value: str,
        name: str,
    ) -> None:
        if (
            not isinstance(value, str)
            or not value.strip()
        ):
            raise ValueError(
                f"{name} must be a nonempty string."
            )

    @classmethod
    def _validate_document_identity(
        cls,
        document_id: str,
        document_version: str,
    ) -> None:
        cls._validate_identifier(
            document_id,
            "document_id",
        )

        cls._validate_identifier(
            document_version,
            "document_version",
        )

    @staticmethod
    def _validate_page_index(
        page_index: int,
    ) -> None:
        if (
            type(page_index) is not int
            or page_index < 0
        ):
            raise ValueError(
                "page_index must be a nonnegative integer."
            )

    @staticmethod
    def _validate_text(
        text: str,
    ) -> None:
        if not isinstance(text, str):
            raise TypeError(
                "Original source text must be a string."
            )

    def add_pdf_block(
        self,
        document_id: str,
        document_version: str,
        page_index: int,
        block_id: str,
        text: str,
    ) -> None:
        """Register an original extracted PDF block."""

        self._validate_document_identity(
            document_id,
            document_version,
        )

        self._validate_page_index(page_index)

        self._validate_identifier(
            block_id,
            "block_id",
        )

        self._validate_text(text)

        key = (
            document_id,
            document_version,
            page_index,
            block_id,
        )

        if key in self._pdf_blocks:
            raise ValueError(
                f"Duplicate PDF source block: {key}."
            )

        self._pdf_blocks[key] = text

    def add_benchmark_unit(
        self,
        document_id: str,
        document_version: str,
        source_unit_id: str,
        text: str,
    ) -> None:
        """Register an original benchmark source unit."""

        self._validate_document_identity(
            document_id,
            document_version,
        )

        self._validate_identifier(
            source_unit_id,
            "source_unit_id",
        )

        self._validate_text(text)

        key = (
            document_id,
            document_version,
            source_unit_id,
        )

        if key in self._benchmark_units:
            raise ValueError(
                f"Duplicate benchmark source unit: {key}."
            )

        self._benchmark_units[key] = text

    def get_pdf_block_text(
        self,
        document_id: str,
        document_version: str,
        page_index: int,
        block_id: str,
    ) -> str:
        self._validate_document_identity(
            document_id,
            document_version,
        )

        self._validate_page_index(page_index)

        self._validate_identifier(
            block_id,
            "block_id",
        )

        key = (
            document_id,
            document_version,
            page_index,
            block_id,
        )

        return self._pdf_blocks[key]

    def get_benchmark_unit_text(
        self,
        document_id: str,
        document_version: str,
        source_unit_id: str,
    ) -> str:
        self._validate_document_identity(
            document_id,
            document_version,
        )

        self._validate_identifier(
            source_unit_id,
            "source_unit_id",
        )

        key = (
            document_id,
            document_version,
            source_unit_id,
        )

        return self._benchmark_units[key]
