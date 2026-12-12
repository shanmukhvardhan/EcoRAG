
"""OpenAI-compatible embedding backend for EcoRag.

Includes strict response-index validation and deterministic
input/output ordering.
"""

import math
import os

from ecorag.core.schemas import EmbeddingConfig


NODE_REPRESENTATION_VERSION = (
    "ecorag-node-semantic-v2-title-path"
)


class OpenAICompatibleEmbeddingModel:
    """EmbeddingModel implementation for compatible API servers."""

    def __init__(
        self,
        model_name: str = "bge-m3:latest",
        model_revision: str = "configured-endpoint",
        dimension: int = 1024,
        base_url: str | None = None,
        api_key: str | None = None,
        batch_size: int = 8,
        normalize: bool = True,
        client=None,
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name cannot be empty.")

        if not isinstance(model_revision, str) or not model_revision.strip():
            raise ValueError("model_revision cannot be empty.")

        if type(dimension) is not int or dimension <= 0:
            raise ValueError("dimension must be positive.")

        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if type(normalize) is not bool:
            raise ValueError("normalize must be a Boolean.")

        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize

        self.base_url = (
            base_url
            or os.getenv(
                "ECORAG_EMBEDDING_BASE_URL",
                "http://localhost:9997/v1",
            )
        )

        self.api_key = (
            api_key
            or os.getenv(
                "ECORAG_EMBEDDING_API_KEY",
                "not-empty",
            )
        )

        self._config = EmbeddingConfig(
            model_name=model_name,
            model_revision=model_revision,
            dimension=dimension,
            normalized=normalize,
            representation_version=NODE_REPRESENTATION_VERSION,
            dtype="float32",
        )

        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "Install openai to use this embedding backend."
                ) from exc

            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=120.0,
            )

        self.client = client

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    def _normalize_vector(
        self,
        vector,
    ) -> list[float]:
        """Validate dimensions, numeric values and normalization."""

        if not isinstance(vector, (list, tuple)):
            raise TypeError(
                "Embedding must be a list or tuple."
            )

        if len(vector) != self.config.dimension:
            raise ValueError(
                f"Expected {self.config.dimension} dimensions, "
                f"received {len(vector)}."
            )

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in vector
        ):
            raise ValueError(
                "Embedding contains invalid or non-finite values."
            )

        values = [
            float(value)
            for value in vector
        ]

        norm = math.sqrt(
            sum(value * value for value in values)
        )

        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError(
                "Embedding must have a finite, nonzero magnitude."
            )

        if self.normalize:
            values = [
                value / norm
                for value in values
            ]

            normalized_norm = math.sqrt(
                sum(value * value for value in values)
            )

            if not math.isclose(
                normalized_norm,
                1.0,
                rel_tol=0.0,
                abs_tol=1e-6,
            ):
                raise ValueError(
                    "Embedding normalization failed."
                )

        return values

    @staticmethod
    def _order_response_data(
        data,
        expected_count: int,
    ) -> list:
        """Validate response indices and restore input order."""

        try:
            items = list(data)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "Embedding endpoint returned invalid response data."
            ) from exc

        if len(items) != expected_count:
            raise RuntimeError(
                "Embedding endpoint returned an incorrect "
                "number of vectors."
            )

        ordered = [None] * expected_count

        for item in items:

            index = getattr(item, "index", None)

            if type(index) is not int:
                raise RuntimeError(
                    "Embedding response contains a missing "
                    "or invalid index."
                )

            if index < 0 or index >= expected_count:
                raise RuntimeError(
                    f"Embedding response index out of range: {index}."
                )

            if ordered[index] is not None:
                raise RuntimeError(
                    f"Duplicate embedding response index: {index}."
                )

            ordered[index] = item

        if any(item is None for item in ordered):
            raise RuntimeError(
                "Embedding response is missing one or more indices."
            )

        return ordered

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings in exactly the original input order."""

        if not isinstance(texts, list):
            raise TypeError("texts must be a list.")

        if not texts:
            return []

        if not all(
            isinstance(text, str) and text.strip()
            for text in texts
        ):
            raise ValueError(
                "Every input text must be a nonempty string."
            )

        results = []

        for start in range(
            0,
            len(texts),
            self.batch_size,
        ):

            batch = texts[
                start:start + self.batch_size
            ]

            response = self.client.embeddings.create(
                model=self.model_name,
                input=batch,
            )

            if not hasattr(response, "data"):
                raise RuntimeError(
                    "Embedding endpoint returned no data field."
                )

            ordered_data = self._order_response_data(
                response.data,
                len(batch),
            )

            for item in ordered_data:

                if not hasattr(item, "embedding"):
                    raise RuntimeError(
                        "Embedding response item has no embedding."
                    )

                results.append(
                    self._normalize_vector(
                        item.embedding
                    )
                )

        if len(results) != len(texts):
            raise RuntimeError(
                "Final embedding count does not match input count."
            )

        return results

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Generate one query embedding."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Query text cannot be empty."
            )

        return self.embed_documents([text])[0]
