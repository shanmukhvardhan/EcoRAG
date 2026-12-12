
"""OpenAI-compatible embedding backend for EcoRag."""

import math
import os

from ecorag.core.schemas import EmbeddingConfig


class OpenAICompatibleEmbeddingModel:
    """EmbeddingModel implementation for compatible API servers.

    Intended for BGE-M3 through Xinference or another
    OpenAI-compatible embedding endpoint.
    """

    def __init__(
        self,
        model_name: str = "bge-m3",
        model_revision: str = "configured-endpoint",
        dimension: int = 1024,
        base_url: str | None = None,
        api_key: str | None = None,
        batch_size: int = 8,
        normalize: bool = True,
        client=None,
    ):
        if not model_name.strip():
            raise ValueError("model_name cannot be empty.")

        if type(dimension) is not int or dimension <= 0:
            raise ValueError("dimension must be positive.")

        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be positive.")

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
            representation_version="ecorag-node-semantic-v1",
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
        vector: list[float],
    ) -> list[float]:

        if len(vector) != self.config.dimension:
            raise ValueError(
                f"Expected {self.config.dimension} dimensions, "
                f"received {len(vector)}."
            )

        values = [float(value) for value in vector]

        if not all(math.isfinite(value) for value in values):
            raise ValueError(
                "Embedding contains non-finite values."
            )

        if self.normalize:

            norm = math.sqrt(
                sum(value * value for value in values)
            )

            if norm == 0:
                raise ValueError(
                    "Cannot normalize a zero embedding."
                )

            values = [
                value / norm
                for value in values
            ]

        return values

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate document embeddings in input order."""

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

            data = list(response.data)

            if len(data) != len(batch):
                raise RuntimeError(
                    "Embedding endpoint returned an incorrect "
                    "number of vectors."
                )

            # API response order is made explicit using indices.
            data.sort(
                key=lambda item: item.index
            )

            for item in data:
                results.append(
                    self._normalize_vector(
                        item.embedding
                    )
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
