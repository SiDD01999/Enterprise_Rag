"""
app/ingestion/embedder.py
=========================
Enterprise System Design: Swappable Embedder Abstraction

WHY THIS FILE EXISTS:
  Converts text chunks into dense vector representations (embeddings).
  These vectors encode semantic meaning — similar texts produce similar vectors.
  The vectors are stored in the DB and searched at query time.

DESIGN CHOICE — Abstract Base Class (same pattern as BaseLLMClient):
  Embedding providers change. Gemini launched text-embedding-004 after text-embedding-001.
  OpenAI changes pricing. We may need an air-gapped local model for regulated data.
  By hiding ALL providers behind BaseEmbedder, swapping is a one-line config change.
  Rule: application code only imports BaseEmbedder — never a concrete class directly.

DESIGN CHOICE — embed_batch() alongside embed():
  Embedding 50 chunks one-by-one = 50 HTTP round trips.
  Embedding 50 chunks in one batch call = 1 HTTP round trip.
  Batch is 50x faster at ingestion and significantly cheaper.
  Production rule: ALWAYS batch-embed at ingestion time.

EMBEDDING DIMENSIONS:
  Gemini text-embedding-004  → 768 dimensions
  OpenAI text-embedding-3-small → 1536 dimensions
  all-MiniLM-L6-v2 (local)  → 384 dimensions

  CRITICAL: You must use the same model (same dimensions) at ingestion AND retrieval.
  Mixing models = mathematically incompatible vector spaces = broken search.
"""

import hashlib
import os
from abc import ABC, abstractmethod
from typing import List, Optional

import httpx

DEFAULT_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768  # Configurable via outputDimensionality (768 matches pgvector schema)


class EmbedderError(Exception):
    """Raised when an embedding API call fails."""
    pass


class EmbedderTimeoutError(EmbedderError):
    """Raised when an embedding request times out."""
    pass


class BaseEmbedder(ABC):
    """
    Abstract contract every embedder must fulfill.

    Two methods only:
      embed()       → single text → single vector  (for query-time embedding)
      embed_batch() → many texts  → many vectors   (for ingestion-time bulk embedding)

    Concrete implementations: GeminiEmbedder, MockEmbedder.
    """

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Number of dimensions in the output vector. Must be consistent per model."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Embedding model identifier — stored alongside chunks for version tracking."""
        pass

    @abstractmethod
    async def embed(self, text: str) -> List[float]:
        """
        Embed a single text string.
        Used at query time to embed the user's question.
        """
        pass

    @abstractmethod
    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of text strings in one API call.
        Used at ingestion time to embed all chunks from a document.
        Always prefer this over calling embed() in a loop.
        """
        pass


class GeminiEmbedder(BaseEmbedder):
    """
    Production embedder using Google Gemini's text-embedding-004 model.

    Uses the REST API directly (no SDK dependency).
    Supports single embed and batch embed for efficiency.

    Task types (Gemini-specific optimization):
      RETRIEVAL_DOCUMENT → use when embedding chunks to store
      RETRIEVAL_QUERY    → use when embedding the user's search query
    These hints slightly improve retrieval quality.
    """

    def __init__(
        self,
        api_key: str = DEFAULT_GEMINI_API_KEY,
        timeout_seconds: float = 30.0,
    ):
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._model = GEMINI_EMBEDDING_MODEL
        self._dimensions = EMBEDDING_DIMENSIONS

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model

    async def embed(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> List[float]:
        """Single text → vector. Use task_type='RETRIEVAL_QUERY' at query time."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:embedContent?key={self.api_key}"
        )
        payload = {
            "model": f"models/{self._model}",
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
            "outputDimensionality": self._dimensions,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload)

            if response.status_code != 200:
                raise EmbedderError(
                    f"Gemini embedding API returned {response.status_code}: {response.text}"
                )

            data = response.json()
            return data["embedding"]["values"]

        except httpx.TimeoutException as exc:
            raise EmbedderTimeoutError(
                f"Gemini embedding timed out after {self.timeout_seconds}s"
            ) from exc
        except httpx.RequestError as exc:
            raise EmbedderError(f"Network error calling Gemini embeddings: {exc}") from exc

    async def embed_batch(
        self,
        texts: List[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> List[List[float]]:
        """
        Batch embed using Gemini's batchEmbedContents endpoint.
        One HTTP call for N texts — dramatically faster than N separate calls.
        Use task_type='RETRIEVAL_DOCUMENT' when embedding chunks to store.
        """
        if not texts:
            return []

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:batchEmbedContents?key={self.api_key}"
        )
        payload = {
            "requests": [
                {
                    "model": f"models/{self._model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task_type,
                    "outputDimensionality": self._dimensions,
                }
                for t in texts
            ]
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload)

            if response.status_code != 200:
                raise EmbedderError(
                    f"Gemini batch embedding returned {response.status_code}: {response.text}"
                )

            data = response.json()
            return [entry["values"] for entry in data["embeddings"]]

        except httpx.TimeoutException as exc:
            raise EmbedderTimeoutError(
                f"Gemini batch embedding timed out after {self.timeout_seconds}s"
            ) from exc
        except httpx.RequestError as exc:
            raise EmbedderError(f"Network error in batch embedding: {exc}") from exc


class MockEmbedder(BaseEmbedder):
    """
    Deterministic mock embedder for tests and local development.

    Enterprise Test Design Principle:
      Tests must NEVER call real embedding APIs.
      - Costs real money on every test run
      - Requires network access in CI
      - Makes tests flaky (network timeouts)

    MockEmbedder produces deterministic vectors by hashing the input text.
    Same text always → same vector. This makes similarity assertions possible in tests.

    It does NOT produce meaningful semantic similarity — "cat" and "kitten" won't
    be close. That's fine: tests verify PIPELINE WIRING, not ML quality.
    """

    def __init__(self, dimensions: int = EMBEDDING_DIMENSIONS):
        self._dimensions = dimensions
        self._model = "mock-embedder-v1"
        self.embed_call_count = 0
        self.batch_call_count = 0

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model

    def _deterministic_vector(self, text: str) -> List[float]:
        """
        Produces a stable fake vector from text using SHA-256 hashing.
        Same text → same vector every time → tests are reproducible.
        Values are in [-1, 1] range to mimic real embedding distributions.
        """
        # Hash the text to get a reproducible seed
        digest = hashlib.sha256(text.encode()).digest()
        vector = []
        for i in range(self._dimensions):
            # Use pairs of bytes to generate float in [-1, 1]
            byte_val = digest[i % len(digest)]
            vector.append((byte_val / 127.5) - 1.0)
        return vector

    async def embed(self, text: str) -> List[float]:
        self.embed_call_count += 1
        return self._deterministic_vector(text)

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        self.batch_call_count += 1
        return [self._deterministic_vector(t) for t in texts]


def get_embedder(api_key: Optional[str] = None) -> BaseEmbedder:
    """
    Factory function: returns the appropriate embedder from environment config.

    Environment variables:
      EMBEDDER_PROVIDER = "gemini" (default) | "mock"
      GEMINI_API_KEY    = your Gemini API key

    Same pattern as get_llm_client() — single point of configuration.
    """
    provider = os.getenv("EMBEDDER_PROVIDER", "gemini").strip().lower()

    if provider == "mock":
        return MockEmbedder()

    if provider == "gemini":
        key = api_key or os.getenv("GEMINI_API_KEY", DEFAULT_GEMINI_API_KEY)
        return GeminiEmbedder(api_key=key)

    raise ValueError(
        f"Unsupported EMBEDDER_PROVIDER: '{provider}'. Supported: 'gemini', 'mock'."
    )
