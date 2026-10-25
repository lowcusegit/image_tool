# image_tool/src/vector_index.py

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class VectorIndex(ABC):
    """Abstract interface for a vector similarity index.

    Implementations may use ANN libraries (e.g. Qdrant, FAISS) or fall back
    to brute-force search. The index is keyed by a string identifier that
    typically corresponds to a record's normalized path.
    """

    @abstractmethod
    def add(self, record_id: str, vector: np.ndarray) -> None:
        """Add a vector to the index.

        Args:
            record_id: Unique string identifier for the record.
            vector: A 1-D or 2-D numpy array representing the vector.
        """

    @abstractmethod
    def search(
        self,
        query: np.ndarray,
        top_k: int,
    ) -> list[tuple[str, float]]:
        """Search for the nearest neighbours of *query*.

        Args:
            query: A 1-D or 2-D numpy array representing the query vector.
            top_k: Maximum number of results to return.

        Returns:
            A list of ``(record_id, distance)`` tuples, sorted by distance
            ascending (lower is better).
        """

    @abstractmethod
    def delete(self, record_id: str) -> bool:
        """Remove a vector from the index.

        Args:
            record_id: The identifier of the vector to remove.

        Returns:
            ``True`` if the vector was found and removed, otherwise ``False``.
        """

    @abstractmethod
    def count(self) -> int:
        """Return the number of vectors in the index."""

    @abstractmethod
    def close(self) -> None:
        """Release any resources held by the index."""


class BruteForceIndex(VectorIndex):
    """A simple brute-force cosine-similarity index for testing and small datasets."""

    def __init__(self) -> None:
        self._vectors: dict[str, np.ndarray] = {}

    def add(self, record_id: str, vector: np.ndarray) -> None:
        self._vectors[record_id] = np.asarray(vector, dtype=np.float32).ravel()

    def search(self, query: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        query_vec = np.asarray(query, dtype=np.float32).ravel()
        if not self._vectors:
            return []
        distances: list[tuple[str, float]] = []
        for rid, vec in self._vectors.items():
            norm_q = np.linalg.norm(query_vec)
            norm_v = np.linalg.norm(vec)
            if norm_q == 0 or norm_v == 0:
                dist = 0.0
            else:
                dist = 1.0 - float(np.dot(query_vec, vec) / (norm_q * norm_v))
            distances.append((rid, dist))
        distances.sort(key=lambda item: item[1])
        return distances[:top_k]

    def delete(self, record_id: str) -> bool:
        return self._vectors.pop(record_id, None) is not None

    def count(self) -> int:
        return len(self._vectors)

    def close(self) -> None:
        self._vectors.clear()
