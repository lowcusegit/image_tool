# image_tool/src/qdrant_index.py

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vector_index import VectorIndex


class QdrantIndex(VectorIndex):
    """Qdrant-backed vector index for SIFT descriptor similarity search.

    Requires the optional ``qdrant-client`` package. When the package is not
    installed, :func:`create_qdrant_index` returns ``None`` so the caller can
    fall back to brute-force search.

    Args:
        url: Qdrant server URL. Pass ``None`` to use an in-memory instance.
        collection_name: Name of the Qdrant collection to use.
        vector_size: Dimensionality of the stored vectors (default 128 for SIFT).
        distance: Qdrant distance metric (default ``Distance.COSINE``).
    """

    def __init__(
        self,
        collection_name: str,
        *,
        url: str | None = None,
        vector_size: int = 128,
        distance: Any = None,
    ) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError:
            raise ImportError(
                "qdrant-client is required for QdrantIndex. "
                "Install it with: pip install qdrant-client"
            ) from None

        self._client = QdrantClient(url=url) if url else QdrantClient()
        self._collection_name = collection_name
        self._vector_size = vector_size
        self._distance = distance or Distance.COSINE
        self._ensure_collection(VectorParams(size=vector_size, distance=self._distance))

    def _ensure_collection(self, params: "VectorParams") -> None:
        from qdrant_client import models

        collections = [c.name for c in self._client.get_collections().collections]
        if self._collection_name not in collections:
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=params,
            )

    def add(self, record_id: str, vector: np.ndarray) -> None:
        flat = np.asarray(vector, dtype=np.float32).ravel()
        from qdrant_client.models import PointStruct

        self._client.upsert(
            collection_name=self._collection_name,
            points=[
                PointStruct(
                    id=record_id,
                    vector=flat.tolist(),
                )
            ],
        )

    def search(
        self,
        query: np.ndarray,
        top_k: int,
    ) -> list[tuple[str, float]]:
        flat = np.asarray(query, dtype=np.float32).ravel()
        hits = self._client.query_points(
            collection_name=self._collection_name,
            query=flat.tolist(),
            limit=top_k,
        )
        return [
            (str(hit.id), hit.score if hit.score is not None else 0.0)
            for hit in hits.points
        ]

    def delete(self, record_id: str) -> bool:
        from qdrant_client.models import PointIdsList

        result = self._client.delete(
            collection_name=self._collection_name,
            points_selector=PointIdsList(points=[record_id]),
        )
        return result.points_deleted > 0 if hasattr(result, "points_deleted") else True

    def count(self) -> int:
        info = self._client.get_collection(self._collection_name)
        return info.points_count if info is not None else 0

    def close(self) -> None:
        self._client.close()


def create_qdrant_index(
    collection_name: str,
    *,
    url: str | None = None,
    vector_size: int = 128,
) -> QdrantIndex | None:
    """Create a :class:`QdrantIndex` when ``qdrant-client`` is available.

    Returns:
        A new :class:`QdrantIndex`, or ``None`` if the optional dependency is
        not installed.
    """
    try:
        return QdrantIndex(collection_name, url=url, vector_size=vector_size)
    except ImportError:
        return None
