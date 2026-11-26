# image_tool/src/embedding_backend.py

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class EmbeddingResult:
    embedding: np.ndarray
    dimension: int
    normalized: bool = True


class ImageEmbeddingBackend(ABC):
    """Abstract interface for image embedding backends.

    Implementations may use local models, remote APIs, or mocks.
    """

    @abstractmethod
    def encode(self, image: Image.Image) -> EmbeddingResult:
        """Encode a PIL image into a normalized embedding vector.

        Args:
            image: A PIL Image in RGB mode.

        Returns:
            An :class:`EmbeddingResult` containing the embedding and metadata.
        """

    @abstractmethod
    def dimension(self) -> int:
        """Return the dimensionality of the embedding vectors."""


class MockEmbeddingBackend(ImageEmbeddingBackend):
    """Deterministic mock backend for testing.

    Generates vectors based on image pixel sums so that similar images
    produce similar embeddings.
    """

    def __init__(self, dimension: int = 16) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension

    def encode(self, image: Image.Image) -> EmbeddingResult:
        img = image if image.mode == "RGB" else image.convert("RGB")
        pixels = np.asarray(img, dtype=np.float32)
        channels = [pixels[:, :, c] for c in range(3)]
        h, w = pixels.shape[:2]
        rows = max(1, h // self._dimension)
        cols = max(1, w // self._dimension)
        parts: list[float] = []
        for ch in channels:
            for r in range(self._dimension):
                r_start = r * rows
                r_end = min(r_start + rows, h)
                for c in range(self._dimension):
                    c_start = c * cols
                    c_end = min(c_start + cols, w)
                    parts.append(np.mean(ch[r_start:r_end, c_start:c_end]))
        vec = np.array(parts[: self._dimension], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return EmbeddingResult(embedding=vec, dimension=self._dimension, normalized=True)

    def dimension(self) -> int:
        return self._dimension


class OpenAICompatibleEmbeddingBackend(ImageEmbeddingBackend):
    """Backend that queries an OpenAI-compatible endpoint (e.g. llama.cpp, Ollama).

    Requires the optional ``openai`` package. When it is not installed,
    the constructor raises ``ImportError`` with a helpful message.
    """

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "default",
        api_key: str = "no-key-required",
        dimension: int = 1024,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai is required for OpenAICompatibleEmbeddingBackend. "
                "Install it with: pip install openai"
            ) from None

        if not base_url:
            raise ValueError("base_url must not be empty")
        if dimension <= 0:
            raise ValueError("dimension must be positive")

        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model = model
        self._dimension = dimension

    def encode(self, image: Image.Image) -> EmbeddingResult:
        img = image if image.mode == "RGB" else image.convert("RGB")
        import io

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        data = buf.read().hex()

        response = self._client.embeddings.create(
            model=self._model,
            input=[{"image": data, "modalities": ["image"], "type": "image"}],
        )
        vector = np.array(response.data[0].embedding, dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return EmbeddingResult(embedding=vector, dimension=self._dimension, normalized=True)

    def dimension(self) -> int:
        return self._dimension
