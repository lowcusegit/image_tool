from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from embedding_backend import (
    EmbeddingResult,
    ImageEmbeddingBackend,
    MockEmbeddingBackend,
)


def make_image(
    size: tuple[int, int] = (64, 64),
    color: tuple[int, int, int] = (220, 40, 40),
) -> Image.Image:
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, size[0] - 10, size[1] - 10), outline=(20, 20, 20), width=3)
    draw.line((0, 0, size[0], size[1]), fill=(255, 255, 255), width=2)
    return image


class MockEmbeddingBackendTests(unittest.TestCase):
    def test_encode_returns_correct_dimension(self) -> None:
        backend = MockEmbeddingBackend(dimension=16)
        image = make_image()
        result = backend.encode(image)

        self.assertEqual(result.dimension, 16)
        self.assertEqual(result.embedding.shape, (16,))

    def test_encode_returns_normalized_vector(self) -> None:
        backend = MockEmbeddingBackend(dimension=8)
        image = make_image()
        result = backend.encode(image)

        norm = np.linalg.norm(result.embedding)
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_encode_is_deterministic(self) -> None:
        backend = MockEmbeddingBackend(dimension=32)
        image = make_image()
        result1 = backend.encode(image)
        result2 = backend.encode(image)

        np.testing.assert_array_equal(result1.embedding, result2.embedding)

    def test_different_images_produce_different_embeddings(self) -> None:
        backend = MockEmbeddingBackend(dimension=16)
        image1 = make_image(color=(220, 40, 40))
        image2 = make_image(color=(40, 220, 40))

        result1 = backend.encode(image1)
        result2 = backend.encode(image2)

        distance = np.linalg.norm(result1.embedding - result2.embedding)
        self.assertGreater(distance, 0.01)

    def test_same_color_images_have_similar_embeddings(self) -> None:
        backend = MockEmbeddingBackend(dimension=16)
        image1 = make_image(color=(220, 40, 40))
        image2 = make_image(color=(220, 40, 40))

        result1 = backend.encode(image1)
        result2 = backend.encode(image2)

        np.testing.assert_array_almost_equal(result1.embedding, result2.embedding)

    def test_dimension_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            MockEmbeddingBackend(dimension=0)
        with self.assertRaises(ValueError):
            MockEmbeddingBackend(dimension=-1)

    def test_dimension_method_returns_configured_value(self) -> None:
        backend = MockEmbeddingBackend(dimension=64)
        self.assertEqual(backend.dimension(), 64)

    def test_encode_handles_grayscale_image(self) -> None:
        backend = MockEmbeddingBackend(dimension=8)
        gray_image = Image.new("L", (32, 32), 128)

        result = backend.encode(gray_image)

        self.assertEqual(result.dimension, 8)
        self.assertEqual(result.embedding.shape, (8,))


class OpenAICompatibleBackendTests(unittest.TestCase):
    def test_import_error_without_openai_package(self) -> None:
        from embedding_backend import OpenAICompatibleEmbeddingBackend

        with patch.dict("sys.modules", {"openai": None}):
            with self.assertRaises(ImportError):
                OpenAICompatibleEmbeddingBackend(base_url="http://localhost:8080/v1")

    def test_empty_base_url_rejected(self) -> None:
        from embedding_backend import OpenAICompatibleEmbeddingBackend

        with patch.dict("sys.modules", {"openai": MagicMock()}):
            with self.assertRaises(ValueError):
                OpenAICompatibleEmbeddingBackend(base_url="")

    def test_invalid_dimension_rejected(self) -> None:
        from embedding_backend import OpenAICompatibleEmbeddingBackend

        with patch.dict("sys.modules", {"openai": MagicMock()}):
            with self.assertRaises(ValueError):
                OpenAICompatibleEmbeddingBackend(base_url="http://test", dimension=0)


if __name__ == "__main__":
    unittest.main()
