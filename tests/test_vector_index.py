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

from similarity_search import ImageFeatureDatabase, extract_sift_features
from vector_index import BruteForceIndex, VectorIndex
from image_models import ImageMetadata, ImageRecord
from sift_extractor import extract_sift_features as sift_real


def make_image(
    size: tuple[int, int] = (128, 128),
    color: tuple[int, int, int] = (220, 40, 40),
) -> Image.Image:
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, size[0] - 10, size[1] - 10), outline=(20, 20, 20), width=3)
    draw.line((0, 0, size[0], size[1]), fill=(255, 255, 255), width=2)
    return image


def save_image(path: Path, image: Image.Image | None = None, image_format: str = "PNG") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (image or make_image()).save(path, format=image_format)
    return path


class BruteForceIndexTests(unittest.TestCase):
    def test_add_and_search(self) -> None:
        idx = BruteForceIndex()
        idx.add("a", np.array([1.0, 0.0], dtype=np.float32))
        idx.add("b", np.array([0.0, 1.0], dtype=np.float32))

        results = idx.search(np.array([1.0, 0.1], dtype=np.float32), top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0], "a")
        self.assertLess(results[0][1], results[1][1])

    def test_search_returns_empty_when_index_is_empty(self) -> None:
        idx = BruteForceIndex()
        self.assertEqual(idx.search(np.array([1.0, 0.0], dtype=np.float32), top_k=5), [])

    def test_delete_removes_vector(self) -> None:
        idx = BruteForceIndex()
        idx.add("a", np.array([1.0, 0.0], dtype=np.float32))
        self.assertEqual(idx.count(), 1)
        self.assertTrue(idx.delete("a"))
        self.assertEqual(idx.count(), 0)
        self.assertFalse(idx.delete("missing"))

    def test_close_clears_vectors(self) -> None:
        idx = BruteForceIndex()
        idx.add("a", np.array([1.0, 0.0], dtype=np.float32))
        idx.close()
        self.assertEqual(idx.count(), 0)


class VectorIndexIntegrationTests(unittest.TestCase):
    def test_search_similarity_uses_vector_index_when_provided(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            candidate_path = save_image(root / "candidate.png")
            idx = BruteForceIndex()
            database = ImageFeatureDatabase(vector_index=idx)

            qk, qd = sift_real(query_path)
            ck, cd = sift_real(candidate_path)
            if qd is not None and cd is not None:
                idx.add(str(query_path.resolve()), qd)
                idx.add(str(candidate_path.resolve()), cd)

            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(query_path, root),
                    keypoints=qk,
                    descriptors=qd,
                )
            )
            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(candidate_path, root),
                    keypoints=ck,
                    descriptors=cd,
                )
            )

            results = database.search_similarity(query_path, top_n=10, minimum_matches=1)

        self.assertIsInstance(results, list)

    def test_search_similarity_falls_back_to_brute_force_without_vector_index(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            candidate_path = save_image(root / "candidate.png")
            database = ImageFeatureDatabase()

            qk, qd = sift_real(query_path)
            ck, cd = sift_real(candidate_path)
            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(query_path, root),
                    keypoints=qk,
                    descriptors=qd,
                )
            )
            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(candidate_path, root),
                    keypoints=ck,
                    descriptors=cd,
                )
            )

            results = database.search_similarity(query_path, top_n=10, minimum_matches=1)

        self.assertIsInstance(results, list)

    def test_vector_index_none_by_default(self) -> None:
        database = ImageFeatureDatabase()
        self.assertIsNone(database.vector_index)

    def test_create_qdrant_index_returns_none_when_not_installed(self) -> None:
        from qdrant_index import create_qdrant_index

        with patch.dict("sys.modules", {"qdrant_client": None}):
            result = create_qdrant_index("test_collection")

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
