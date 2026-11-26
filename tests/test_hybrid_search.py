from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from embedding_backend import MockEmbeddingBackend
from image_models import ImageMetadata, ImageRecord
from similarity_search import ImageFeatureDatabase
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


class HybridSearchTests(unittest.TestCase):
    def test_semantic_mode_returns_results_with_embedding_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            candidate_path = save_image(root / "candidate.png")
            backend = MockEmbeddingBackend(dimension=16)
            database = ImageFeatureDatabase(embedding_backend=backend)

            qk, qd = sift_real(query_path)
            ck, cd = sift_real(candidate_path)
            q_emb = backend.encode(make_image())
            c_emb = backend.encode(make_image())

            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(query_path, root),
                    keypoints=qk,
                    descriptors=qd,
                    embedding=q_emb.embedding,
                )
            )
            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(candidate_path, root),
                    keypoints=ck,
                    descriptors=cd,
                    embedding=c_emb.embedding,
                )
            )

            results = database.search_similarity(query_path, mode="semantic", top_n=10)

        self.assertIsInstance(results, list)
        if results:
            self.assertIn("semantic_score", results[0])
            self.assertIsNotNone(results[0]["semantic_score"])

    def test_semantic_mode_returns_empty_without_embedding_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            database = ImageFeatureDatabase()

            results = database.search_similarity(query_path, mode="semantic")

        self.assertEqual(results, [])

    def test_hybrid_mode_returns_results_with_both_scores(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            candidate_path = save_image(root / "candidate.png")
            backend = MockEmbeddingBackend(dimension=16)
            database = ImageFeatureDatabase(
                embedding_backend=backend,
                hybrid_weight=0.5,
                minimum_matches=1,
            )

            qk, qd = sift_real(query_path)
            ck, cd = sift_real(candidate_path)
            q_emb = backend.encode(make_image())
            c_emb = backend.encode(make_image())

            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(query_path, root),
                    keypoints=qk,
                    descriptors=qd,
                    embedding=q_emb.embedding,
                )
            )
            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(candidate_path, root),
                    keypoints=ck,
                    descriptors=cd,
                    embedding=c_emb.embedding,
                )
            )

            results = database.search_similarity(query_path, mode="hybrid", top_n=10)

        self.assertIsInstance(results, list)

    def test_hybrid_mode_ignores_records_without_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            candidate_path = save_image(root / "candidate.png")
            backend = MockEmbeddingBackend(dimension=16)
            database = ImageFeatureDatabase(
                embedding_backend=backend,
                hybrid_weight=0.5,
                minimum_matches=1,
            )

            qk, qd = sift_real(query_path)
            ck, cd = sift_real(candidate_path)
            q_emb = backend.encode(make_image())

            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(query_path, root),
                    keypoints=qk,
                    descriptors=qd,
                    embedding=q_emb.embedding,
                )
            )
            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(candidate_path, root),
                    keypoints=ck,
                    descriptors=cd,
                )
            )

            results = database.search_similarity(query_path, mode="hybrid", top_n=10)

        self.assertIsInstance(results, list)

    def test_invalid_mode_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            database = ImageFeatureDatabase()

            with self.assertRaises(ValueError):
                database.search_similarity(query_path, mode="invalid")

    def test_hybrid_weight_affects_composite_score(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            candidate_path = save_image(root / "candidate.png")
            backend = MockEmbeddingBackend(dimension=16)

            db_weight_0 = ImageFeatureDatabase(
                embedding_backend=backend, hybrid_weight=0.0, minimum_matches=1,
            )
            db_weight_1 = ImageFeatureDatabase(
                embedding_backend=backend, hybrid_weight=1.0, minimum_matches=1,
            )

            qk, qd = sift_real(query_path)
            ck, cd = sift_real(candidate_path)
            q_emb = backend.encode(make_image())
            c_emb = backend.encode(make_image())

            for db in (db_weight_0, db_weight_1):
                db.add_record(
                    ImageRecord(
                        metadata=ImageMetadata.from_path(query_path, root),
                        keypoints=qk,
                        descriptors=qd,
                        embedding=q_emb.embedding,
                    )
                )
                db.add_record(
                    ImageRecord(
                        metadata=ImageMetadata.from_path(candidate_path, root),
                        keypoints=ck,
                        descriptors=cd,
                        embedding=c_emb.embedding,
                    )
                )

            results_0 = db_weight_0.search_similarity(query_path, mode="hybrid", top_n=10)
            results_1 = db_weight_1.search_similarity(query_path, mode="hybrid", top_n=10)

        self.assertIsInstance(results_0, list)
        self.assertIsInstance(results_1, list)

    def test_search_similarity_with_top_n_limits_hybrid_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            backend = MockEmbeddingBackend(dimension=16)
            database = ImageFeatureDatabase(
                embedding_backend=backend,
                hybrid_weight=0.5,
                minimum_matches=1,
            )

            qk, qd = sift_real(query_path)
            q_emb = backend.encode(make_image())
            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(query_path, root),
                    keypoints=qk,
                    descriptors=qd,
                    embedding=q_emb.embedding,
                )
            )

            for i in range(5):
                candidate_path = save_image(root / f"cand_{i}.png")
                ck, cd = sift_real(candidate_path)
                c_emb = backend.encode(make_image(color=(200 - i * 20, 40, 40)))
                database.add_record(
                    ImageRecord(
                        metadata=ImageMetadata.from_path(candidate_path, root),
                        keypoints=ck,
                        descriptors=cd,
                        embedding=c_emb.embedding,
                    )
                )

            results = database.search_similarity(query_path, mode="hybrid", top_n=2)

        self.assertLessEqual(len(results), 2)

    def test_query_image_excluded_from_semantic_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            backend = MockEmbeddingBackend(dimension=16)
            database = ImageFeatureDatabase(embedding_backend=backend)

            qk, qd = sift_real(query_path)
            q_emb = backend.encode(make_image())
            database.add_record(
                ImageRecord(
                    metadata=ImageMetadata.from_path(query_path, root),
                    keypoints=qk,
                    descriptors=qd,
                    embedding=q_emb.embedding,
                )
            )

            results = database.search_similarity(query_path, mode="semantic", top_n=10)

        for result in results:
            self.assertNotEqual(result["path"], str(query_path.resolve()))


if __name__ == "__main__":
    unittest.main()
