from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw
import imagehash
import numpy as np


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from image_hasher import calculate_phash, get_hamming_distance
from image_loader import discover_image_files, load_image
from image_models import (
    DatabaseBuildResult,
    ImageFeatureDatabase,
    ImageMetadata,
    ImageRecord,
)
from main import build_feature_database
from sift_extractor import extract_sift_features
from similarity_search import ImageFeatureDatabase as SearchDatabase
from duplicate_finder import (
    DuplicateGroup,
    find_duplicate_groups,
    find_duplicates,
    format_duplicate_groups,
)


def make_image(size: tuple[int, int] = (64, 64), color=(220, 40, 40)) -> Image.Image:
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, size[0] - 10, size[1] - 10), outline=(20, 20, 20), width=3)
    draw.line((0, 0, size[0], size[1]), fill=(255, 255, 255), width=2)
    return image


def save_image(path: Path, image: Image.Image | None = None, image_format: str = "PNG") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (image or make_image()).save(path, format=image_format)
    return path


class ImageLoaderTests(unittest.TestCase):
    def test_load_image_loads_generated_image_as_rgb(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = save_image(Path(temp_dir) / "sample.png", make_image())

            image = load_image(image_path)

        self.assertIsNotNone(image)
        assert image is not None
        self.assertEqual(image.mode, "RGB")

    def test_load_image_converts_grayscale_image_to_rgb(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = save_image(
                Path(temp_dir) / "gray.png",
                Image.new("L", (32, 32), 128),
            )

            image = load_image(image_path)

        self.assertIsNotNone(image)
        assert image is not None
        self.assertEqual(image.mode, "RGB")

    def test_load_image_rejects_missing_and_corrupt_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            corrupt_path = root / "corrupt.jpg"
            corrupt_path.write_bytes(b"not an image")

            self.assertIsNone(load_image(root / "missing.jpg"))
            self.assertIsNone(load_image(corrupt_path))

    def test_calculate_phash_is_deterministic_and_identical_images_have_zero_distance(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_path = save_image(root / "first.png")
            second_path = save_image(root / "second.png")

            first_hash = calculate_phash(first_path)
            second_hash = calculate_phash(first_path)
            other_hash = calculate_phash(second_path)

        self.assertIsNotNone(first_hash)
        self.assertIsNotNone(second_hash)
        self.assertIsNotNone(other_hash)
        assert first_hash is not None
        assert second_hash is not None
        assert other_hash is not None
        self.assertEqual(first_hash, second_hash)
        self.assertEqual(get_hamming_distance(first_hash, second_hash), 0)
        self.assertEqual(get_hamming_distance(first_hash, other_hash), 0)

    def test_calculate_phash_rejects_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            corrupt_path = Path(temp_dir) / "corrupt.png"
            corrupt_path.write_bytes(b"not an image")

            self.assertIsNone(calculate_phash(corrupt_path))


class ImageDiscoveryTests(unittest.TestCase):
    def test_discover_image_files_finds_nested_images_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_image(root / "top.jpg")
            save_image(root / "nested" / "lower.PNG")
            save_image(root / "nested" / "another.webp")
            (root / "nested" / "deeper").mkdir(parents=True)
            save_image(root / "nested" / "deeper" / "deepest.bmp")
            (root / "notes.txt").write_text("not an image", encoding="utf-8")

            paths = discover_image_files(root)

        self.assertEqual(
            paths,
            sorted(path.resolve() for path in paths),
        )
        self.assertEqual(len(paths), 4)
        self.assertTrue(any(path.name == "lower.PNG" for path in paths))
        self.assertTrue(any(path.name == "deepest.bmp" for path in paths))

    def test_discover_image_files_can_scan_only_top_level(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_image(root / "top.jpg")
            save_image(root / "nested" / "lower.png")

            paths = discover_image_files(root, recursive=False)

        self.assertEqual(paths, [(root / "top.jpg").resolve()])

    def test_discover_image_files_rejects_corrupt_image_content(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_image(root / "valid.png")
            corrupt_path = root / "corrupt.jpg"
            corrupt_path.write_bytes(b"not an image")

            paths = discover_image_files(root)

        self.assertEqual(paths, [(root / "valid.png").resolve()])

    def test_discover_image_files_honors_configured_formats(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_image(root / "included.png")
            save_image(root / "excluded.webp")

            paths = discover_image_files(root, supported_formats={".png"})

        self.assertEqual(paths, [(root / "included.png").resolve()])

    def test_calculate_phash_handles_large_image_with_bounded_processing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = save_image(Path(temp_dir) / "large.png", make_image((1200, 1200)))

            image_hash = calculate_phash(image_path, hash_size=8, max_dimension=256)

        self.assertIsNotNone(image_hash)
        assert image_hash is not None
        self.assertEqual(len(str(image_hash)), 16)


class ImageRecordTests(unittest.TestCase):
    def test_image_metadata_records_complete_path_and_file_details(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = save_image(root / "nested" / "sample.png", make_image((80, 60)))

            metadata = ImageMetadata.from_path(image_path, root)

        self.assertEqual(metadata.path, image_path.resolve())
        self.assertEqual(metadata.relative_path, Path("nested") / "sample.png")
        self.assertEqual(metadata.filename, "sample.png")
        self.assertEqual((metadata.width, metadata.height), (80, 60))
        self.assertGreater(metadata.size_bytes, 0)
        self.assertEqual(metadata.image_format, "PNG")
        self.assertGreater(metadata.modified_at, 0)

    def test_database_stores_duplicate_basenames_by_complete_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_path = save_image(root / "folder_a" / "same.png")
            second_path = save_image(root / "folder_b" / "same.png")
            database = ImageFeatureDatabase()
            first = ImageRecord(ImageMetadata.from_path(first_path, root))
            second = ImageRecord(ImageMetadata.from_path(second_path, root))

            database.add_record(first)
            database.add_record(second)

            self.assertEqual(len(database), 2)
            self.assertIs(database.get_by_path(first_path), first)
            self.assertIs(database.get_by_path(second_path), second)

    def test_database_update_and_remove_are_path_based(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = save_image(root / "images" / "sample.png")
            database = ImageFeatureDatabase()
            original = ImageRecord(ImageMetadata.from_path(image_path, root))
            updated = ImageRecord(
                ImageMetadata.from_path(image_path, root),
                phash="0000000000000000",
            )

            database.add_record(original)
            database.add_record(updated)
            self.assertEqual(len(database), 1)
            self.assertEqual(database.get_by_path(image_path), updated)

            self.assertTrue(database.remove_by_path(str(image_path)))
            self.assertFalse(database.remove_by_path(image_path))
            self.assertEqual(len(database), 0)

    def test_image_record_serializes_and_restores_feature_data(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = save_image(root / "images" / "sample.png")
            record = ImageRecord(
                metadata=ImageMetadata.from_path(image_path, root),
                phash="0123456789abcdef",
                descriptors=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            )

            restored = ImageRecord.from_dict(record.to_dict())

        self.assertEqual(restored, record)
        self.assertEqual(restored.descriptors.dtype, np.float32)


class DatabaseBuildTests(unittest.TestCase):
    def test_build_feature_database_processes_nested_images_and_skips_corrupt_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_image(root / "nested" / "first.png")
            save_image(root / "nested" / "second.png")
            corrupt_path = root / "corrupt.jpg"
            corrupt_path.write_bytes(b"not an image")
            database = ImageFeatureDatabase()

            result = build_feature_database(
                database,
                root,
                recursive=True,
                extract_sift=False,
            )

        self.assertEqual(result.discovered, 2)
        self.assertEqual(result.processed, 2)
        self.assertEqual(result.failed, 0)
        self.assertEqual(len(database), 2)
        self.assertTrue(all(record.phash for record in database.records()))

    def test_build_feature_database_keeps_duplicate_basenames_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_image(root / "folder_a" / "same.png")
            save_image(root / "folder_b" / "same.png")
            database = ImageFeatureDatabase()

            build_feature_database(database, root, extract_sift=False)

        self.assertEqual(len(database), 2)
        self.assertEqual(
            {record.metadata.filename for record in database.records()},
            {"same.png"},
        )


class DuplicateFinderTests(unittest.TestCase):
    def test_find_duplicate_groups_forms_connected_components(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_path = save_image(root / "first.png")
            second_path = save_image(root / "second.png")
            third_path = save_image(root / "third.png")
            records = [
                ImageRecord(ImageMetadata.from_path(first_path, root), phash="0000000000000000"),
                ImageRecord(ImageMetadata.from_path(second_path, root), phash="0000000000000001"),
                ImageRecord(ImageMetadata.from_path(third_path, root), phash="0000000000000003"),
            ]

            groups = find_duplicate_groups(records, threshold=1, top_n=None)

        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0].images), 3)
        self.assertEqual(groups[0].minimum_distance, 1)
        self.assertEqual(len(groups[0].pairs), 2)

    def test_find_duplicate_groups_honors_top_n_and_excludes_invalid_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_path = save_image(root / "first.png")
            second_path = save_image(root / "second.png")
            records = [
                ImageRecord(ImageMetadata.from_path(first_path, root), phash="not-a-hash"),
                ImageRecord(ImageMetadata.from_path(second_path, root), phash="0000000000000000"),
            ]

            self.assertEqual(find_duplicate_groups(records), [])
            self.assertEqual(find_duplicate_groups(records, top_n=0), [])

    def test_find_duplicates_returns_full_paths_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_path = save_image(root / "nested" / "first.png")
            second_path = save_image(root / "nested" / "second.png")

            pairs = find_duplicates(root, threshold=0)

        self.assertEqual(
            set(pairs),
            {(str(first_path.resolve()), str(second_path.resolve()))},
        )

    def test_format_duplicate_groups_includes_all_members(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_path = save_image(root / "first.png")
            second_path = save_image(root / "second.png")
            group = DuplicateGroup(
                images=[
                    ImageRecord(ImageMetadata.from_path(first_path, root)),
                    ImageRecord(ImageMetadata.from_path(second_path, root)),
                ]
            )

            output = format_duplicate_groups([group])

        self.assertIn("Group 1", output)
        self.assertIn(str(first_path.resolve()), output)
        self.assertIn(str(second_path.resolve()), output)


class SiftExtractorTests(unittest.TestCase):
    def test_extract_sift_features_returns_descriptors_for_textured_image(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = save_image(Path(temp_dir) / "textured.png", make_image((256, 256)))

            keypoints, descriptors = extract_sift_features(image_path)

        self.assertGreater(len(keypoints), 0)
        self.assertIsNotNone(descriptors)
        assert descriptors is not None
        self.assertEqual(descriptors.shape[1], 128)

    def test_extract_sift_features_handles_blank_and_corrupt_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            blank_path = save_image(root / "blank.png", Image.new("L", (128, 128), 128))
            corrupt_path = root / "corrupt.png"
            corrupt_path.write_bytes(b"not an image")

            blank_keypoints, blank_descriptors = extract_sift_features(blank_path)
            corrupt_keypoints, corrupt_descriptors = extract_sift_features(corrupt_path)

        self.assertEqual(blank_keypoints, [])
        self.assertEqual(blank_descriptors, [])
        self.assertEqual(corrupt_keypoints, [])
        self.assertEqual(corrupt_descriptors, [])


class SimilaritySearchTests(unittest.TestCase):
    def test_search_similarity_is_path_safe_and_limits_results(self) -> None:
        from unittest.mock import patch

        import cv2

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "same.png")
            other_path = save_image(root / "other.png")
            database = SearchDatabase()
            query_keypoints = [cv2.KeyPoint(i*10, j*6, 1) for i in range(2) for j in range(3)]
            rng = np.random.default_rng(42)
            query_descriptors = rng.random((6, 128), dtype=np.float32)
            candidate_descriptors = query_descriptors.copy()
            # query_descriptors = np.ones((6, 128), dtype=np.float32)
            # candidate_descriptors = np.ones((6, 128), dtype=np.float32)
            database.add_record(
                ImageRecord(
                    ImageMetadata.from_path(query_path, root),
                    keypoints=query_keypoints,
                    descriptors=query_descriptors,
                )
            )
            database.add_record(
                ImageRecord(
                    ImageMetadata.from_path(other_path, root),
                    keypoints=query_keypoints,
                    descriptors=candidate_descriptors,
                )
            )

            with patch(
                "similarity_search.extract_sift_features",
                return_value=(query_keypoints, query_descriptors),
            ):
                results = database.search_similarity(query_path, top_n=1, minimum_matches=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["path"], str(other_path.resolve()))
        self.assertNotIn(str(query_path.resolve()), [result["path"] for result in results])

    def test_search_similarity_enforces_minimum_matches(self) -> None:
        from unittest.mock import patch

        import cv2

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = save_image(root / "query.png")
            candidate_path = save_image(root / "candidate.png")
            database = SearchDatabase()
            keypoints = [cv2.KeyPoint(0, 0, 1)]
            descriptors = np.zeros((2, 128), dtype=np.float32)
            database.add_record(
                ImageRecord(
                    ImageMetadata.from_path(candidate_path, root),
                    keypoints=keypoints,
                    descriptors=descriptors,
                )
            )

            with patch(
                "similarity_search.extract_sift_features",
                return_value=(keypoints, descriptors),
            ):
                results = database.search_similarity(query_path, minimum_matches=5)

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
