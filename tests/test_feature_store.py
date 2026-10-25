from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from PIL import Image, ImageDraw
import numpy as np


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


class FeatureStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)

    def _make_record(self, root: Path, name: str = "sample.png") -> tuple[Path, "ImageRecord"]:
        from image_models import ImageMetadata, ImageRecord

        path = save_image(root / name)
        metadata = ImageMetadata.from_path(path, root)
        record = ImageRecord(metadata=metadata, phash="0000000000000000")
        return path, record

    def test_in_memory_by_default(self) -> None:
        from feature_store import FeatureStore

        store = FeatureStore()
        self.assertEqual(len(store), 0)
        store.close()

    def test_add_and_retrieve_record(self) -> None:
        from feature_store import FeatureStore
        from image_models import ImageMetadata, ImageRecord

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path, record = self._make_record(root)
            store = FeatureStore(db_path=path.parent / "test.db")

            store.add_record(record)
            self.assertEqual(len(store), 1)

            retrieved = store.get_by_path(path)
            self.assertIsNotNone(retrieved)
            self.assertEqual(retrieved.metadata.path, record.metadata.path)
            self.assertEqual(retrieved.phash, record.phash)

            store.close()

    def test_update_overwrites_existing_record(self) -> None:
        from feature_store import FeatureStore
        from image_models import ImageMetadata, ImageRecord

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path, original = self._make_record(root)
            updated = ImageRecord(
                metadata=original.metadata,
                phash="ffffffffffffffff",
                status="updated",
            )
            store = FeatureStore(db_path=path.parent / "test.db")

            store.add_record(original)
            store.add_record(updated)
            self.assertEqual(len(store), 1)

            retrieved = store.get_by_path(path)
            self.assertIsNotNone(retrieved)
            self.assertEqual(retrieved.phash, "ffffffffffffffff")
            self.assertEqual(retrieved.status, "updated")

            store.close()

    def test_remove_by_path_deletes_record(self) -> None:
        from feature_store import FeatureStore
        from image_models import ImageMetadata, ImageRecord

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path, record = self._make_record(root)
            store = FeatureStore(db_path=path.parent / "test.db")

            store.add_record(record)
            self.assertTrue(store.remove_by_path(path))
            self.assertEqual(len(store), 0)
            self.assertIsNone(store.get_by_path(path))
            self.assertFalse(store.remove_by_path(path))

            store.close()

    def test_records_returns_sorted_list(self) -> None:
        from feature_store import FeatureStore
        from image_models import ImageMetadata, ImageRecord

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path_a, record_a = self._make_record(root, "a.png")
            path_b, record_b = self._make_record(root, "b.png")
            store = FeatureStore(db_path=root / "test.db")

            store.add_record(record_b)
            store.add_record(record_a)

            records = store.records()
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0].metadata.path, path_a)
            self.assertEqual(records[1].metadata.path, path_b)

            store.close()

    def test_survives_close_and_reopen(self) -> None:
        from feature_store import FeatureStore
        from image_models import ImageMetadata, ImageRecord

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path, record = self._make_record(root)
            db_path = path.parent / "persist.db"

            with FeatureStore(db_path=db_path) as store:
                store.add_record(record)

            with FeatureStore(db_path=db_path) as store:
                self.assertEqual(len(store), 1)
                retrieved = store.get_by_path(path)
                self.assertIsNotNone(retrieved)
                self.assertEqual(retrieved.phash, record.phash)

    def test_handles_serialized_descriptors_correctly(self) -> None:
        from feature_store import FeatureStore
        from image_models import ImageMetadata, ImageRecord

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path, record = self._make_record(root)
            record.descriptors = np.array([[1.0, 2.0]], dtype=np.float32)
            store = FeatureStore(db_path=path.parent / "test.db")

            store.add_record(record)
            retrieved = store.get_by_path(path)
            self.assertIsNotNone(retrieved)
            self.assertIsNotNone(retrieved.descriptors)
            self.assertEqual(retrieved.descriptors.shape, (1, 2))

            store.close()

    def test_handles_corrupt_serialized_blob_gracefully(self) -> None:
        from feature_store import FeatureStore, _deserialize_blob

        raw_corrupt = b"not-valid-json"
        result = _deserialize_blob(raw_corrupt)
        self.assertIsNone(result)

        raw_missing_key = json.dumps({"wrong": "data"}).encode("utf-8")
        result = _deserialize_blob(raw_missing_key)
        self.assertIsNone(result)

    def test_schema_version_is_recorded(self) -> None:
        from feature_store import FeatureStore
        import sqlite3

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "schema.db"
            with FeatureStore(db_path=db_path) as store:
                conn = sqlite3.connect(str(db_path))
                row = conn.execute(
                    "SELECT value FROM schema_info WHERE key = 'schema_version'"
                ).fetchone()
                self.assertEqual(row[0], "1")
                conn.close()


if __name__ == "__main__":
    unittest.main()
