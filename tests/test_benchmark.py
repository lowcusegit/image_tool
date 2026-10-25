from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from benchmark import (
    BenchmarkResult,
    benchmark_build,
    benchmark_incremental_build,
    benchmark_phash,
    benchmark_scan,
    benchmark_sift,
    print_summary,
)
from image_models import ImageFeatureDatabase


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


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_scan_runs_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_image(root / "a.png")
            save_image(root / "b.png")
            save_image(root / "c.jpg")

            result = benchmark_scan(root)

        self.assertIsInstance(result, BenchmarkResult)
        self.assertEqual(result.name, "scan")
        self.assertGreater(result.duration_seconds, 0)
        self.assertEqual(result.images_processed, 3)

    def test_benchmark_build_runs_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_image(root / "a.png")
            save_image(root / "b.png")
            db = ImageFeatureDatabase()

            result = benchmark_build(db, root, extract_sift=False)

        self.assertIsInstance(result, BenchmarkResult)
        self.assertEqual(result.name, "build")
        self.assertGreater(result.duration_seconds, 0)
        self.assertEqual(result.images_processed, 2)

    def test_benchmark_incremental_build_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            save_image(root / "a.png")
            save_image(root / "b.png")
            db = ImageFeatureDatabase()

            full, incremental = benchmark_incremental_build(db, root, extract_sift=False)

        self.assertGreater(full.duration_seconds, 0)
        self.assertGreaterEqual(incremental.duration_seconds, 0)
        self.assertEqual(incremental.images_processed, 2)

    def test_benchmark_phash_runs_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = save_image(Path(temp_dir) / "sample.png")

            result = benchmark_phash(image_path, iterations=3)

        self.assertIsInstance(result, BenchmarkResult)
        self.assertEqual(result.name, "phash")
        self.assertGreater(result.duration_seconds, 0)
        self.assertEqual(result.metadata["iterations"], 3)

    def test_benchmark_sift_runs_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = save_image(Path(temp_dir) / "sample.png")

            result = benchmark_sift(image_path, iterations=3)

        self.assertIsInstance(result, BenchmarkResult)
        self.assertEqual(result.name, "sift")
        self.assertGreater(result.duration_seconds, 0)
        self.assertEqual(result.metadata["iterations"], 3)

    def test_print_summary_does_not_raise(self) -> None:
        results = [
            BenchmarkResult(name="scan", duration_seconds=0.01, images_processed=10),
            BenchmarkResult(name="build", duration_seconds=0.5, images_processed=10),
        ]
        print_summary(results)
