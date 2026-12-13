"""Tests for the Typer-based CLI (Feature 7.1)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from cli import app, run_scan, run_duplicates, run_search, run_info, run_benchmark


def make_image(size: tuple[int, int] = (128, 128), color=(220, 40, 40)) -> Image.Image:
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, size[0] - 10, size[1] - 10), outline=(20, 20, 20), width=3)
    draw.line((0, 0, size[0], size[1]), fill=(255, 255, 255), width=2)
    # Add more detail for SIFT keypoint detection
    for i in range(5, size[0], 15):
        draw.line((i, 0, i, size[1]), fill=(180, 180, 180), width=1)
        draw.line((0, i, size[0], i), fill=(180, 180, 180), width=1)
    return image


def save_image(path: Path, image: Image.Image | None = None, image_format: str = "PNG") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (image or make_image()).save(path, format=image_format)
    return path


class TestRunScan:
    def test_scan_empty_folder(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_scan(tmp, recursive=True)
            assert result["discovered"] == 0
            assert result["processed"] == 0
            captured = capsys.readouterr()
            assert "No images found" in captured.out or "0 images" in captured.out

    def test_scan_finds_images(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            p = save_image(Path(tmp) / "a.png")
            result = run_scan(tmp, recursive=True)
            assert result["discovered"] == 1
            assert result["processed"] == 1
            captured = capsys.readouterr()
            assert "1 image" in captured.out

    def test_scan_nonexistent_folder(self, capsys):
        result = run_scan("/nonexistent/path/that/does/not/exist")
        assert result["discovered"] == 0
        assert result["failed"] == 1

    def test_scan_respects_recursive(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_image(Path(tmp) / "top.png")
            sub = Path(tmp) / "sub"
            save_image(sub / "nested.png")
            result_top = run_scan(tmp, recursive=False)
            result_rec = run_scan(tmp, recursive=True)
            assert result_top["discovered"] == 1
            assert result_rec["discovered"] == 2

    def test_scan_json_output(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            save_image(Path(tmp) / "a.png")
            run_scan(tmp, recursive=True, json_output=True)
            captured = capsys.readouterr()
            data = json.loads(captured.out.strip())
            assert "discovered" in data
            assert data["discovered"] == 1


class TestRunDuplicates:
    def test_duplicates_empty_folder(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_duplicates(tmp)
            assert result == []
            captured = capsys.readouterr()
            assert "No duplicate groups found" in captured.out or captured.out == ""

    def test_duplicates_finds_identical_images(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            save_image(Path(tmp) / "a.png")
            save_image(Path(tmp) / "b.png")
            groups = run_duplicates(tmp, threshold=10)
            assert len(groups) == 1
            captured = capsys.readouterr()
            assert "Group 1" in captured.out

    def test_duplicates_top_n(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(5):
                save_image(Path(tmp) / f"img_{i}.png")
            groups = run_duplicates(tmp, top_n=2)
            assert len(groups) <= 2

    def test_duplicates_json_output(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            save_image(Path(tmp) / "a.png")
            save_image(Path(tmp) / "b.png")
            run_duplicates(tmp, threshold=10, json_output=True)
            captured = capsys.readouterr()
            data = json.loads(captured.out.strip())
            assert isinstance(data, list)


class TestRunSearch:
    def test_search_missing_db(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            query = save_image(Path(tmp) / "q.png")
            result = run_search(query, database=None)
            assert result == []
            captured = capsys.readouterr()
            # No similar images when there's nothing in the db
            assert "No similar" in captured.out

    def test_search_returns_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = save_image(Path(tmp) / "q.png")
            c = save_image(Path(tmp) / "c.png")
            results = run_search(q)
            assert len(results) >= 1
            assert results[0]["path"] != str(q.resolve())

    def test_search_top_n(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = save_image(Path(tmp) / "q.png")
            for i in range(5):
                save_image(Path(tmp) / f"c_{i}.png")
            results = run_search(q, top_n=2)
            assert len(results) <= 2

    def test_search_nonexistent_query(self, capsys):
        result = run_search("/nonexistent/image.png")
        assert result == []
        captured = capsys.readouterr()
        assert "not found" in captured.err.lower()


class TestRunInfo:
    def test_info_existing_image(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            p = save_image(Path(tmp) / "a.png")
            info = run_info(p)
            assert info is not None
            assert info["path"] == str(p.resolve())
            captured = capsys.readouterr()
            assert "a.png" in captured.out

    def test_info_missing_file(self, capsys):
        info = run_info("/nonexistent/file.png")
        assert info is None
        captured = capsys.readouterr()
        assert "not found" in captured.err.lower()


class TestRunBenchmark:
    def test_benchmark_runs(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            save_image(Path(tmp) / "a.png")
            result = run_benchmark(tmp)
            assert "scan" in result
            captured = capsys.readouterr()
            assert "Benchmark" in captured.out or "Results" in captured.out


class TestAppIntegration:
    def test_app_is_typer_app(self):
        from typer import Typer
        assert isinstance(app, Typer)

    @patch("sys.argv", ["image-tool", "scan", "--help"])
    def test_help_does_not_raise(self):
        with pytest.raises(SystemExit):
            app()

    @patch("sys.argv", ["image-tool", "duplicates", "--help"])
    def test_duplicates_help_does_not_raise(self):
        with pytest.raises(SystemExit):
            app()

    @patch("sys.argv", ["image-tool", "search", "--help"])
    def test_search_help_does_not_raise(self):
        with pytest.raises(SystemExit):
            app()
