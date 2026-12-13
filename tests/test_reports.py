"""Tests for report generation (Feature 7.2)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from duplicate_finder import DuplicateGroup, DuplicatePair
from image_models import ImageMetadata, ImageRecord
from reports import format_text_report, format_json_report, generate_html_report


def make_metadata(path: Path) -> ImageMetadata:
    return ImageMetadata.from_path(path, path.parent)


def make_group(paths: list[Path], distance: int = 2) -> DuplicateGroup:
    records = [ImageRecord(metadata=make_metadata(p)) for p in paths]
    pairs = [DuplicatePair(first=paths[0], second=paths[1], distance=distance)]
    return DuplicateGroup(images=records, pairs=pairs, minimum_distance=distance)


def make_result(path: Path, score: float = 3.14) -> dict:
    return {
        "path": str(path),
        "relative_path": path.name,
        "filename": path.name,
        "sift_score": score,
        "semantic_score": None,
        "composite_score": score,
        "good_matches_count": 10,
        "ratio": 0.8,
        "distance_avg": 2.5,
        "ransac_verified": True,
        "ransac_inliers": 8,
        "ransac_ratio": 0.8,
    }


class TestFormatTextReport:
    def test_empty_report(self):
        text = format_text_report()
        assert "No results to report" in text

    def test_text_report_with_groups(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.png"
            p2 = Path(tmp) / "b.png"
            p1.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
            p2.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
            # Need valid images for metadata
            from PIL import Image
            Image.new("RGB", (10, 10), "red").save(p1)
            Image.new("RGB", (10, 10), "red").save(p2)
            group = make_group([p1, p2])
            text = format_text_report(groups=[group])
            assert "Group 1" in text
            assert "Minimum distance: 2" in text
            assert str(p1) in text
            assert str(p2) in text

    def test_text_report_with_results(self, capsys):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "match.png"
            from PIL import Image
            Image.new("RGB", (10, 10), "red").save(p)
            result = make_result(p)
            text = format_text_report(results=[result])
            assert "match.png" in text
            assert "Score:" in text
            assert "10" in text  # good_matches_count

    def test_text_report_escapes_html(self):
        """Paths with HTML special characters are preserved as-is in text reports."""
        result = make_result(Path("/tmp/a<b.png"))
        text = format_text_report(results=[result])
        assert "<b" in text  # text report does not escape (it's plain text)


class TestFormatJsonReport:
    def test_empty_report(self):
        data = json.loads(format_json_report())
        assert "message" in data

    def test_json_report_with_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.png"
            p2 = Path(tmp) / "b.png"
            from PIL import Image
            Image.new("RGB", (10, 10), "red").save(p1)
            Image.new("RGB", (10, 10), "red").save(p2)
            group = make_group([p1, p2])
            data = json.loads(format_json_report(groups=[group]))
            assert "duplicate_groups" in data
            assert len(data["duplicate_groups"]) == 1
            assert len(data["duplicate_groups"][0]["images"]) == 2

    def test_json_report_with_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "match.png"
            from PIL import Image
            Image.new("RGB", (10, 10), "red").save(p)
            result = make_result(p)
            data = json.loads(format_json_report(results=[result]))
            assert "search_results" in data
            assert len(data["search_results"]) == 1
            assert data["search_results"][0]["path"] == str(p)

    def test_json_report_handles_numpy_types(self):
        """Ensure numpy types are serialized without error."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "img.png"
            from PIL import Image
            Image.new("RGB", (10, 10), "red").save(p)
            # Simulate a group with np.int64 minimum_distance
            import numpy as np
            group = make_group([p, p])
            group.minimum_distance = np.int64(5)
            data = json.loads(format_json_report(groups=[group]))
            assert data["duplicate_groups"][0]["minimum_distance"] == 5


class TestGenerateHtmlReport:
    def test_empty_report(self, tmp_path):
        html_str = generate_html_report(output_path=tmp_path / "empty.html")
        assert "<html" in html_str
        assert "No results to report" in html_str or "empty" in html_str.lower()

    def test_html_with_groups(self, tmp_path):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.png"
            p2 = Path(tmp) / "b.png"
            from PIL import Image
            Image.new("RGB", (10, 10), "red").save(p1)
            Image.new("RGB", (10, 10), "red").save(p2)
            group = make_group([p1, p2])
            out = tmp_path / "groups.html"
            html_str = generate_html_report(groups=[group], output_path=out)
            assert out.exists()
            assert "Group " in html_str
            assert "a.png" in html_str

    def test_html_escapes_user_controlled_paths(self, tmp_path):
        """HTML must escape user-controlled path/filename content."""
        from PIL import Image
        p = Path(tmp_path) / "safe.png"
        Image.new("RGB", (10, 10), "red").save(p)
        # Manually craft a group with XSS-like filename
        import html as html_module
        from duplicate_finder import DuplicateGroup
        from image_models import ImageMetadata, ImageRecord
        meta = ImageMetadata.from_path(p, p.parent)
        record = ImageRecord(metadata=meta)
        group = DuplicateGroup(images=[record], minimum_distance=2)
        # Patch to_dict to return an XSS payload in filename
        original_to_dict = group.to_dict
        def fake_to_dict(*args, **kwargs):
            d = original_to_dict(*args, **kwargs)
            d["images"][0]["filename"] = "<script>alert(1)</script>.png"
            return d
        group.to_dict = fake_to_dict

        html_str = generate_html_report(groups=[group])
        # The script tag must be escaped in HTML output
        assert "<script>alert(1)</script>" not in html_str
        assert "&lt;script&gt;" in html_str

    def test_html_with_results(self, tmp_path):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "match.png"
            from PIL import Image
            Image.new("RGB", (10, 10), "red").save(p)
            result = make_result(p)
            out = tmp_path / "results.html"
            html_str = generate_html_report(results=[result], output_path=out)
            assert out.exists()
            assert "match.png" in html_str
            assert "Score:" in html_str

    def test_html_without_write(self):
        """Returning HTML string without writing to disk."""
        html_str = generate_html_report()
        assert isinstance(html_str, str)
        assert "<html" in html_str
