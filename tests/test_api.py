"""Tests for the FastAPI service (Feature 8.1)."""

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

from cli import _json_default


def make_image(size: tuple[int, int] = (128, 128), color=(220, 40, 40)) -> Image.Image:
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, size[0] - 10, size[1] - 10), outline=(20, 20, 20), width=3)
    draw.line((0, 0, size[0], size[1]), fill=(255, 255, 255), width=2)
    for i in range(5, size[0], 15):
        draw.line((i, 0, i, size[1]), fill=(180, 180, 180), width=1)
        draw.line((0, i, size[0], i), fill=(180, 180, 180), width=1)
    return image


def save_image(path: Path, image: Image.Image | None = None, image_format: str = "PNG") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (image or make_image()).save(path, format=image_format)
    return path


@pytest.fixture
def app():
    from api import create_app
    return create_app()


@pytest.fixture
def client(app):
    from fastapi.testclient import TestClient
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"


class TestScanEndpoint:
    def test_scan_empty_folder(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            response = client.post("/images/scan", json={"folder": tmp})
            assert response.status_code == 200
            data = response.json()
            assert data["discovered"] == 0
            assert data["processed"] == 0

    def test_scan_finds_images(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            save_image(Path(tmp) / "a.png")
            response = client.post("/images/scan", json={"folder": tmp})
            assert response.status_code == 200
            data = response.json()
            assert data["discovered"] >= 1
            assert data["processed"] >= 1

    def test_scan_nonexistent_folder(self, client):
        response = client.post("/images/scan", json={"folder": "/nonexistent/path"})
        assert response.status_code == 422 or response.status_code == 500

    def test_scan_invalid_json(self, client):
        response = client.post("/images/scan", content="not json")
        assert response.status_code == 422


class TestImagesListEndpoint:
    def test_list_empty(self, client):
        response = client.get("/images")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 0

    def test_list_after_scan(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            save_image(Path(tmp) / "a.png")
            save_image(Path(tmp) / "b.png")
            client.post("/images/scan", json={"folder": tmp})
            response = client.get("/images")
            assert response.status_code == 200
            data = response.json()
            assert len(data) >= 2


class TestImageDetailEndpoint:
    def test_get_existing_image(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            p = save_image(Path(tmp) / "a.png")
            client.post("/images/scan", json={"folder": tmp})
            response = client.get(f"/images/{p}")
            assert response.status_code == 200
            data = response.json()
            assert data["path"] == str(p.resolve())

    def test_get_missing_image(self, client):
        response = client.get("/images/nonexistent.png")
        assert response.status_code == 404


class TestDuplicatesEndpoint:
    def test_duplicates_empty(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            response = client.post("/duplicates", json={"folder": tmp})
            assert response.status_code == 200
            data = response.json()
            assert isinstance(data, list)
            assert len(data) == 0

    def test_duplicates_finds_groups(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            save_image(Path(tmp) / "a.png")
            save_image(Path(tmp) / "b.png")
            response = client.post("/duplicates", json={"folder": tmp, "threshold": 10})
            assert response.status_code == 200
            data = response.json()
            assert len(data) >= 1

    def test_duplicates_with_options(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(5):
                save_image(Path(tmp) / f"img_{i}.png")
            response = client.post("/duplicates", json={"folder": tmp, "top_n": 2})
            assert response.status_code == 200
            data = response.json()
            assert len(data) <= 2


class TestSearchEndpoint:
    def test_search_missing_query(self, client):
        response = client.post("/search", json={"query": "/nonexistent/image.png"})
        assert response.status_code == 404

    def test_search_returns_results(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            q = save_image(Path(tmp) / "q.png")
            c = save_image(Path(tmp) / "c.png")
            response = client.post("/search", json={"query": str(q)})
            assert response.status_code == 200
            data = response.json()
            assert isinstance(data, list)
            # Query image should be excluded
            if data:
                assert data[0]["path"] != str(q.resolve())

    def test_search_with_options(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            q = save_image(Path(tmp) / "q.png")
            for i in range(5):
                save_image(Path(tmp) / f"c_{i}.png")
            response = client.post("/search", json={"query": str(q), "top_n": 2})
            assert response.status_code == 200
            data = response.json()
            assert len(data) <= 2


class TestDeleteImageEndpoint:
    def test_delete_existing_image(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            p = save_image(Path(tmp) / "a.png")
            client.post("/images/scan", json={"folder": tmp})
            response = client.delete(f"/images/{p}")
            assert response.status_code == 200
            data = response.json()
            assert data["deleted"] is True

    def test_delete_missing_image(self, client):
        response = client.delete("/images/nonexistent.png")
        assert response.status_code == 404
