# image_tool/src/api.py

"""FastAPI service for the image analysis tool (Feature 8.1).

The API is thin and delegates to core services in the ``src`` package.
FastAPI and uvicorn are optional dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse


def _serialize(obj: Any) -> Any:
    """Recursively convert numpy types to Python native JSON-serializable types."""
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(item) for item in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _json_dumps(obj: Any) -> str:
    """Serialize to JSON with numpy support."""
    return json.dumps(_serialize(obj), default=lambda o: f"<<non-serializable: {type(o).__name__}>>")


class SharedDatabase:
    """Hold a single ImageFeatureDatabase instance shared across all requests."""

    def __init__(self) -> None:
        from cli import ImageFeatureDatabase
        self.db = ImageFeatureDatabase()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Image Comparison Tool",
        description="Find duplicates and similar images using SIFT and semantic embeddings.",
        version="1.0.0",
    )

    app.state.database = SharedDatabase()

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Health check endpoint."""
        return {"status": "ok"}

    @app.post("/images/scan")
    async def scan_image_folder(body: dict[str, Any]) -> dict[str, Any]:
        """Scan a folder and build the feature database."""
        from __init__ import configure_logging
        from image_loader import discover_image_files
        from main import build_feature_database

        folder = body.get("folder")
        if not folder:
            raise HTTPException(status_code=422, detail="'folder' is required")

        recursive = body.get("recursive", True)
        db = app.state.database.db
        folder_path = Path(folder).expanduser()
        configure_logging()
        result = build_feature_database(
            db,
            folder_path,
            recursive=recursive,
            full_rebuild=True,
        )

        output = {
            "folder": str(folder_path.resolve()),
            "recursive": recursive,
            "discovered": result.discovered,
            "processed": result.processed,
            "skipped": result.skipped,
            "failed": result.failed,
            "errors": result.errors,
        }

        if result.failed and result.processed == 0:
            raise HTTPException(
                status_code=500,
                detail=f"Scan failed: {result.errors}",
            )
        return _serialize(output)

    @app.get("/images")
    async def list_images() -> Any:
        """List all images in the current feature database."""
        db = app.state.database.db
        records = db.records()
        return JSONResponse(content=_serialize([r.metadata.to_dict() for r in records]))

    @app.get("/images/{image_path}")
    async def get_image(image_path: str) -> Any:
        """Return metadata for a single image."""
        db = app.state.database.db
        path = Path(image_path).expanduser().resolve()
        record = db.get_by_path(path)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Image not found: {path}")
        return JSONResponse(content=_serialize(record.metadata.to_dict()))

    @app.post("/duplicates")
    async def find_duplicates(body: dict[str, Any]) -> Any:
        """Find duplicate image groups."""
        from cli import run_duplicates

        folder = body.get("folder")
        if not folder:
            raise HTTPException(status_code=422, detail="'folder' is required")

        threshold = body.get("threshold", 5)
        top_n = body.get("top_n", 10)
        recursive = body.get("recursive", True)

        groups = run_duplicates(
            folder,
            threshold=threshold,
            top_n=top_n,
            recursive=recursive,
            json_output=False,
        )
        return JSONResponse(content=_serialize(groups))

    @app.post("/search")
    async def search_similarity(body: dict[str, Any]) -> Any:
        """Search for images similar to a query image."""
        from cli import run_search

        query = body.get("query")
        if not query:
            raise HTTPException(status_code=422, detail="'query' is required")

        path = Path(query).expanduser().resolve()
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"Query image not found: {path}")

        top_n = body.get("top_n", 10)
        mode = body.get("mode", "sift")
        ransac = body.get("ransac", False)
        database = body.get("database")

        results = run_search(
            query,
            top_n=top_n,
            ransac=ransac,
            mode=mode,
            database=database,
        )
        return JSONResponse(content=_serialize(results))

    @app.delete("/images/{image_path}")
    async def delete_image(image_path: str) -> dict[str, Any]:
        """Remove an image record from the feature database."""
        db = app.state.database.db
        path = Path(image_path).expanduser().resolve()
        removed = db.remove_by_path(path)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Image not found: {path}")
        return {"deleted": True, "path": str(path)}

    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:create_app", factory=True, host="127.0.0.1", port=8000)
