# image_tool/src/cli.py

"""Typer-based CLI for the image analysis tool (Feature 7.1).

Core logic is in module-level functions (run_scan, run_duplicates, etc.) so they
can be called directly in tests. The Typer command wrappers are defined at the
bottom.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import typer

from image_loader import discover_image_files
from image_models import ImageMetadata, ImageRecord
from main import build_feature_database
from duplicate_finder import find_duplicate_groups_from_folder, format_duplicate_groups
from similarity_search import ImageFeatureDatabase, MIN_MATCHES_FOR_SIMILARITY

def _json_default(obj: Any) -> Any:
    """Convert numpy types to Python native types for JSON serialization."""
    import numpy as np
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


app = typer.Typer(
    name="image-tool",
    help="Image analysis tool: find duplicates and similar images.",
)


# ── Core logic (callable directly in tests) ──────────────────────────────────


def run_scan(
    folder: str,
    *,
    recursive: bool = True,
    json_output: bool = False,
    log_file: str | None = None,
) -> dict[str, Any]:
    """Scan a folder, build a feature database, and report results."""
    from __init__ import configure_logging
    configure_logging(log_file=log_file)

    folder_path = Path(folder).expanduser()
    image_paths = discover_image_files(folder_path, recursive=recursive)
    db = ImageFeatureDatabase()
    build_result = build_feature_database(
        db,
        folder_path,
        recursive=recursive,
        full_rebuild=True,
    )

    output: dict[str, Any] = {
        "folder": str(folder_path.resolve()),
        "recursive": recursive,
        "discovered": build_result.discovered,
        "processed": build_result.processed,
        "skipped": build_result.skipped,
        "failed": build_result.failed,
        "errors": build_result.errors,
    }

    if json_output:
        print(json.dumps(output, indent=2, default=_json_default))
    else:
        print(f"\nScan complete for: {folder_path}")
        print(f"  Discovered:  {output['discovered']} images")
        print(f"  Processed:   {output['processed']} images")
        print(f"  Skipped:     {output['skipped']} images")
        print(f"  Failed:      {output['failed']} images")
        if output["errors"]:
            print(f"  Errors:")
            for err in output["errors"][:5]:
                print(f"    - {err['path']}: {err['error']}")
            if len(output["errors"]) > 5:
                print(f"    ... and {len(output['errors']) - 5} more")

    return output


def run_duplicates(
    folder: str,
    *,
    threshold: int = 5,
    top_n: int | None = 10,
    recursive: bool = True,
    json_output: bool = False,
    log_file: str | None = None,
) -> list[dict[str, Any]]:
    """Find and display duplicate image groups."""
    from __init__ import configure_logging
    configure_logging(log_file=log_file)

    folder_path = Path(folder).expanduser()
    groups = find_duplicate_groups_from_folder(
        folder_path,
        threshold=threshold,
        top_n=top_n,
        recursive=recursive,
    )

    if json_output:
        data = [group.to_dict(folder_path) for group in groups]
        print(json.dumps(data, indent=2, default=_json_default))
    else:
        output = format_duplicate_groups(groups)
        print(output)
        if not groups:
            print("No duplicate groups found.")

    return [group.to_dict(folder_path) for group in groups]


def run_search(
    query: str,
    *,
    threshold: float = 0.8,
    top_n: int = 10,
    minimum_matches: int = MIN_MATCHES_FOR_SIMILARITY,
    ransac: bool = False,
    mode: str = "sift",
    hybrid_weight: float = 0.5,
    database: str | None = None,
    full_rebuild: bool = False,
    log_file: str | None = None,
) -> list[dict[str, Any]]:
    """Search for images similar to a query image."""
    from __init__ import configure_logging
    configure_logging(log_file=log_file)

    query_path = Path(query).expanduser().resolve()
    if not query_path.is_file():
        print(f"Query image not found: {query_path}", file=sys.stderr)
        return []

    db = ImageFeatureDatabase(
        ratio_threshold=threshold,
        minimum_matches=minimum_matches,
        require_ransac=ransac,
        hybrid_weight=hybrid_weight,
    )

    if database is not None:
        from feature_store import FeatureStore
        store = FeatureStore(database)
        for record_dict in store.records():
            db.add_record(ImageRecord.from_dict(record_dict))
    else:
        build_feature_database(db, query_path.parent, recursive=True, full_rebuild=full_rebuild)

    results = db.search_similarity(
        query_path,
        top_n=top_n,
        mode=mode,
    )

    if not results:
        print(f"No similar images found for: {query_path.name}")
        return []

    if len(results) == 1:
        print(f"Found {len(results)} similar image for: {query_path.name}")
    else:
        print(f"Found {len(results)} similar images for: {query_path.name}")
    print()

    for i, result in enumerate(results, start=1):
        print(f"  {i}. {Path(result['path']).name}")
        print(f"     Path:    {result['path']}")
        print(f"     Score:   {result['composite_score']:.4f}")
        print(f"     Matches: {result['good_matches_count']}  Ratio: {result['ratio']:.4f}")
        if result.get('ransac_verified'):
            print(f"     RANSAC:  inliers={result['ransac_inliers']}  ratio={result['ransac_ratio']:.4f}")
        print()

    if mode in ("semantic", "hybrid"):
        for i, result in enumerate(results, start=1):
            print(f"  {i}. semantic_score={result.get('semantic_score')}")

    return results


def run_info(
    image: str,
    *,
    json_output: bool = False,
    log_file: str | None = None,
) -> dict[str, Any] | None:
    """Display metadata for a single image."""
    from __init__ import configure_logging
    configure_logging(log_file=log_file)

    image_path = Path(image).expanduser().resolve()
    if not image_path.is_file():
        print(f"Image not found: {image_path}", file=sys.stderr)
        return None

    try:
        metadata = ImageMetadata.from_path(image_path, image_path.parent)
    except OSError as e:
        print(f"Cannot read image: {e}", file=sys.stderr)
        return None

    info: dict[str, Any] = metadata.to_dict()

    if json_output:
        print(json.dumps(info, indent=2))
    else:
        print(f"\nImage Info: {metadata.filename}")
        print(f"  Path:        {metadata.path}")
        print(f"  Relative:    {metadata.relative_path}")
        print(f"  Size:        {metadata.size_bytes:,} bytes")
        print(f"  Dimensions:  {metadata.width}x{metadata.height}")
        print(f"  Format:      {metadata.image_format}")
        print(f"  Modified:    {metadata.modified_at:.2f}")

    return info


def run_benchmark(
    folder: str,
    *,
    json_output: bool = False,
    log_file: str | None = None,
) -> dict[str, Any]:
    """Run benchmark suite on a folder."""
    from __init__ import configure_logging
    configure_logging(log_file=log_file)

    folder_path = Path(folder).expanduser()
    from benchmark import (
        benchmark_scan,
        benchmark_build,
        print_summary,
    )

    db = ImageFeatureDatabase()
    scan_result = benchmark_scan(folder_path)
    build_result = benchmark_build(db, folder_path)

    if json_output:
        output = {
            "scan": {
                "duration_ms": round(scan_result.duration_seconds * 1000, 2),
                "images": scan_result.images_processed,
                "peak_memory_kib": round(scan_result.memory_peak_bytes / 1024, 1),
            },
            "build": {
                "duration_ms": round(build_result.duration_seconds * 1000, 2),
                "images": build_result.images_processed,
                "peak_memory_kib": round(build_result.memory_peak_bytes / 1024, 1),
            },
        }
        print(json.dumps(output, indent=2, default=_json_default))
    else:
        print_summary([scan_result, build_result])

    return {
        "scan": scan_result.duration_seconds,
        "build": build_result.duration_seconds,
    }


# ── Typer command wrappers ───────────────────────────────────────────────────


@app.command("scan")
def _cli_scan(
    folder: str = typer.Argument(..., help="Path to folder to scan for images."),
    recursive: bool = typer.Option(True, "--recursive", "-r", help="Scan subdirectories."),
    json_output: bool = typer.Option(False, "--json", "-j", help="Output results as JSON."),
    log_file: str | None = typer.Option(None, "--log-file", help="Path to log file."),
) -> dict[str, Any]:
    """Scan a folder and build a feature database from all images."""
    return run_scan(folder, recursive=recursive, json_output=json_output, log_file=log_file)


@app.command("duplicates")
def _cli_duplicates(
    folder: str = typer.Argument(..., help="Path to folder to scan for duplicates."),
    threshold: int = typer.Option(5, "--threshold", "-t", help="pHash Hamming distance threshold."),
    top_n: int | None = typer.Option(10, "--top-n", help="Maximum number of duplicate groups to show. None for all."),
    recursive: bool = typer.Option(True, "--recursive", "-r", help="Scan subdirectories."),
    json_output: bool = typer.Option(False, "--json", "-j", help="Output results as JSON."),
    log_file: str | None = typer.Option(None, "--log-file", help="Path to log file."),
) -> list[dict[str, Any]]:
    """Find and display duplicate image groups."""
    return run_duplicates(
        folder,
        threshold=threshold,
        top_n=top_n,
        recursive=recursive,
        json_output=json_output,
        log_file=log_file,
    )


@app.command("search")
def _cli_search(
    query: str = typer.Argument(..., help="Path to the query image."),
    threshold: float = typer.Option(0.8, "--threshold", help="Lowe's ratio threshold."),
    top_n: int = typer.Option(10, "--top-n", "-n", help="Maximum number of results."),
    minimum_matches: int = typer.Option(MIN_MATCHES_FOR_SIMILARITY, "--min-matches", help="Minimum SIFT matches required."),
    ransac: bool = typer.Option(False, "--ransac", help="Require RANSAC verification."),
    mode: str = typer.Option("sift", "--mode", "-m", help="Search mode: sift, semantic, or hybrid."),
    hybrid_weight: float = typer.Option(0.5, "--hybrid-weight", help="Weight for semantic score in hybrid mode (0-1)."),
    database: str | None = typer.Option(None, "--database", "-d", help="Path to an existing feature database file."),
    full_rebuild: bool = typer.Option(False, "--full-rebuild", help="Force full rebuild even if incremental."),
    log_file: str | None = typer.Option(None, "--log-file", help="Path to log file."),
) -> list[dict[str, Any]]:
    """Search for images similar to a query image."""
    return run_search(
        query,
        threshold=threshold,
        top_n=top_n,
        minimum_matches=minimum_matches,
        ransac=ransac,
        mode=mode,
        hybrid_weight=hybrid_weight,
        database=database,
        full_rebuild=full_rebuild,
        log_file=log_file,
    )


@app.command("info")
def _cli_info(
    image: str = typer.Argument(..., help="Path to the image file."),
    json_output: bool = typer.Option(False, "--json", "-j", help="Output as JSON."),
    log_file: str | None = typer.Option(None, "--log-file", help="Path to log file."),
) -> dict[str, Any] | None:
    """Display metadata for a single image."""
    return run_info(image, json_output=json_output, log_file=log_file)


@app.command("benchmark")
def _cli_benchmark(
    folder: str = typer.Argument(..., help="Path to folder to benchmark."),
    json_output: bool = typer.Option(False, "--json", "-j", help="Output results as JSON."),
    log_file: str | None = typer.Option(None, "--log-file", help="Path to log file."),
) -> dict[str, Any]:
    """Run benchmark suite on a folder."""
    return run_benchmark(folder, json_output=json_output, log_file=log_file)


if __name__ == "__main__":
    app()
