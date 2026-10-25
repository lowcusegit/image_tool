# image_tool/src/benchmark.py

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from image_loader import discover_image_files
from image_models import ImageFeatureDatabase
from main import build_feature_database


@dataclass
class BenchmarkResult:
    name: str
    duration_seconds: float = 0.0
    images_processed: int = 0
    memory_peak_bytes: int = 0
    metadata: dict = field(default_factory=dict)


def _run_with_tracemalloc(
    fn: Callable[[], None],
) -> tuple[float, int]:
    tracemalloc.start()
    start = time.perf_counter()
    fn()
    duration = time.perf_counter() - start
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return duration, peak


def benchmark_scan(
    folder_path: str | Path,
    *,
    recursive: bool = True,
) -> BenchmarkResult:
    """Measure image discovery speed.

    Returns:
        A :class:`BenchmarkResult` with duration and image count.
    """
    result = BenchmarkResult(name="scan")

    def _scan() -> None:
        paths = discover_image_files(folder_path, recursive=recursive)
        result.images_processed = len(paths)

    duration, peak = _run_with_tracemalloc(_scan)
    result.duration_seconds = duration
    result.memory_peak_bytes = peak
    return result


def benchmark_build(
    db: ImageFeatureDatabase,
    folder_path: str | Path,
    *,
    recursive: bool = True,
    extract_phash: bool = True,
    extract_sift: bool = True,
    incremental: bool = False,
) -> BenchmarkResult:
    """Measure full database build speed.

    Returns:
        A :class:`BenchmarkResult` with duration, processed count, and build stats.
    """
    result = BenchmarkResult(name="build")

    def _build() -> None:
        build_result = build_feature_database(
            db,
            folder_path,
            recursive=recursive,
            extract_phash=extract_phash,
            extract_sift=extract_sift,
            incremental=incremental,
            full_rebuild=True,
        )
        result.images_processed = build_result.processed
        result.metadata["failed"] = build_result.failed
        result.metadata["skipped"] = build_result.skipped

    duration, peak = _run_with_tracemalloc(_build)
    result.duration_seconds = duration
    result.memory_peak_bytes = peak
    return result


def benchmark_incremental_build(
    db: ImageFeatureDatabase,
    folder_path: str | Path,
    *,
    recursive: bool = True,
    extract_phash: bool = True,
    extract_sift: bool = True,
) -> tuple[BenchmarkResult, BenchmarkResult]:
    """Measure incremental vs full build speed.

    Returns:
        A tuple of ``(full_result, incremental_result)``.
    """
    full_result = benchmark_build(
        db,
        folder_path,
        recursive=recursive,
        extract_phash=extract_phash,
        extract_sift=extract_sift,
    )
    incremental_result = benchmark_build(
        db,
        folder_path,
        recursive=recursive,
        extract_phash=extract_phash,
        extract_sift=extract_sift,
        incremental=True,
    )
    incremental_result.name = "incremental_build"
    return full_result, incremental_result


def benchmark_phash(
    image_path: str | Path,
    *,
    iterations: int = 5,
) -> BenchmarkResult:
    """Measure pHash calculation speed.

    Returns:
        A :class:`BenchmarkResult` with average duration per hash.
    """
    from image_hasher import calculate_phash

    result = BenchmarkResult(name="phash")

    def _hash() -> None:
        for _ in range(iterations):
            calculate_phash(image_path)

    duration, peak = _run_with_tracemalloc(_hash)
    result.duration_seconds = duration / iterations
    result.memory_peak_bytes = peak
    result.metadata["iterations"] = iterations
    return result


def benchmark_sift(
    image_path: str | Path,
    *,
    iterations: int = 5,
) -> BenchmarkResult:
    """Measure SIFT extraction speed.

    Returns:
        A :class:`BenchmarkResult` with average duration per extraction.
    """
    from sift_extractor import extract_sift_features

    result = BenchmarkResult(name="sift")

    def _extract() -> None:
        for _ in range(iterations):
            extract_sift_features(image_path)

    duration, peak = _run_with_tracemalloc(_extract)
    result.duration_seconds = duration / iterations
    result.memory_peak_bytes = peak
    result.metadata["iterations"] = iterations
    return result


def print_summary(results: list[BenchmarkResult]) -> None:
    """Print a human-readable benchmark summary."""
    print("\n=== Benchmark Results ===")
    for r in results:
        print(f"\n  {r.name}:")
        print(f"    Duration:     {r.duration_seconds * 1000:.2f} ms")
        print(f"    Peak memory:  {r.memory_peak_bytes / 1024:.1f} KiB")
        if r.images_processed:
            print(f"    Images:       {r.images_processed}")
        for key, value in r.metadata.items():
            print(f"    {key}:        {value}")


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "./test_image"
    db = ImageFeatureDatabase()

    scan_result = benchmark_scan(target)
    build_result = benchmark_build(db, target)
    full, incremental = benchmark_incremental_build(db, target)
    print_summary([scan_result, build_result, full, incremental])
