# image_tool/src/main.py

from __future__ import annotations

import os
from pathlib import Path

from duplicate_finder import find_duplicate_groups_from_folder, format_duplicate_groups
from image_hasher import calculate_phash
from image_loader import discover_image_files
from image_models import (
    DatabaseBuildResult,
    ImageMetadata,
    ImageRecord,
)
from similarity_search import ImageFeatureDatabase
from sift_extractor import extract_sift_features
from similarity_search import MIN_MATCHES_FOR_SIMILARITY


TARGET_FOLDER = "./test_image"


def build_feature_database(
    db: ImageFeatureDatabase,
    folder_path: str | os.PathLike[str],
    *,
    recursive: bool = True,
    extract_phash: bool = True,
    extract_sift: bool = True,
    max_workers: int = 1,
) -> DatabaseBuildResult:
    """Build an in-memory feature database from images in a folder."""
    del max_workers  # Parallel extraction is reserved for a later performance pass.

    result = DatabaseBuildResult()
    folder = Path(folder_path).expanduser()
    if not folder.exists() or not folder.is_dir():
        result.failed = 1
        result.errors.append(
            {"path": str(folder), "error": "Target folder does not exist or is not a directory."}
        )
        return result

    image_paths = discover_image_files(folder, recursive=recursive)
    result.discovered = len(image_paths)
    if not image_paths:
        result.skipped = 0
        return result

    for image_path in image_paths:
        try:
            metadata = ImageMetadata.from_path(image_path, folder)
            record = ImageRecord(metadata=metadata)
            if extract_phash:
                phash = calculate_phash(image_path)
                record.phash = str(phash) if phash is not None else None
            if extract_sift:
                keypoints, descriptors = extract_sift_features(image_path)
                record.keypoints = keypoints
                record.descriptors = descriptors
            db.add_record(record)
            result.processed += 1
        except (OSError, ValueError, TypeError) as error:
            result.failed += 1
            result.errors.append({"path": str(image_path), "error": str(error)})

    return result


def run_duplicate_check(
    folder_path: str | os.PathLike[str],
    threshold: int = 5,
    *,
    top_n: int | None = 10,
    recursive: bool = True,
):
    """Run duplicate detection and print grouped results."""
    print("\n=====================================")
    print("--- Running Duplicate Detection (Phase 1) ---")
    print(f"Threshold set to: {threshold}")
    print("=====================================")

    groups = find_duplicate_groups_from_folder(
        folder_path,
        threshold=threshold,
        top_n=top_n,
        recursive=recursive,
    )
    print(format_duplicate_groups(groups))


def run_similarity_search(
    db: ImageFeatureDatabase,
    query_image_path: str | os.PathLike[str] | None = None,
    *,
    top_n: int = 10,
):
    """Runs the similarity search feature."""
    print("\n=====================================")
    print("--- Running Image Similarity Search (Phase 2) ---")
    print("=====================================")

    if query_image_path is None:
        query_paths = discover_image_files(TARGET_FOLDER, recursive=False)
        query_path = query_paths[0] if query_paths else None
    else:
        query_path = Path(query_image_path).expanduser().resolve()

    if query_path is None or not query_path.is_file():
        print("Skipping Search: Query image not found. Please provide a query image.")
        return []

    results = db.search_similarity(query_path, top_n=top_n)

    if results:
        print(f"\nSearch complete. Found {len(results)} potential matches for {query_path}:")
        for result in results:
            print(f"  -> File: {result['path']}")
            print(
                "     Score (Lower is better): "
                f"{result['composite_score']:.2f} | Ratio: {result['ratio']:.4f} | "
                f"Avg Distance: {result['distance_avg']:.2f} | "
                f"Good Matches: {result['good_matches_count']} | "
                f"Ransac Verified: {result['ransac_verified']} | "
                f"Ransac Inliers: {result['ransac_inliers']} | "
                f"Ransac Ratio: {result['ransac_ratio']:.4f}"
            )
    else:
        print("\nNo potential matches found for the query image.")
    return results


if __name__ == "__main__":
    image_db = ImageFeatureDatabase(require_ransac=False)
    build_result = build_feature_database(image_db, TARGET_FOLDER)
    if build_result.processed:
        run_duplicate_check(TARGET_FOLDER, MIN_MATCHES_FOR_SIMILARITY)
        run_similarity_search(image_db)
    else:
        print("No images were processed.")

    print("\n--- Project Execution Finished ---")
