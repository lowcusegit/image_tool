# image_tool/src/main.py

from __future__ import annotations
from __init__ import configure_logging

import logging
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

logger = logging.getLogger("image_tool")


TARGET_FOLDER = "../test_image"


def build_feature_database(
    db: ImageFeatureDatabase,
    folder_path: str | os.PathLike[str],
    *,
    recursive: bool = True,
    extract_phash: bool = True,
    extract_sift: bool = True,
    max_workers: int = 1,
    incremental: bool = True,
    full_rebuild: bool = False,
) -> DatabaseBuildResult:
    """Build a feature database from images in a folder.

    When *incremental* is ``True`` and *full_rebuild* is ``False``, files whose
    size and modification time have not changed since the last build are skipped.
    Files that exist in the database but no longer exist on disk are removed.
    """
    del max_workers  # Parallel extraction is reserved for a later performance pass.

    result = DatabaseBuildResult()
    folder = Path(folder_path).expanduser()
    if not folder.exists() or not folder.is_dir():
        result.failed = 1
        result.errors.append(
            {"path": str(folder), "error": "Target folder does not exist or is not a directory."}
        )
        logger.error("Target folder does not exist or is not a directory: %s", folder)
        return result

    image_paths = discover_image_files(folder, recursive=recursive)
    result.discovered = len(image_paths)
    if not image_paths:
        result.skipped = 0
        if not full_rebuild and incremental:
            deleted = _remove_deleted_records(db, set())
            result.skipped += deleted
        return result

    if not full_rebuild and incremental:
        stored_sigs = db.file_signatures()
    else:
        stored_sigs = {}

    current_paths = set(str(path.resolve()) for path in image_paths)
    _remove_deleted_records(db, current_paths)

    for image_path in image_paths:
        resolved = image_path.resolve()
        resolved_str = str(resolved)
        try:
            metadata = ImageMetadata.from_path(resolved, folder)
            sig = (metadata.size_bytes, metadata.modified_at)
            if resolved_str in stored_sigs and stored_sigs[resolved_str] == sig:
                result.skipped += 1
                continue
            record = ImageRecord(metadata=metadata)
            if extract_phash:
                phash = calculate_phash(resolved)
                record.phash = str(phash) if phash is not None else None
            if extract_sift:
                keypoints, descriptors = extract_sift_features(resolved)
                record.keypoints = keypoints
                record.descriptors = descriptors
            db.add_record(record)
            result.processed += 1
        except (OSError, ValueError, TypeError) as error:
            result.failed += 1
            result.errors.append({"path": str(resolved), "error": str(error)})
            logger.error("Failed to process image: %s — %s", resolved, error)

    return result


def _remove_deleted_records(
    db: ImageFeatureDatabase,
    current_paths: set[str],
) -> int:
    removed = 0
    for record in db.records():
        normalized = str(record.path)
        if normalized not in current_paths:
            db.remove_by_path(record.path)
            removed += 1
            logger.info("Removed stale record: %s", normalized)
    return removed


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
    logger.info("Duplicate detection started with threshold=%d", threshold)

    groups = find_duplicate_groups_from_folder(
        folder_path,
        threshold=threshold,
        top_n=top_n,
        recursive=recursive,
    )
    output = format_duplicate_groups(groups)
    print(output)
    logger.info("Duplicate groups: %s", output.strip())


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
    logger.info("Similarity search started")

    if query_image_path is None:
        query_paths = discover_image_files(TARGET_FOLDER, recursive=False)
        query_path = query_paths[0] if query_paths else None
    else:
        query_path = Path(query_image_path).expanduser().resolve()

    if query_path is None or not query_path.is_file():
        print("Skipping Search: Query image not found. Please provide a query image.")
        logger.warning("Query image not found: %s", query_path)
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
            logger.debug(
                "Match: path=%s score=%.2f ratio=%.4f matches=%d ransac=%s inliers=%d",
                result["path"],
                result["composite_score"],
                result["ratio"],
                result["good_matches_count"],
                result["ransac_verified"],
                result["ransac_inliers"],
            )
    else:
        print("\nNo potential matches found for the query image.")
        logger.info("No similarity matches found for %s", query_path)
    return results


if __name__ == "__main__":
    import sys

    log_file = None
    args = sys.argv[1:]
    if "--log-file" in args:
        idx = args.index("--log-file")
        if idx + 1 < len(args):
            log_file = args[idx + 1]
        else:
            print("Error: --log-file requires a path argument.")
            sys.exit(1)

    configure_logging(log_file=log_file)

    image_db = ImageFeatureDatabase(require_ransac=True)
    build_result = build_feature_database(image_db, TARGET_FOLDER)
    if build_result.processed:
        run_duplicate_check(TARGET_FOLDER, MIN_MATCHES_FOR_SIMILARITY)
        run_similarity_search(image_db)
    else:
        print("No images were processed.")
        logger.warning("No images were processed in folder: %s", TARGET_FOLDER)

    print("\n--- Project Execution Finished ---")
    logger.info("Project execution finished")
