# Detailed Implementation Plan — Image Tool Improvement

## Guiding principles

- Preserve existing pHash and SIFT behavior where possible.
- Use `pathlib.Path` and normalized absolute paths instead of basenames.
- Keep core logic independent of printing, CLI, and UI.
- Make every feature independently testable and mergeable.
- Use temporary directories and generated images in tests so tests do not depend on the ignored `test_image` directory.
- Add optional dependencies in separate requirement files where practical.

Current issues to address include:

- Non-recursive scans in `src/main.py:24` and `src/duplicate_finder.py:27`.
- Hard-coded image extensions.
- Unbounded pHash processing in `src/image_hasher.py:18-20`.
- Basename-based database keys in `src/similarity_search.py:25-30`.
- Duplicate pairs instead of groups.
- No top-N result limit.
- `MIN_MATCHES_FOR_SIMILARITY` is defined but not enforced in `src/similarity_search.py:18`.
- No automated tests are currently tracked; `/tests` is ignored in `.gitignore`.

---

# Phase 0 — Test Foundation and Baseline

## Feature 0.1: Add an automated test harness

### Changes

- Add `pytest` and optional coverage tooling to a development requirements file.
- Stop ignoring the entire `tests/` directory.
- Ignore only generated files such as:
  - `__pycache__/`
  - `.pytest_cache/`
- Add tests that generate images with Pillow instead of relying on external fixtures.

### Tests

- `test_image_loader_loads_generated_image`
- `test_image_loader_converts_non_rgb_image`
- `test_image_loader_rejects_corrupt_file`
- `test_calculate_phash_returns_hash`
- `test_get_hamming_distance`
- `test_extract_sift_features_returns_descriptors`
- `test_duplicate_finder_finds_identical_images`
- `test_similarity_search_returns_results`

### Acceptance criteria

- `pytest -q` runs successfully on a clean environment.
- Tests pass without requiring files from `test_image/`.
- Existing behavior is captured before refactoring.

---

# Phase 1 — Robust Image Discovery and Loading

## Feature 1.1: Recursive image discovery

### Proposed API

```python
discover_image_files(
    folder_path: str | Path,
    recursive: bool = True,
    supported_formats: Collection[str] | None = None,
) -> list[Path]
```

### Behavior

- Recursively search subdirectories by default.
- Return sorted, normalized `Path` objects.
- Handle uppercase extensions.
- Handle Unicode filenames.
- Ignore directories and non-files.
- Handle permission errors without terminating the entire scan.
- Support a non-recursive mode for backward compatibility.

### Tests

- Images in nested directories are found.
- Images with uppercase extensions are found.
- Unsupported files are excluded.
- Corrupt image files can be detected separately.
- Non-recursive mode only returns top-level files.
- Results are deterministic.

---

## Feature 1.2: Content-based format support

### Behavior

Replace the hard-coded list:

```python
('.png', '.jpg', '.jpeg', 'webp')
```

with a format detection strategy:

1. Use Pillow’s registered image extensions.
2. Attempt to open each candidate with Pillow.
3. Optionally use OpenCV as a fallback for formats Pillow cannot decode.
4. Allow the supported-format list to be configured.

This will support formats such as BMP, TIFF, GIF, and other formats available through installed image libraries without blindly scanning every file.

### Tests

- PNG, JPEG, and WebP files are detected.
- Additional Pillow-supported formats are detected when available.
- A text file with an image-like extension is rejected.
- A valid image with an unusual extension follows the configured policy.
- Corrupt files do not crash discovery.

---

## Feature 1.3: Safe and consistent image loading

### Proposed API

```python
load_image(
    image_path: str | Path,
    *,
    max_pixels: int | None = 20_000_000,
) -> Image.Image | None
```

### Behavior

- Verify that the path points to a regular file.
- Open and validate the image.
- Apply EXIF orientation where appropriate.
- Convert images to RGB consistently.
- Protect against excessively large images.
- Close image resources reliably.
- Return structured errors instead of printing from the core loader.

### Tests

- Grayscale and palette images become RGB.
- EXIF-oriented images are correctly oriented.
- Missing files return an error.
- Corrupt files return an error.
- Oversized images are rejected according to configuration.

---

## Feature 1.4: Bounded and configurable pHash calculation

### Proposed API

```python
calculate_phash(
    image_path: str | Path,
    *,
    hash_size: int = 8,
    max_dimension: int = 512,
) -> ImageHash | None
```

### Behavior

- Resize images to a bounded maximum dimension before hashing.
- Keep hash size configurable.
- Preserve deterministic results.
- Avoid repeatedly decoding the same image where practical.
- Return an explicit failure result for unreadable images.

### Tests

- Two identical images produce a Hamming distance of zero.
- Small resize/compression variants remain below the default duplicate threshold.
- Different images produce a larger distance.
- Large images complete successfully.
- The same input always produces the same hash.
- A benchmark confirms that large images do not grow processing time disproportionately.

---

# Phase 2 — Unified Image Records and Feature Database

## Feature 2.1: Introduce an image record model

### Proposed model

```python
@dataclass
class ImageMetadata:
    path: Path
    relative_path: Path
    filename: str
    size_bytes: int
    width: int
    height: int
    image_format: str
    modified_at: float
    created_at: float | None = None
```

```python
@dataclass
class ImageRecord:
    metadata: ImageMetadata
    phash: str | None = None
    keypoints: list[Keypoint] | None = None
    descriptors: np.ndarray | None = None
    embedding: np.ndarray | None = None
    status: str = "ready"
    error: str | None = None
```

### Behavior

- Store the complete absolute path.
- Store a relative path for presentation.
- Store file size, dimensions, format, and timestamps.
- Store pHash and SIFT data in the same record.
- Reserve an embedding field for future semantic search.
- Use normalized paths as database identifiers, preventing collisions between files with the same basename.

### Tests

- Two files with the same basename in different directories are stored separately.
- Metadata is populated correctly.
- Records can be serialized and restored.
- Missing feature data is represented safely.

---

## Feature 2.2: Refactor `ImageFeatureDatabase`

### Proposed API

```python
class ImageFeatureDatabase:
    def add_record(self, record: ImageRecord) -> None: ...
    def get_by_path(self, path: str | Path) -> ImageRecord | None: ...
    def remove_by_path(self, path: str | Path) -> bool: ...
    def records(self) -> list[ImageRecord]: ...
    def __len__(self) -> int: ...
```

### Behavior

- Replace the current basename-keyed dictionary.
- Normalize paths before indexing.
- Provide deterministic ordering.
- Allow duplicate basenames.
- Keep compatibility helpers only where needed during migration.
- Avoid printing from database methods.

### Tests

- Adding the same path twice updates rather than duplicates the record.
- Removing a path removes only that path.
- Records remain available after path normalization.
- Empty and missing paths are handled safely.

---

## Feature 2.3: Refactor database construction

### Proposed API

```python
build_feature_database(
    folder_path: str | Path,
    *,
    recursive: bool = True,
    extract_phash: bool = True,
    extract_sift: bool = True,
    max_workers: int = 1,
) -> DatabaseBuildResult
```

### Behavior

- Discover images recursively.
- Load each image once where possible.
- Extract pHash and SIFT features.
- Record skipped files and errors.
- Return counts for:
  - discovered images
  - successfully processed images
  - skipped images
  - failed images
- Sort processing deterministically.
- Support an optional worker count for later parallelization.

### Tests

- Nested images are added to the database.
- Corrupt images are skipped without aborting the build.
- A folder with no images returns an empty result.
- Rebuilding is idempotent.
- Files with duplicate basenames remain distinct.

---

# Phase 3 — Duplicate Detection and Presentation

## Feature 3.1: Duplicate detection using image records

### Proposed API

```python
find_duplicate_groups(
    records: Iterable[ImageRecord],
    threshold: int = 5,
) -> list[DuplicateGroup]
```

### Behavior

- Compare valid pHashes.
- Treat Hamming distance less than or equal to the threshold as a duplicate edge.
- Build connected components so that:
  - A matches B
  - B matches C
  - A and C are presented as one group
- Return complete paths and pair distances.
- Exclude records without valid hashes.

### Tests

- Two identical images form one group.
- A chain of related images forms one group.
- Images above the threshold remain separate.
- Threshold boundary behavior is correct.
- Records without pHashes are ignored.
- Duplicate basenames do not affect grouping.

---

## Feature 3.2: Top-N duplicate result limiting

### Behavior

- Sort groups deterministically by:
  1. Minimum internal Hamming distance.
  2. Group size.
  3. Path.
- Default to the top 10 groups.
- Allow the limit to be configured, including an explicit unlimited option.

### Tests

- Only the requested number of groups is returned.
- Sorting is deterministic.
- A limit of zero returns no groups.
- Unlimited mode returns all groups.

---

## Feature 3.3: Structured duplicate presentation

### Proposed output fields

```text
Group 1
  Minimum distance: 2
  Images:
    /full/path/image_a.jpg
    /full/path/image_b.jpg
```

For machine-readable output, provide JSON containing:

- group ID
- paths
- relative paths
- pair distances
- minimum distance
- image metadata

### Tests

- Text output includes full paths.
- JSON output is valid.
- Group output contains all members.
- Empty results produce a clear message.

---

## Feature 3.4: pHash performance optimization

### Work

- Apply the bounded image dimension from Feature 1.4.
- Add an in-memory or persistent pHash cache keyed by path, file size, and modification time.
- Avoid recalculating hashes during duplicate detection when a valid cached value exists.
- Add a small benchmark suite.

### Tests

- Cache hits avoid repeated image decoding.
- Changed files invalidate the cache.
- Cache results match fresh calculations.
- Large-image benchmark remains within an agreed tolerance.

---

# Phase 4 — Reliable SIFT Similarity Search

## Feature 4.1: Robust SIFT extraction

### Proposed model

```python
@dataclass
class SiftFeatures:
    keypoints: list[cv2.KeyPoint]
    descriptors: np.ndarray | None
```

### Behavior

- Handle images with no descriptors.
- Make SIFT parameters configurable:
  - number of features
  - contrast threshold
  - edge threshold
  - sigma
- Normalize descriptor shape and dtype.
- Avoid printing from the extractor.
- Return structured errors.

### Tests

- A textured image produces descriptors.
- A blank image returns no descriptors without raising.
- Corrupt images return an error.
- Descriptor dimensions are consistently 128 when descriptors exist.

---

## Feature 4.2: Safe Lowe’s Ratio matching

### Behavior

- Handle databases with fewer than two descriptors.
- Validate descriptor dimensions.
- Apply Lowe’s Ratio Test safely.
- Enforce `MIN_MATCHES_FOR_SIMILARITY`.
- Return match details needed for RANSAC.

### Tests

- Good synthetic matches pass the ratio test.
- Ambiguous matches are rejected.
- One-descriptor databases do not crash.
- Fewer than the minimum number of matches returns no result.
- The configured minimum match count is honored.

---

## Feature 4.3: RANSAC spatial verification

### Proposed API

```python
verify_spatial_matches(
    query_keypoints,
    candidate_keypoints,
    matches,
    *,
    ransac_threshold: float = 3.0,
    minimum_inliers: int = 4,
) -> SpatialVerificationResult
```

### Result fields

- homography matrix
- inlier count
- inlier ratio
- verification status

### Behavior

- Convert matched keypoint coordinates safely.
- Use `cv2.findHomography` with RANSAC.
- Reject matches without enough inliers.
- Make RANSAC optional at first so existing SIFT results remain comparable.
- Include RANSAC metrics in search results when enabled.

### Tests

- Scaled and rotated versions of an image pass verification.
- Random unrelated descriptors fail verification.
- Too few matches fail safely.
- Degenerate point configurations do not crash.
- RANSAC-disabled mode preserves the original behavior.

---

## Feature 4.4: Path-safe similarity search with top-N results

### Proposed API

```python
search_similarity(
    query_image_path: str | Path,
    *,
    top_n: int = 10,
    minimum_matches: int = 5,
    ratio_threshold: float = 0.8,
    require_ransac: bool = False,
) -> list[SimilarityResult]
```

### Result fields

- complete path
- relative path
- good match count
- match ratio
- average descriptor distance
- RANSAC inlier count and ratio
- composite score

### Behavior

- Exclude the query by normalized absolute path, not basename.
- Sort by the existing lower-is-better composite score.
- Return at most `top_n` results by default.
- Keep the current score formula initially:

```text
composite_score = average_distance / match_ratio
```

- Add a higher-is-better similarity score later only if required.

### Tests

- The query image is not returned as its own match.
- Two files with the same basename are not confused.
- Results are sorted by score.
- Only the requested number of results is returned.
- Images with insufficient matches are excluded.
- Scaled and rotated images are found.
- Corrupt query images return an empty result or structured error.

---

# Phase 5 — Persistent Storage and Incremental Indexing

## Feature 5.1: SQLite feature store

### Behavior

Store:

- normalized path
- relative path
- file metadata
- pHash
- SIFT keypoints
- SIFT descriptors
- optional semantic embedding
- processing status and error
- schema version

Use SQLite because it is available locally and does not require an external service. Keep the storage layer behind an interface so a vector database can be added later.

### Tests

- Records survive closing and reopening the database.
- Updating an existing path replaces the old record.
- Missing files can be removed or marked stale.
- Corrupt serialized arrays are handled safely.
- Schema version is recorded.

---

## Feature 5.2: Incremental rebuild and cache invalidation

### Behavior

- Compute a file signature from:
  - path
  - size
  - modification time
- Reuse unchanged pHash and SIFT data.
- Re-extract changed files.
- Detect deleted files.
- Support a full rebuild option.

### Tests

- Unchanged files are skipped.
- Modified files are reprocessed.
- Deleted files are removed from the index.
- A forced rebuild processes every file.

---

## Feature 5.3: Optional ANN adapter

### Recommended order

1. Keep brute-force SIFT matching as the correctness baseline.
2. Add an index interface.
3. Add an optional FAISS implementation.
4. Use ANN only for candidate retrieval.
5. Re-rank candidates with the existing exact matcher.

### Tests

- ANN results match brute-force results on a small fixture set.
- Candidate recall is measured against brute force.
- Missing FAISS falls back to exact search.
- Index rebuilds are deterministic.

FAISS should remain optional because its Windows installation and dependency requirements are significantly heavier than the current project dependencies.

---

# Phase 6 — Semantic Similarity Search

## Feature 6.1: Embedding backend interface

### Proposed interface

```python
class ImageEmbeddingBackend:
    def encode(self, image: Image.Image) -> np.ndarray: ...
    def dimension(self) -> int: ...
```

### Behavior

- Keep the base requirements free of large deep-learning dependencies.
- Provide a small mock backend for tests.
- Add an optional CLIP or other Vision Transformer backend later.
- Normalize embeddings before storage.
- Validate embedding dimensions.

### Tests

- Mock embeddings produce cosine similarity results.
- Different embedding dimensions are rejected.
- Missing optional backend produces a clear error.
- Existing SIFT search continues to work without an embedding backend.

---

## Feature 6.2: Hybrid SIFT and semantic search

### Behavior

- Support SIFT-only, semantic-only, and hybrid modes.
- Define an explicit, documented score combination.
- Keep both raw component scores in the result.
- Allow weights to be configured.

### Tests

- Each search mode returns expected ordering.
- Hybrid weights affect ranking predictably.
- Missing semantic data falls back according to configuration.
- Results include the scoring components used.

---

# Phase 7 — Command-Line and User Experience

## Feature 7.1: Typer-based CLI

### Proposed commands

```text
image-tool scan <folder>
image-tool duplicates <folder> --threshold 5 --top-n 10
image-tool search <query> --database <path> --top-n 10
image-tool info <image>
image-tool export <output>
```

### Options

- `--recursive / --no-recursive`
- `--format`
- `--threshold`
- `--top-n`
- `--ransac`
- `--json`
- `--database`
- `--full-rebuild`

### Tests

- Each command runs successfully.
- Invalid paths produce nonzero exit codes.
- JSON output is valid.
- Recursive and non-recursive modes behave correctly.
- Top-N and threshold options are passed through correctly.

---

## Feature 7.2: Human-readable and visual reports

### Options

- Text report with duplicate groups.
- JSON report for automation.
- Optional HTML report with thumbnails and side-by-side comparisons.
- Optional Streamlit interface in a separate module.

### Tests

- Reports contain complete paths.
- Reports contain distances and scores.
- Empty reports are clear.
- HTML output escapes user-controlled paths and filenames.

---

# Phase 8 — API Layer

## Feature 8.1: FastAPI service

### Proposed endpoints

```text
GET  /health
POST /images/scan
GET  /images
GET  /images/{id}
POST /duplicates
POST /search
DELETE /images/{id}
```

### Behavior

- Keep the API thin and delegate to core services.
- Return structured JSON errors.
- Support synchronous local processing initially.
- Add job IDs later if long-running scans need background execution.

### Tests

- Health endpoint returns successfully.
- Scan endpoint processes a temporary folder.
- Duplicate endpoint returns groups.
- Search endpoint returns top-N results.
- Invalid images return appropriate HTTP status codes.

FastAPI should be an optional dependency so the local CLI remains lightweight.

---

# Phase 9 — Performance, Reliability, and Security Hardening

## Feature 9.1: Benchmark and profiling suite

### Metrics

- Images scanned per second.
- pHash time by image size.
- SIFT extraction time.
- Duplicate comparison time.
- Search latency.
- Memory usage.
- Cache hit rate.

### Acceptance criteria

- Benchmarks run on a small controlled fixture set.
- Performance changes are measured before and after optimization.
- No optimization is accepted solely because it makes code more complex.

---

## Feature 9.2: Resource and image safety

### Behavior

- Set maximum pixel limits.
- Handle decompression-bomb warnings.
- Limit concurrent workers.
- Handle disk-full and permission errors.
- Define symlink behavior explicitly.
- Avoid following arbitrary external paths unless requested.

### Tests

- Oversized images are rejected.
- Permission failures do not terminate a scan.
- Worker limits are respected.
- Symlink behavior matches the documented policy.

---

## Feature 9.3: Logging and error reporting

### Behavior

- Replace scattered `print()` calls in core modules with structured logging.
- Keep CLI output user-friendly.
- Include path, operation, and error category in logs.
- Never log secrets or unrelated system information.

### Tests

- Core functions do not emit output during normal library use.
- CLI output remains readable.
- Failed files are represented in build results.

---

# Recommended implementation order

## Release 1 — High-value foundation

1. Test harness and baseline tests.
2. Recursive discovery and content-based format support.
3. Safe image loading.
4. Bounded pHash calculation.
5. Path-based image records and database.
6. Duplicate groups and top-N presentation.
7. Robust SIFT search and top-N results.

This release directly addresses the concrete feedback in the summary and should be implemented first.

## Release 2 — Production data layer

8. SQLite persistence.
9. Incremental indexing and cache invalidation.
10. RANSAC verification.
11. Benchmark suite and resource limits.

## Release 3 — Scale and semantic search

12. Optional FAISS ANN adapter.
13. Optional semantic embedding backend.
14. Hybrid SIFT/semantic search.

## Release 4 — Interfaces

15. Typer CLI.
16. HTML/visual report.
17. Optional FastAPI service.

---

# Definition of done for each feature

Each feature is complete only when:

- A failing test is written first where practical.
- The targeted test passes.
- The full test suite passes.
- Existing behavior is preserved unless a change is explicitly documented.
- Paths are complete and normalized.
- Errors are handled without crashing unrelated images.
- Configuration defaults are documented.
- The implementation is reviewed by a human before merging.
