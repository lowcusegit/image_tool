# image_tool — Source Code Reference

## Overview

`image_tool` is a Python image comparison and deduplication system. It extracts perceptual hashes (pHash) and SIFT keypoints/descriptors from images, stores them in an in-memory or SQLite-backed database, detects duplicate groups via Hamming-distance clustering, and performs feature-vector similarity search with optional RANSAC spatial verification and semantic embedding scoring. An optional Qdrant vector index can accelerate large-scale similarity queries.

---

## Module: `__init__.py`

**Purpose:** Package initialisation and logging configuration.

| Name | Type | Description |
|------|------|-------------|
| `logger` | `logging.Logger` | Logger named `"image_tool"`, level `DEBUG`, with a default `StreamHandler`. |
| `configure_logging(*, log_file: str \| Path \| None = None) -> None` | Function | Adds a `FileHandler` to the `image_tool` logger when `log_file` is provided. Creates parent directories automatically. Only the stream handler is used when `log_file` is `None`. |

**Usage:**

```python
from __init__ import configure_logging

# Console-only logging (default)
configure_logging()

# Console + file logging
configure_logging(log_file="output/debug.log")
```

> **Import note:** `from __init__ import configure_logging` works when running from the `src/` directory (as `python main.py` does). When importing from outside the package, use `from image_tool.__init__ import configure_logging` or simply call `configure_logging` after importing the package.

---

## Module: `image_models.py`

**Purpose:** Core data structures for image metadata, feature records, and the in-memory database.

> **Note on `ImageFeatureDatabase` naming:** This module defines a lightweight in-memory store (`dict[str, ImageRecord]`). The class in `similarity_search.py` **extends** this one, adding SIFT/semantic search methods under the same name. Both share the same interface (`add_record`, `get_by_path`, `remove_by_path`, `records`, `file_signatures`, `__len__`), so they are interchangeable for storage purposes. Additionally, `feature_store.FeatureStore` provides the same interface backed by SQLite — any of the three can be used as the storage layer.

### `ImageMetadata` (frozen dataclass)

| Field | Type | Description |
|-------|------|-------------|
| `path` | `Path` | Resolved absolute path to the image file. |
| `relative_path` | `Path` | Path relative to the root folder passed at construction. |
| `filename` | `str` | Basename of the image file. |
| `size_bytes` | `int` | File size in bytes. |
| `width` / `height` | `int` | Image dimensions (EXIF-orientation-corrected). |
| `image_format` | `str` | Format string such as `"PNG"` or `"JPEG"`. |
| `modified_at` | `float` | Modification timestamp (`st_mtime`). |
| `created_at` | `float \| None` | Creation timestamp (`st_ctime`), may be `None`. |

**Methods:**

- `ImageMetadata.from_path(image_path, root_path=None) -> ImageMetadata` — Constructs metadata from a filesystem path. Opens the image with Pillow, applies EXIF transpose, and reads dimensions/format.
- `to_dict() -> dict[str, Any]` — Serialises all fields to a plain dict.
- `from_dict(data) -> ImageMetadata` — Reconstructs an instance from a dict produced by `to_dict()`.

### `ImageRecord` (dataclass, not frozen)

| Field | Type | Description |
|-------|------|-------------|
| `metadata` | `ImageMetadata` | Static file information. |
| `phash` | `str \| None` | Perceptual hash as a hex string. |
| `keypoints` | `list[cv2.KeyPoint] \| None` | SIFT keypoints. |
| `descriptors` | `np.ndarray \| None` | SIFT descriptor matrix (`float32`, shape `(N, 128)`). |
| `embedding` | `np.ndarray \| None` | Optional embedding vector from an `ImageEmbeddingBackend`. |
| `status` | `str` | Record status, defaults to `"ready"`. |
| `error` | `str \| None` | Error message if processing failed. |

**Methods:**

- `path` (property) — Returns `self.metadata.path`.
- `__eq__(other)` — Compares all fields; numpy arrays are compared with `np.array_equal`.
- `to_dict() -> dict[str, Any]` — Full serialisation (keypoints → list of dicts, arrays → base64).
- `from_dict(data) -> ImageRecord` — Deserialisation; keypoints are reconstructed as `cv2.KeyPoint` objects if OpenCV is available.

### `DatabaseBuildResult` (dataclass)

| Field | Type | Description |
|-------|------|-------------|
| `discovered` | `int` | Number of image files found on disk. |
| `processed` | `int` | Number of files successfully extracted. |
| `skipped` | `int` | Number of files skipped (unchanged since last build). |
| `failed` | `int` | Number of files that raised an exception. |
| `errors` | `list[dict]` | List of `{"path": ..., "error": ...}` dicts. |

### `ImageFeatureDatabase` (dataclass, in-memory store)

| Field | Type | Description |
|-------|------|-------------|
| `database` | `dict[str, ImageRecord]` | In-memory mapping from normalised absolute path → record. |

**Methods:**

- `add_record(record)` — Inserts or overwrites a record keyed by its resolved path.
- `get_by_path(path)` — Returns the record or `None`.
- `remove_by_path(path) -> bool` — Removes and returns whether it existed.
- `records() -> list[ImageRecord]` — Returns all records sorted case-insensitively by path.
- `__len__()` — Number of stored records.
- `file_signatures() -> dict[str, tuple[int, float]]` — Maps path → `(size_bytes, modified_at)` for incremental-build change detection.
- `add_image_to_database(image_path, keypoints, descriptors) -> ImageRecord` — Convenience method that builds an `ImageRecord` and stores it.

### Helper functions

| Name | Description |
|------|-------------|
| `_arrays_equal(first, second)` | Returns `True` if both are `None` or if both are numpy arrays with equal shape and content. |
| `_serialize_array(array)` | Converts a numpy array to `{"dtype", "shape", "data(base64)"}`. |
| `_deserialize_array(data)` | Reverses `_serialize_array`. |
| `_serialize_keypoints(keypoints)` | Converts `cv2.KeyPoint` objects to serialisable dicts. |
| `_deserialize_keypoints(data)` | Reconstructs `cv2.KeyPoint` objects from dicts. |

---

## Module: `image_loader.py`

**Purpose:** Image file discovery and loading utilities.

### `discover_image_files(folder_path, recursive=True, supported_formats=None, follow_symlinks=False) -> list[Path]`

Scans a directory for valid image files.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `folder_path` | — | Directory to scan. |
| `recursive` | `True` | Also search subdirectories. |
| `supported_formats` | `None` | Explicit set of extensions (e.g. `{'.png', '.bmp'}`). Falls back to Pillow-registered formats. |
| `follow_symlinks` | `False` | Skip symbolic links when `False`. |

Returns a **sorted list of resolved absolute `Path` objects**. Each candidate is verified with `PIL.Image.verify()` before being included.

### `load_image(image_path, *, max_pixels=20_000_000) -> PIL.Image \| None`

Loads an image, applies EXIF transpose, converts to RGB. Returns `None` for invalid paths or images exceeding `max_pixels`.

### Internal helpers

| Name | Description |
|------|-------------|
| `_normalize_formats(supported_formats)` | Normalises format strings to lower-case dot-prefixed extensions. |
| `_candidate_image_extensions()` | Returns the union of all Pillow-registered image extensions. |
| `_is_readable_image(path)` | Returns `True` if `PIL.Image.open(path).verify()` succeeds. |

**Usage:**

```python
from image_loader import discover_image_files, load_image

paths = discover_image_files("./test_image", recursive=True)
img = load_image(paths[0])
```

---

## Module: `image_hasher.py`

**Purpose:** Perceptual hash computation for duplicate detection.

### `calculate_phash(image_path, *, hash_size=8, max_dimension=512) -> imagehash.ImageHash \| None`

1. Opens the image and applies EXIF transpose.
2. Resizes so neither dimension exceeds `max_dimension` (using LANCZOS).
3. Converts to RGB if needed.
4. Computes the pHash via `imagehash.phash()`.

Returns `None` for invalid inputs or when `hash_size` / `max_dimension` is non-positive.

### `get_hamming_distance(hash1, hash2) -> int`

Returns the number of differing bits between two `ImageHash` objects (equivalent to `hash1 - hash2`).

**Usage:**

```python
from image_hasher import calculate_phash, get_hamming_distance

h1 = calculate_phash("a.png")
h2 = calculate_phash("b.png")
distance = get_hamming_distance(h1, h2)  # 0 = identical, higher = more different
```

---

## Module: `sift_extractor.py`

**Purpose:** SIFT feature extraction using OpenCV.

### `extract_sift_features(image_path, *, nfeatures=0, contrast_threshold=0.04, edge_threshold=10, sigma=1.6) -> tuple[list[cv2.KeyPoint], np.ndarray]`

1. Reads the image in grayscale (`cv2.IMREAD_GRAYSCALE`).
2. Creates a `cv2.SIFT` detector with the given parameters.
3. Runs `detectAndCompute()`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `nfeatures` | `0` | `0` means no limit on the number of detected features. |
| `contrast_threshold` | `0.04` | Filters out low-contrast keypoints. |
| `edge_threshold` | `10` | Filters keypoints located on edges. |
| `sigma` | `1.6` | Sigma of the Gaussian filter. |

Returns `([], [])` if the image cannot be read. The descriptors array has shape `(N, 128)` and dtype `float32`.

**Usage:**

```python
from sift_extractor import extract_sift_features

kp, desc = extract_sift_features("photo.jpg")
print(f"Found {len(kp)} keypoints, descriptor shape: {desc.shape}")
```

---

## Module: `embedding_backend.py`

**Purpose:** Abstract interface and implementations for image embedding backends.

### `EmbeddingResult` (frozen dataclass)

| Field | Type | Description |
|-------|------|-------------|
| `embedding` | `np.ndarray` | Normalised embedding vector. |
| `dimension` | `int` | Dimensionality of the vector. |
| `normalized` | `bool` | Whether the vector is L2-normalised (always `True`). |

### `ImageEmbeddingBackend` (abstract base class)

| Method | Signature | Description |
|--------|-----------|-------------|
| `encode` | `(image: PIL.Image) -> EmbeddingResult` | Encode a PIL image into a normalised embedding vector. |
| `dimension` | `() -> int` | Return the dimensionality of the embedding vectors. |

### `MockEmbeddingBackend` (concrete implementation)

Deterministic mock for testing. Generates vectors by computing per-channel grid means and normalising. Similar images produce similar embeddings; different images produce different embeddings.

| Constructor parameter | Default | Description |
|-----------------------|---------|-------------|
| `dimension` | `16` | Dimensionality of the embedding vectors. |

**Usage:**

```python
from embedding_backend import MockEmbeddingBackend
from PIL import Image

backend = MockEmbeddingBackend(dimension=32)
img = Image.open("photo.jpg")
result = backend.encode(img)
print(result.embedding.shape)  # (32,)
```

### `OpenAICompatibleEmbeddingBackend` (concrete implementation)

Connects to any OpenAI-compatible endpoint — llama.cpp, Ollama, OpenAI, or any other service that implements the OpenAI embeddings API. Requires the optional `openai` package.

| Constructor parameter | Default | Description |
|-----------------------|---------|-------------|
| `base_url` | — | Base URL of the API (e.g. `http://localhost:8080/v1`). |
| `model` | `"default"` | Model name to use. |
| `api_key` | `"no-key-required"` | API key; many local servers accept any value. |
| `dimension` | `1024` | Expected vector dimensionality. |

**Usage:**

```python
from embedding_backend import OpenAICompatibleEmbeddingBackend

# llama.cpp server running on localhost
backend = OpenAICompatibleEmbeddingBackend(
    base_url="http://localhost:8080/v1",
    model="clip-vit-base-patch32",
    dimension=512,
)
result = backend.encode(image)

# Ollama
backend = OpenAICompatibleEmbeddingBackend(
    base_url="http://localhost:11434/v1",
    model="clip-vit-base-patch32",
)
```

---

## Module: `vector_index.py`

**Purpose:** Abstract vector similarity index and brute-force fallback.

### `VectorIndex` (abstract base class)

| Method | Signature | Description |
|--------|-----------|-------------|
| `add` | `(record_id: str, vector: np.ndarray) -> None` | Insert a vector. |
| `search` | `(query: np.ndarray, top_k: int) -> list[tuple[str, float]]` | Return `(record_id, distance)` sorted ascending (lower is better). |
| `delete` | `(record_id: str) -> bool` | Remove a vector. |
| `count` | `() -> int` | Number of vectors. |
| `close` | `() -> None` | Release resources. |

### `BruteForceIndex` (concrete implementation)

Stores all vectors in a `dict[str, np.ndarray]` and computes **cosine similarity** on every search. Suitable for small datasets or testing.

**Usage:**

```python
from vector_index import BruteForceIndex

idx = BruteForceIndex()
idx.add("img_a", np.random.rand(128).astype(np.float32))
results = idx.search(np.random.rand(128).astype(np.float32), top_k=5)
```

---

## Module: `qdrant_index.py`

**Purpose:** Qdrant-backed ANN vector index (optional, requires `qdrant-client`).

### `QdrantIndex` (implements `VectorIndex`)

| Constructor parameter | Default | Description |
|-----------------------|---------|-------------|
| `collection_name` | — | Qdrant collection name. |
| `url` | `None` | Qdrant server URL; `None` uses in-memory mode. |
| `vector_size` | `128` | Vector dimensionality (default for SIFT). |
| `distance` | `Distance.COSINE` | Distance metric. |

**Methods:** `add`, `search`, `delete`, `count`, `close` — all delegate to the Qdrant REST/HTTP client.

### `create_qdrant_index(collection_name, *, url=None, vector_size=128) -> QdrantIndex \| None`

Factory function that returns a `QdrantIndex` if `qdrant-client` is installed, otherwise `None` (so the caller can fall back to `BruteForceIndex`).

**Usage:**

```python
from qdrant_index import create_qdrant_index

idx = create_qdrant_index("sift_vectors", url="http://localhost:6333")
if idx is None:
    from vector_index import BruteForceIndex
    idx = BruteForceIndex()
```

---

## Module: `duplicate_finder.py`

**Purpose:** Duplicate image detection via perceptual-hash clustering.

### Dataclasses

| Class | Fields | Description |
|-------|--------|-------------|
| `DuplicatePair` (frozen) | `first: Path`, `second: Path`, `distance: int` | A pair of duplicate images with their Hamming distance. |
| `DuplicateGroup` | `images: list[ImageRecord]`, `pairs: list[DuplicatePair]`, `minimum_distance: int \| None` | A connected component of mutually similar images. |
| `_HashedRecord` (internal) | `record: ImageRecord`, `phash: imagehash.ImageHash` | Temporary pair used during clustering. |

### `find_duplicate_groups(records, threshold=5, top_n=10) -> list[DuplicateGroup]`

1. Parses pHash strings into `ImageHash` objects.
2. Computes pairwise Hamming distances between all records.
3. Uses **Union-Find (disjoint-set)** to merge records whose distance ≤ `threshold` into connected components.
4. Builds `DuplicateGroup` objects for components with ≥ 2 images.
5. Sorts groups by `minimum_distance` ascending, then by descending group size, then by first path.
6. Returns at most `top_n` groups (or all if `top_n` is `None`).

### `find_duplicate_groups_from_folder(folder_path, threshold=5, top_n=10, recursive=True) -> list[DuplicateGroup]`

Convenience wrapper: discovers images, computes pHash for each, builds `ImageRecord`s, then calls `find_duplicate_groups()`.

### `find_duplicates(folder_path, threshold=5, recursive=True) -> list[tuple[str, str]]`

Compatibility helper returning flat duplicate pairs as path-string tuples.

### `format_duplicate_groups(groups) -> str`

Formats groups into a human-readable multi-line string.

### `DuplicateGroup.to_dict(root_path=None) -> dict`

Serialises a group to a dict with `minimum_distance`, `images` (with relative paths when `root_path` is given), and `pairs`.

**Usage:**

```python
from duplicate_finder import find_duplicate_groups_from_folder, format_duplicate_groups

groups = find_duplicate_groups_from_folder("./test_image", threshold=5, top_n=10)
print(format_duplicate_groups(groups))
# Or:
for g in groups:
    print(g.to_dict())
```

---

## Module: `similarity_search.py`

**Purpose:** Feature-vector similarity search with LBR (Lowe's ratio) matching, optional RANSAC verification, and semantic embedding support.

### Module-level constants

| Name | Value | Description |
|------|-------|-------------|
| `RATIO_THRESHOLD` | `0.8` | Lowe's ratio threshold for good matches. |
| `MIN_MATCHES_FOR_SIMILARITY` | `5` | Minimum number of good matches required. |
| `SEARCH_MODE` | `Literal["sift", "semantic", "hybrid"]` | Type alias for search modes. |

### `SpatialVerificationResult` (frozen dataclass)

| Field | Type | Description |
|-------|------|-------------|
| `verified` | `bool` | Whether RANSAC found enough inliers. |
| `inlier_count` | `int` | Number of inlier matches. |
| `inlier_ratio` | `float` | `inlier_count / len(matches)`. |
| `homography` | `np.ndarray \| None` | 3×3 homography matrix, or `None`. |

### `ImageFeatureDatabase` (extends `ImageModels.ImageFeatureDatabase`)

| Constructor parameter | Default | Description |
|-----------------------|---------|-------------|
| `ratio_threshold` | `0.8` | Lowe's ratio threshold. |
| `minimum_matches` | `5` | Minimum good matches to consider a pair similar. |
| `require_ransac` | `False` | Whether to require RANSAC spatial verification. |
| `ransac_threshold` | `3.0` | RANSAC reprojection error threshold in pixels. |
| `minimum_inliers` | `4` | Minimum inliers for RANSAC to pass. |
| `vector_index` | `None` | Optional `VectorIndex` for ANN pre-filtering. |
| `embedding_backend` | `None` | Optional `ImageEmbeddingBackend` for semantic search. |
| `hybrid_weight` | `0.5` | Weight for semantic score in hybrid mode (0 = SIFT-only, 1 = semantic-only). |

**Methods:**

- `find_best_matches(query_descs, db_descs, *, ratio_threshold=None) -> list[cv2.DMatch]`
  Uses `cv2.BFMatcher` with `NORM_L2` and Lowe's ratio test to filter good matches.

- `verify_spatial_matches(query_keypoints, candidate_keypoints, matches, *, ransac_threshold=None, minimum_inliers=None) -> SpatialVerificationResult`
  Estimates a homography with `cv2.findHomography(..., cv2.RANSAC, ...)` and counts inliers.

- `search_similarity(query_image_path, *, top_n=10, minimum_matches=None, ratio_threshold=None, require_ransac=None, mode="sift") -> list[dict[str, object]]`
  1. Extracts SIFT features from the query image.
  2. If `mode` is `"semantic"` or `"hybrid"`, encodes the query image via the embedding backend.
  3. Retrieves candidate records (via vector index if available, otherwise scans all).
  4. For each candidate: finds best matches, checks minimum-match count, optionally verifies with RANSAC.
  5. Computes scores:
     - **SIFT mode:** `composite_score = distance_avg / match_ratio`
     - **Semantic mode:** `composite_score = 1 - cosine_similarity(query_embedding, candidate_embedding)`
     - **Hybrid mode:** `composite_score = (1 - hybrid_weight) * sift_score + hybrid_weight * semantic_score`
  6. Sorts results: by `semantic_score` (semantic mode), or `-ransac_inliers, composite_score, path` (RANSAC active), or `composite_score, path` (otherwise).
  7. Returns at most `top_n` results.

Each result dict contains: `path`, `relative_path`, `filename`, `sift_score`, `semantic_score`, `composite_score`, `good_matches_count`, `ratio`, `distance_avg`, `ransac_verified`, `ransac_inliers`, `ransac_ratio`.

**Usage:**

```python
from similarity_search import ImageFeatureDatabase
from embedding_backend import OpenAICompatibleEmbeddingBackend

# SIFT-only search (default, backward-compatible)
db = ImageFeatureDatabase(require_ransac=True)
results = db.search_similarity("query.jpg", top_n=10)

# Semantic search with a local llama.cpp server
backend = OpenAICompatibleEmbeddingBackend(
    base_url="http://localhost:8080/v1",
    model="clip-vit-base-patch32",
    dimension=512,
)
db_semantic = ImageFeatureDatabase(embedding_backend=backend)
results = db_semantic.search_similarity("query.jpg", mode="semantic", top_n=10)

# Hybrid search blending SIFT and semantic scores
db_hybrid = ImageFeatureDatabase(
    embedding_backend=backend,
    hybrid_weight=0.3,  # 70% SIFT, 30% semantic
)
results = db_hybrid.search_similarity("query.jpg", mode="hybrid", top_n=10)
for r in results:
    print(f"{r['path']}  "
          f"sift={r['sift_score']:.2f}  "
          f"semantic={r['semantic_score']:.2f}  "
          f"composite={r['composite_score']:.2f}")
```

---

## Module: `main.py`

**Purpose:** Application entry point orchestrating database building, duplicate detection, and similarity search.

### `build_feature_database(db, folder_path, *, recursive=True, extract_phash=True, extract_sift=True, max_workers=1, incremental=True, full_rebuild=False) -> DatabaseBuildResult`

Builds or updates the feature database from images in a folder.

> **Note:** The `max_workers` parameter is currently a no-op (reserved for future parallel extraction). The `db` parameter accepts any object with the `ImageFeatureDatabase` interface — this includes `image_models.ImageFeatureDatabase`, `similarity_search.ImageFeatureDatabase`, and `feature_store.FeatureStore`.
>
> **Note:** This function only extracts pHash and SIFT features. It does **not** compute semantic embeddings. For semantic or hybrid search modes, you must populate `record.embedding` manually after building the database (see Mode 9 below).

**Incremental mode** (`incremental=True`, `full_rebuild=False`):
- Compares each file's `(size_bytes, modified_at)` against stored signatures.
- Skips unchanged files.
- Removes records for files that no longer exist on disk.

**Full rebuild** (`full_rebuild=True`):
- Re-processes every image from scratch.

For each image:
1. Creates `ImageMetadata` from the path.
2. Optionally computes pHash and stores it on the `ImageRecord`.
3. Optionally extracts SIFT keypoints and descriptors and stores them.
4. Calls `db.add_record(record)`.

Returns a `DatabaseBuildResult` with `discovered`, `processed`, `skipped`, `failed`, and `errors`.

### `run_duplicate_check(folder_path, threshold=5, *, top_n=10, recursive=True)`

Prints a formatted report of duplicate groups found in the folder. Uses `MIN_MATCHES_FOR_SIMILARITY` as the default threshold.

### `run_similarity_search(db, query_image_path=None, *, top_n=10) -> list[dict]`

If `query_image_path` is `None`, uses the first image found in `TARGET_FOLDER` (`./test_image`). Runs `db.search_similarity()` and prints results with all scoring fields.

### `__main__` block (default execution)

```
1. Configure logging.
2. Create ImageFeatureDatabase(require_ransac=True).
3. build_feature_database(db, "./test_image")
4. If any images were processed:
   a. run_duplicate_check("./test_image", threshold=5)
   b. run_similarity_search(db)
5. Print "Project Execution Finished".
```

**Usage as a library:**

```python
from main import build_feature_database, run_duplicate_check, run_similarity_search
from similarity_search import ImageFeatureDatabase

db = ImageFeatureDatabase(require_ransac=True)
result = build_feature_database(db, "./my_images", incremental=True)
print(f"Processed {result.processed}, skipped {result.skipped}, failed {result.failed}")
run_duplicate_check("./my_images", threshold=5)
results = run_similarity_search(db, query_image_path="./my_images/photo.jpg")
```

---

## Module: `feature_store.py`

**Purpose:** SQLite-backed persistent storage for `ImageRecord` objects.

> **Interchangeability:** `FeatureStore` implements the same interface as `image_models.ImageFeatureDatabase` (`add_record`, `get_by_path`, `remove_by_path`, `records`, `file_signatures`, `__len__`). Functions like `build_feature_database` accept any object with this interface — you can swap in-memory and SQLite stores transparently.

### `FeatureStore`

| Constructor parameter | Default | Description |
|-----------------------|---------|-------------|
| `db_path` | `":memory:"` | SQLite file path. Use `":memory:"` for a transient store. |

**Schema:**

- `records` table: `normalized_path` (PK), `relative_path`, `metadata_json`, `phash`, `keypoints_json`, `descriptors_blob`, `embedding_blob`, `status`, `error`.
- `schema_info` table: tracks `schema_version`.

**Methods:**

- `add_record(record)` — Upsert (INSERT … ON CONFLICT DO UPDATE) using a transaction.
- `get_by_path(path)` — Returns an `ImageRecord` or `None`.
- `remove_by_path(path) -> bool` — Deletes and returns whether a row was removed.
- `records() -> list[ImageRecord]` — Returns all records ordered by path (case-insensitive).
- `__len__()` — Row count.
- `file_signatures()` — Returns `{path: (size_bytes, modified_at)}` for incremental-build detection.
- `close()` — Closes the SQLite connection.
- `__enter__` / `__exit__` — Context-manager support.

**Usage:**

```python
from feature_store import FeatureStore
from image_models import ImageRecord

with FeatureStore("output/store.db") as store:
    store.add_record(record)
    for r in store.records():
        print(r.path)
```

---

## Module: `benchmark.py`

**Purpose:** Performance benchmarking for scanning, building, pHash, and SIFT extraction.

### `BenchmarkResult` (dataclass)

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Benchmark name (e.g. `"scan"`, `"build"`, `"incremental_build"`, `"phash"`, `"sift"`). |
| `duration_seconds` | `float` | Elapsed time in seconds. |
| `images_processed` | `int` | Number of images processed (0 for non-scan benchmarks). |
| `memory_peak_bytes` | `int` | Peak memory tracked by `tracemalloc`. |
| `metadata` | `dict` | Extra keys such as `failed`, `skipped`, `iterations`. |

### Functions

| Name | Description |
|------|-------------|
| `benchmark_scan(folder_path, *, recursive=True) -> BenchmarkResult` | Measures image-discovery speed. |
| `benchmark_build(db, folder_path, *, recursive=True, extract_phash=True, extract_sift=True, incremental=False) -> BenchmarkResult` | Measures a full database build. |
| `benchmark_incremental_build(db, folder_path, *, recursive=True, extract_phash=True, extract_sift=True) -> tuple[BenchmarkResult, BenchmarkResult]` | Returns `(full_result, incremental_result)` for comparison. |
| `benchmark_phash(image_path, *, iterations=5) -> BenchmarkResult` | Measures average pHash calculation time. |
| `benchmark_sift(image_path, *, iterations=5) -> BenchmarkResult` | Measures average SIFT extraction time. |
| `print_summary(results)` | Prints a formatted table of all results. |

**Usage as CLI:**

```bash
python benchmark.py ./test_image
```

**Usage as library:**

```python
from benchmark import (
    benchmark_scan, benchmark_build, benchmark_incremental_build,
    benchmark_phash, benchmark_sift, print_summary,
)
from similarity_search import ImageFeatureDatabase

db = ImageFeatureDatabase()
print_summary([
    benchmark_scan("./test_image"),
    benchmark_build(db, "./test_image"),
    *benchmark_incremental_build(db, "./test_image"),
    benchmark_phash("./test_image/photo.jpg"),
    benchmark_sift("./test_image/photo.jpg"),
])
```

---

## Module: `cli.py`

**Purpose:** Typer-based command-line interface for all tool operations (Feature 7.1).

The CLI is structured with core logic functions separated from Typer command wrappers, enabling direct unit testing of each command.

### Core logic functions (callable directly in tests)

| Name | Description |
|------|-------------|
| `run_scan(folder, *, recursive=True, json_output=False, log_file=None) -> dict` | Scans a folder, builds the feature database, and returns a result dict. Prints human-readable or JSON output. |
| `run_duplicates(folder, *, threshold=5, top_n=10, recursive=True, json_output=False, log_file=None) -> list[dict]` | Finds duplicate groups and returns them as dicts. |
| `run_search(query, *, threshold=0.8, top_n=10, minimum_matches=5, ransac=False, mode="sift", hybrid_weight=0.5, database=None, full_rebuild=False, log_file=None) -> list[dict]` | Runs similarity search. If `database` is provided, loads records from that SQLite file; otherwise builds a fresh in-memory database from the query's parent folder. |
| `run_info(image, *, json_output=False, log_file=None) -> dict \| None` | Returns metadata for a single image. |
| `run_benchmark(folder, *, json_output=False, log_file=None) -> dict` | Runs scan and build benchmarks, returns a dict of durations. |

### Typer commands

```bash
# Scan a folder and build the database
python -m src.cli scan ./test_image [--recursive] [--json] [--log-file output/debug.log]

# Find duplicate groups
python -m src.cli duplicates ./test_image [--threshold 3] [--top-n 5] [--json]

# Similarity search
python -m src.cli search ./test_image/photo.jpg [--mode sift|semantic|hybrid] [--ransac] [--top-n 10] [--database output/features.db]

# Image metadata
python -m src.cli info ./test_image/photo.jpg [--json]

# Performance benchmarks
python -m src.cli benchmark ./test_image [--json]
```

**Usage as a library:**

```python
from cli import run_scan, run_duplicates, run_search, run_info, run_benchmark

# Scan
result = run_scan("./test_image", json_output=True)
print(result["processed"], "images processed")

# Duplicates
groups = run_duplicates("./test_image", threshold=3, top_n=5)

# Search with pre-built SQLite database
results = run_search("./test_image/photo.jpg", mode="hybrid", database="output/features.db")

# Info
info = run_info("./test_image/photo.jpg", json_output=True)

# Benchmark
stats = run_benchmark("./test_image", json_output=True)
```

---

## Module: `reports.py`

**Purpose:** Report generation in text, JSON, and HTML formats (Feature 7.2).

### Functions

| Name | Signature | Description |
|------|-----------|-------------|
| `format_text_report` | `(groups, results) -> str` | Human-readable text with section separators. Suitable for console output or logging. |
| `format_json_report` | `(groups, results, root_path=None) -> str` | JSON string with `duplicate_groups` and `search_results` keys. Uses `_json_default` for numpy serialization. |
| `generate_html_report` | `(groups, results, output_path=None) -> str` | Self-contained HTML with inline CSS/JS. User-controlled paths and filenames are HTML-escaped for XSS safety. If `output_path` is given, the file is written; otherwise the HTML string is returned. |

**Usage:**

```python
from reports import format_text_report, format_json_report, generate_html_report
from duplicate_finder import find_duplicate_groups_from_folder
from similarity_search import ImageFeatureDatabase

groups = find_duplicate_groups_from_folder("./test_image")
db = ImageFeatureDatabase()
results = db.search_similarity("./test_image/photo.jpg")

# Console
print(format_text_report(groups=groups, results=results))

# JSON file
with open("report.json", "w") as f:
    f.write(format_json_report(groups=groups, results=results, root_path="./test_image"))

# HTML report (browser-viewable)
generate_html_report(groups=groups, results=results, output_path="output/report.html")
```

---

## Module: `api.py`

**Purpose:** FastAPI REST service exposing all tool operations over HTTP (Feature 8.1).

### Endpoints

| Method | Path | Body | Description |
|--------|------|------|-------------|
| `GET` | `/health` | — | Returns `{"status": "ok"}`. |
| `POST` | `/images/scan` | `{"folder": str, "recursive": bool}` | Scans a folder and builds the shared in-memory feature database. |
| `GET` | `/images` | — | Lists all image metadata records currently in the database. |
| `GET` | `/images/{image_path}` | — | Returns metadata for a single image (404 if not found). |
| `POST` | `/duplicates` | `{"folder": str, "threshold": int, "top_n": int}` | Finds and returns duplicate groups. |
| `POST` | `/search` | `{"query": str, "mode": str, "ransac": bool, "top_n": int}` | Returns similarity search results. |
| `DELETE` | `/images/{image_path}` | — | Removes an image record from the database (404 if not found). |

A `SharedDatabase` class holds a single `ImageFeatureDatabase` instance shared across all requests. NumPy arrays are recursively serialized to Python lists via `_serialize()` before JSON responses.

**Usage:**

```bash
# Start the server
python -m src.api

# Then interact via HTTP:
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/images/scan \
     -H "Content-Type: application/json" \
     -d '{"folder": "./test_image"}'
curl http://127.0.0.1:8000/images
curl -X POST http://127.0.0.1:8000/duplicates \
     -H "Content-Type: application/json" \
     -d '{"folder": "./test_image", "threshold": 5}'
curl -X POST http://127.0.0.1:8000/search \
     -H "Content-Type: application/json" \
     -d '{"query": "./test_image/photo.jpg", "mode": "hybrid", "ransac": true}'
```

---

## Running the Project — Different Modes

> **Note on `TARGET_FOLDER`:** The default entry point (`python main.py`) hardcodes the target folder to `../test_image`. To search a different folder, use the programmatic library modes below or set `TARGET_FOLDER` before importing.

### Mode 1: Default full pipeline (entry point)

```bash
cd src
python main.py
```

This builds the feature database from `./test_image`, runs duplicate detection, then runs similarity search using the first image in the folder as the query.

### Mode 2: With file logging

```bash
python main.py --log-file output/debug.log
```

### Mode 3: Programmatic library use

```python
from main import build_feature_database, run_duplicate_check, run_similarity_search
from similarity_search import ImageFeatureDatabase
from qdrant_index import create_qdrant_index
from embedding_backend import OpenAICompatibleEmbeddingBackend

# With Qdrant (optional, requires qdrant-client + running server)
vector_idx = create_qdrant_index("sift_vectors", url="http://localhost:6333")
db = ImageFeatureDatabase(require_ransac=True, vector_index=vector_idx)

# Build / incremental rebuild
result = build_feature_database(db, "./test_image", incremental=True)
print(f"Processed {result.processed}, Skipped {result.skipped}, Failed {result.failed}")

# Duplicate detection
run_duplicate_check("./test_image", threshold=5, top_n=10)

# Similarity search with a specific query
results = run_similarity_search(db, query_image_path="./test_image/photo_a.jpg", top_n=5)
```

### Mode 4: Semantic / hybrid search

```python
from similarity_search import ImageFeatureDatabase
from embedding_backend import OpenAICompatibleEmbeddingBackend
from image_loader import load_image

# Connect to a local llama.cpp server with a CLIP model
backend = OpenAICompatibleEmbeddingBackend(
    base_url="http://localhost:8080/v1",
    model="clip-vit-base-patch32",
    dimension=512,
)
db = ImageFeatureDatabase(embedding_backend=backend, hybrid_weight=0.4)

# Step 1: Build the database with SIFT features (as usual)
from main import build_feature_database
result = build_feature_database(db, "./test_image", incremental=False)

# Step 2: Populate embeddings on each record (required for semantic/hybrid search)
for record in db.records():
    pil_img = load_image(record.path)
    if pil_img is not None:
        emb = backend.encode(pil_img)
        record.embedding = emb.embedding  # type: ignore[assignment]

# Step 3: Search
# Semantic-only search
results = db.search_similarity("query.jpg", mode="semantic", top_n=10)

# Hybrid search (60% SIFT, 40% semantic)
results = db.search_similarity("query.jpg", mode="hybrid", top_n=10)
for r in results:
    print(f"{r['path']}  "
          f"sift={r['sift_score']:.2f}  "
          f"semantic={r['semantic_score']:.2f}  "
          f"composite={r['composite_score']:.2f}")
```

### Mode 5: Benchmark only

```bash
python benchmark.py ./test_image
```

Or call individual benchmark functions from Python (see Module section above).

### Mode 6: Incremental vs. full build comparison

```python
from benchmark import benchmark_incremental_build
from similarity_search import ImageFeatureDatabase

db = ImageFeatureDatabase()
full, inc = benchmark_incremental_build(db, "./test_image")
print(f"Full build:   {full.duration_seconds:.3f}s")
print(f"Incremental:  {inc.duration_seconds:.3f}s (skipped {inc.metadata.get('skipped', 0)} files)")
```

### Mode 7: Using persistent SQLite storage

```python
from feature_store import FeatureStore
from main import build_feature_database
from similarity_search import ImageFeatureDatabase

with FeatureStore("output/features.db") as store:
    # FeatureStore and ImageFeatureDatabase share the same add_record/get_by_path/remove_by_path interface.
    # You can swap the underlying store transparently.
    result = build_feature_database(store, "./test_image", incremental=False)

# Reload later and run searches
with FeatureStore("output/features.db") as store:
    db = ImageFeatureDatabase()
    # Copy records from persistent store into the search-enabled db
    for record in store.records():
        db.add_record(record)
    results = db.search_similarity("./test_image/photo.jpg", top_n=5)
```

### Mode 8: Standalone duplicate finder

```python
from duplicate_finder import find_duplicate_groups_from_folder, find_duplicates, format_duplicate_groups

groups = find_duplicate_groups_from_folder("./test_image", threshold=3, top_n=5)
print(format_duplicate_groups(groups))

# Or get flat pairs:
pairs = find_duplicates("./test_image", threshold=3)
for a, b in pairs:
    print(f"{a}  ==  {b}")
```

### Mode 9: Full persistence + semantic search pipeline

```python
from feature_store import FeatureStore
from main import build_feature_database
from similarity_search import ImageFeatureDatabase
from embedding_backend import OpenAICompatibleEmbeddingBackend
from image_loader import load_image

# --- Phase 1: Build with SIFT + persist to SQLite ---
with FeatureStore("output/features.db") as store:
    result = build_feature_database(store, "./test_image", incremental=False)
    print(f"Built: {result.processed} processed, {result.skipped} skipped, {result.failed} failed")

# --- Phase 2: Load from SQLite, add search layer, populate embeddings ---
with FeatureStore("output/features.db") as store:
    backend = OpenAICompatibleEmbeddingBackend(
        base_url="http://localhost:8080/v1",
        model="clip-vit-base-patch32",
        dimension=512,
    )
    db = ImageFeatureDatabase(embedding_backend=backend, hybrid_weight=0.3)
    for record in store.records():
        pil_img = load_image(record.path)
        if pil_img is not None:
            emb = backend.encode(pil_img)
            record.embedding = emb.embedding  # type: ignore[assignment]
        db.add_record(record)

    # Hybrid search
    results = db.search_similarity("./test_image/photo.jpg", mode="hybrid", top_n=10)
    for r in results:
        print(f"{r['path']}  composite={r['composite_score']:.2f}")
```

---

## Project Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│                          main.py                                  │
│  build_feature_database()                                        │
│  run_duplicate_check()                                           │
│  run_similarity_search()                                         │
└───────┬───────────────────────┬──────────────────────────────────┘
        │                       │
        ▼                       ▼
┌──────────────────┐   ┌──────────────────────────────────────┐
│  image_loader.py │   │       similarity_search.py           │
│  discover_…      │   │  ImageFeatureDatabase                │
│  load_image()    │   │    .find_best_matches()              │
└───────┬──────────┘   │    .verify_spatial_matches()         │
        │              │    .search_similarity(mode=...)      │
        ▼              └───────────────┬──────────────────────┘
┌──────────────────┐                   │
│  image_hasher.py │                   ▼
│  calculate_phash │   ┌──────────────────────────────┐
│  get_hamming_…   │   │     vector_index.py          │
└───────┬──────────┘   │   BruteForceIndex            │
        │              └───────────────┬──────────────┘
        ▼                              │
┌──────────────────┐                   │
│ sift_extractor.py│                   │
│ extract_sift_…   │                   │
└───────┬──────────┘                   │
        │                             │
        ▼                              ▼
┌─────────────────────────────────────────────────┐
│           image_models.py                        │
│  ImageMetadata  ImageRecord  ImageFeatureDB      │
│  (in-memory store, base class)                   │
└─────────────────────────────────────────────────┘
               ▲                ▲
               │                │
┌─────────────┴────────┐
│   duplicate_finder.py │
│  find_duplicate_…    │
└──────────────────────┘
               ▲
               │
┌─────────────┴──────────────┐
│    feature_store.py        │
│    FeatureStore (SQLite)   │
│    (same interface as      │
│     ImageFeatureDatabase)  │
└────────────────────────────┘

┌────────────────────────────┐
│       embedding_backend.py │
│  ImageEmbeddingBackend     │
│  MockEmbeddingBackend      │
│  OpenAICompatibleBackend   │
└────────────────────────────┘

┌────────────────────────────┐
│       benchmark.py         │
│  benchmark_scan/build/…    │
└────────────────────────────┘
```

---

## Dependency Graph

```
__init__.py
image_models.py          ← PIL, numpy
image_loader.py          ← PIL
image_hasher.py          ← PIL, imagehash
sift_extractor.py        ← cv2, numpy
vector_index.py          ← numpy
qdrant_index.py          ← numpy, qdrant-client (optional)
embedding_backend.py     ← numpy, PIL, openai (optional)
duplicate_finder.py      ← imagehash, numpy, image_loader, image_hasher, image_models
similarity_search.py     ← cv2, numpy, image_models, sift_extractor, vector_index, embedding_backend
                           ↳ extends image_models.ImageFeatureDatabase
feature_store.py         ← sqlite3, json, image_models
                           ↳ same interface as image_models.ImageFeatureDatabase
main.py                  ← all above
benchmark.py             ← main, image_loader, image_models
```
