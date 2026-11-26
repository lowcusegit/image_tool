# image_tool/src/similarity_search.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from image_models import ImageFeatureDatabase as RecordDatabase
from image_models import ImageMetadata, ImageRecord
from sift_extractor import extract_sift_features
from vector_index import VectorIndex


RATIO_THRESHOLD = 0.8
MIN_MATCHES_FOR_SIMILARITY = 5
SEARCH_MODE = Literal["sift", "semantic", "hybrid"]


@dataclass(frozen=True)
class SpatialVerificationResult:
    verified: bool
    inlier_count: int
    inlier_ratio: float
    homography: np.ndarray | None = None


class ImageFeatureDatabase(RecordDatabase):
    def __init__(
        self,
        *,
        ratio_threshold: float = RATIO_THRESHOLD,
        minimum_matches: int = MIN_MATCHES_FOR_SIMILARITY,
        require_ransac: bool = False,
        ransac_threshold: float = 3.0,
        minimum_inliers: int = 4,
        vector_index: VectorIndex | None = None,
        embedding_backend=None,
        hybrid_weight: float = 0.5,
    ):
        super().__init__()
        self.ratio_threshold = ratio_threshold
        self.minimum_matches = minimum_matches
        self.require_ransac = require_ransac
        self.ransac_threshold = ransac_threshold
        self.minimum_inliers = minimum_inliers
        self.vector_index = vector_index
        self.embedding_backend = embedding_backend
        self.hybrid_weight = hybrid_weight

    def add_image_to_database(
        self,
        image_path: str | Path,
        keypoints: list[cv2.KeyPoint] | None,
        descriptors: np.ndarray | None,
    ) -> ImageRecord:
        path = Path(image_path).expanduser().resolve()
        record = ImageRecord(
            metadata=ImageMetadata.from_path(path, path.parent),
            keypoints=keypoints,
            descriptors=descriptors,
        )
        self.add_record(record)
        return record

    def find_best_matches(
        self,
        query_descs: np.ndarray,
        db_descs: np.ndarray,
        *,
        ratio_threshold: float | None = None,
    ) -> list[cv2.DMatch]:
        query = _descriptor_array(query_descs)
        database = _descriptor_array(db_descs)
        if query is None or database is None or query.shape[0] == 0 or database.shape[0] < 2:
            return []
        if query.shape[1] != database.shape[1]:
            return []

        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        neighbor_count = min(2, database.shape[0])
        matches = matcher.knnMatch(query, database, k=neighbor_count)
        threshold = self.ratio_threshold if ratio_threshold is None else ratio_threshold
        good_matches: list[cv2.DMatch] = []

        for match_group in matches:
            if len(match_group) < 2:
                continue
            best, second = match_group[0], match_group[1]
            if best.distance < second.distance * threshold:
                good_matches.append(best)
        return good_matches

    def verify_spatial_matches(
        self,
        query_keypoints: list[cv2.KeyPoint],
        candidate_keypoints: list[cv2.KeyPoint],
        matches: list[cv2.DMatch],
        *,
        ransac_threshold: float | None = None,
        minimum_inliers: int | None = None,
    ) -> SpatialVerificationResult:
        required_inliers = self.minimum_inliers if minimum_inliers is None else minimum_inliers
        if len(matches) < 4 or len(query_keypoints) < 4 or len(candidate_keypoints) < 4:
            return SpatialVerificationResult(False, 0, 0.0, None)

        source_points = np.float32(
            [query_keypoints[match.queryIdx].pt for match in matches]
        )
        destination_points = np.float32(
            [candidate_keypoints[match.trainIdx].pt for match in matches]
        )
        threshold = self.ransac_threshold if ransac_threshold is None else ransac_threshold
        try:
            homography, mask = cv2.findHomography(
                source_points,
                destination_points,
                cv2.RANSAC,
                threshold,
            )
        except cv2.error:
            return SpatialVerificationResult(False, 0, 0.0, None)

        if homography is None or mask is None:
            return SpatialVerificationResult(False, 0, 0.0, None)
        inlier_count = int(np.count_nonzero(mask))
        return SpatialVerificationResult(
            verified=inlier_count >= required_inliers,
            inlier_count=inlier_count,
            inlier_ratio=inlier_count / len(matches),
            homography=homography,
        )

    def search_similarity(
        self,
        query_image_path: str | Path,
        *,
        top_n: int | None = 10,
        minimum_matches: int | None = None,
        ratio_threshold: float | None = None,
        require_ransac: bool | None = None,
        mode: SEARCH_MODE = "sift",
    ) -> list[dict[str, object]]:
        if top_n is not None and top_n < 0:
            raise ValueError("top_n must be non-negative or None")
        if mode not in ("sift", "semantic", "hybrid"):
            raise ValueError("mode must be 'sift', 'semantic', or 'hybrid'")
        query_path = Path(query_image_path).expanduser().resolve()
        query_keypoints, query_descriptors = extract_sift_features(query_path)
        query_array = _descriptor_array(query_descriptors)
        required_matches = (
            self.minimum_matches if minimum_matches is None else minimum_matches
        )
        use_ransac = self.require_ransac if require_ransac is None else require_ransac

        results: list[dict[str, object]] = []

        if mode in ("semantic", "hybrid"):
            if self.embedding_backend is None:
                return []
            from embedding_backend import EmbeddingResult

            try:
                from image_loader import load_image
                query_pil = load_image(query_path)
                if query_pil is not None:
                    query_embedding_result = self.embedding_backend.encode(query_pil)
                else:
                    query_embedding_result = None
            except Exception:
                query_embedding_result = None
        else:
            query_embedding_result = None

        if mode in ("sift", "hybrid") and (query_array is None or query_array.shape[0] == 0):
            if mode == "sift":
                return []
            query_embedding_result = None

        if mode == "semantic" and query_embedding_result is None:
            return []

        candidate_records = self._candidate_records(query_array, query_path)
        if not candidate_records:
            if mode == "semantic" and query_embedding_result is not None:
                candidate_records = [
                    record
                    for record in self.records()
                    if record.path != query_path and record.embedding is not None
                ]
            else:
                return []

        for record in candidate_records:
            result_entry: dict[str, object] = {
                "path": str(record.path),
                "relative_path": str(record.metadata.relative_path),
                "filename": record.metadata.filename,
                "sift_score": None,
                "semantic_score": None,
                "composite_score": None,
                "good_matches_count": 0,
                "ratio": 0.0,
                "distance_avg": 0.0,
                "ransac_verified": False,
                "ransac_inliers": 0,
                "ransac_ratio": 0.0,
            }

            if mode in ("sift", "hybrid"):
                candidate_array = _descriptor_array(record.descriptors)
                if candidate_array is None or candidate_array.shape[0] == 0:
                    continue

                matches = self.find_best_matches(
                    query_array,
                    candidate_array,
                    ratio_threshold=ratio_threshold,
                )
                if len(matches) < required_matches:
                    continue

                verification = SpatialVerificationResult(False, 0, 0.0, None)
                if use_ransac:
                    verification = self.verify_spatial_matches(
                        query_keypoints,
                        record.keypoints or [],
                        matches,
                    )
                    if not verification.verified:
                        continue

                good_match_count = len(matches)
                match_ratio = good_match_count / query_array.shape[0]
                average_distance = float(
                    np.mean([match.distance for match in matches])
                )
                sift_score = average_distance / match_ratio
                result_entry.update({
                    "good_matches_count": good_match_count,
                    "ratio": match_ratio,
                    "distance_avg": average_distance,
                    "sift_score": sift_score,
                    "ransac_verified": verification.verified,
                    "ransac_inliers": verification.inlier_count,
                    "ransac_ratio": verification.inlier_ratio,
                })

            if mode in ("semantic", "hybrid") and self.embedding_backend is not None:
                if record.embedding is None:
                    continue
                try:
                    query_vec = np.asarray(query_embedding_result.embedding, dtype=np.float32)
                    cand_vec = np.asarray(record.embedding, dtype=np.float32)
                    norm_q = np.linalg.norm(query_vec)
                    norm_c = np.linalg.norm(cand_vec)
                    if norm_q == 0 or norm_c == 0:
                        semantic_dist = 1.0
                    else:
                        semantic_dist = 1.0 - float(
                            np.dot(query_vec, cand_vec) / (norm_q * norm_c)
                        )
                    result_entry["semantic_score"] = semantic_dist
                except Exception:
                    if mode == "semantic":
                        continue

            if mode == "sift":
                result_entry["composite_score"] = result_entry["sift_score"]
            elif mode == "semantic":
                result_entry["composite_score"] = result_entry["semantic_score"]
            else:
                sift_s = result_entry["sift_score"]
                sem_s = result_entry["semantic_score"]
                if sift_s is None or sem_s is None:
                    continue
                weight = self.hybrid_weight
                result_entry["composite_score"] = (1 - weight) * sift_s + weight * sem_s

            results.append(result_entry)

        if mode == "semantic":
            results.sort(
                key=lambda r: (
                    float(r["semantic_score"]),
                    str(r["path"]).casefold(),
                )
            )
        elif use_ransac:
            results.sort(
                key=lambda r: (
                    float(-r["ransac_inliers"]),
                    float(r["composite_score"]),
                    str(r["path"]).casefold(),
                )
            )
        else:
            results.sort(
                key=lambda r: (
                    float(r["composite_score"]),
                    str(r["path"]).casefold(),
                )
            )
        return results if top_n is None else results[:top_n]

    def _candidate_records(
        self,
        query_array: np.ndarray,
        query_path: Path,
        *,
        top_k: int | None = None,
    ) -> list[ImageRecord]:
        if self.vector_index is not None and self.vector_index.count() > 0:
            k = top_k if top_k is not None else 50
            hits = self.vector_index.search(query_array, top_k=k)
            candidates: list[ImageRecord] = []
            for record_id, _ in hits:
                record = self.get_by_path(record_id)
                if record is not None and record.path != query_path:
                    candidates.append(record)
            return candidates
        return [
            record
            for record in self.records()
            if record.path != query_path
        ]


def _descriptor_array(descriptors: np.ndarray | None) -> np.ndarray | None:
    if descriptors is None:
        return None
    try:
        array = np.asarray(descriptors, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if array.ndim != 2:
        return None
    return array
