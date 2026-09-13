# image_tool/src/sift_extractor.py

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def extract_sift_features(
    image_path: str | Path,
    *,
    nfeatures: int = 0,
    contrast_threshold: float = 0.04,
    edge_threshold: int = 10,
    sigma: float = 1.6,
) -> tuple[list[cv2.KeyPoint], np.ndarray]:
    """Extract SIFT keypoints and descriptors without side-effect output."""
    path = Path(image_path).expanduser()
    if not path.is_file():
        return [], []

    try:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return [], []

        sift = cv2.SIFT_create(
            nfeatures=nfeatures,
            contrastThreshold=contrast_threshold,
            edgeThreshold=edge_threshold,
            sigma=sigma,
        )
        keypoints, descriptors = sift.detectAndCompute(image, None)
        if descriptors is None:
            return list(keypoints), []
        return list(keypoints), np.asarray(descriptors, dtype=np.float32)
    except (cv2.error, OSError, ValueError, TypeError):
        return [], []
