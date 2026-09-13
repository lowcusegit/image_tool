# image_tool/src/image_hasher.py

from __future__ import annotations

from pathlib import Path
from typing import Optional

import imagehash
from PIL import Image, ImageOps


def calculate_phash(
    image_path: str | Path,
    *,
    hash_size: int = 8,
    max_dimension: int = 512,
) -> Optional[imagehash.ImageHash]:
    """Calculate a perceptual hash from a bounded-size image representation.

    The source image is orientation-corrected and resized so that neither
    dimension exceeds *max_dimension* before hashing. This keeps processing
    time predictable for large images while retaining the standard pHash
    behavior for ordinary inputs.

    Args:
        image_path: Path to the image file.
        hash_size: Number of bits per pHash dimension.
        max_dimension: Maximum width or height used for hashing, or ``None``
            to hash the source dimensions.

    Returns:
        An ``ImageHash`` when the image can be read and hashed, otherwise
        ``None``.
    """
    if hash_size <= 0:
        return None
    if max_dimension is not None and max_dimension <= 0:
        return None

    path = Path(image_path).expanduser()
    if not path.is_file():
        return None

    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            image.load()
            if max_dimension is not None:
                image.thumbnail(
                    (max_dimension, max_dimension),
                    Image.Resampling.LANCZOS,
                )
            if image.mode not in ('RGB', 'L'):
                image = image.convert('RGB')
            return imagehash.phash(image, hash_size=hash_size)
    except (OSError, SyntaxError, ValueError, TypeError):
        return None


def get_hamming_distance(
    hash1: imagehash.ImageHash,
    hash2: imagehash.ImageHash,
) -> int:
    """Return the number of differing bits between two image hashes."""
    return hash1 - hash2
