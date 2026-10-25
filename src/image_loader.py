# image_tool/src/image_loader.py

from __future__ import annotations

import os
from collections.abc import Collection
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps


def _normalize_formats(supported_formats: Collection[str] | None) -> set[str] | None:
    if supported_formats is None:
        return None

    return {
        f".{item.lower().lstrip('.')}" if not item.lower().lstrip('.').startswith('.') else item.lower()
        for item in supported_formats
    }


def _candidate_image_extensions() -> set[str]:
    extensions = {
        extension.lower()
        for extension in Image.registered_extensions()
        if extension and Image.registered_extensions().get(extension) is not None
    }
    return extensions or {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.gif'}


def _is_readable_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, SyntaxError, ValueError):
        return False


def discover_image_files(
    folder_path: str | os.PathLike[str],
    recursive: bool = True,
    supported_formats: Collection[str] | None = None,
    follow_symlinks: bool = False,
) -> list[Path]:
    """Return readable image files below *folder_path*.

    By default, candidate extensions come from Pillow's registered image
    formats. When *supported_formats* is supplied, it is treated as an explicit
    set of extensions; image content is still verified before a path is
    returned. This allows an unusual extension to be used when its format is
    explicitly configured.

    Args:
        folder_path: Directory to scan.
        recursive: Whether subdirectories should be searched.
        supported_formats: Optional extensions such as ``{'.png', '.bmp'}``.
        follow_symlinks: Whether to follow symbolic links. Defaults to ``False``.

    Returns:
        Sorted absolute paths to readable image files.
    """
    folder = Path(folder_path).expanduser()
    if not folder.exists() or not folder.is_dir():
        return []

    configured_formats = _normalize_formats(supported_formats)
    candidate_extensions = configured_formats or _candidate_image_extensions()
    iterator = folder.rglob('*') if recursive else folder.iterdir()

    discovered: list[Path] = []
    for candidate in iterator:
        try:
            if not follow_symlinks and candidate.is_symlink():
                continue
            if not candidate.is_file():
                continue
            if candidate.suffix.lower() not in candidate_extensions:
                continue
            if not _is_readable_image(candidate):
                continue
            discovered.append(candidate.resolve())
        except OSError:
            continue

    return sorted(discovered, key=lambda path: str(path).casefold())


def load_image(
    image_path: str | os.PathLike[str],
    *,
    max_pixels: int | None = 20_000_000,
) -> Optional[Image.Image]:
    """
    Loads and validates an image using Pillow.

    The returned image is RGB and has EXIF orientation applied. Core library
    code returns ``None`` for invalid inputs instead of printing errors.

    Args:
        image_path: Path to the image file.
        max_pixels: Maximum source pixel count, or ``None`` to disable the
            limit.

    Returns:
        A loaded RGB PIL image if successful, otherwise ``None``.
    """
    if max_pixels is not None and max_pixels <= 0:
        return None

    path = Path(image_path).expanduser()
    if not path.is_file():
        return None

    try:
        with Image.open(path) as source:
            if max_pixels is not None and source.width * source.height > max_pixels:
                return None
            image = ImageOps.exif_transpose(source)
            image.load()
            if image.mode != 'RGB':
                image = image.convert('RGB')
            return image
    except (OSError, SyntaxError, ValueError):
        return None
