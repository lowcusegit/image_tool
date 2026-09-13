# image_tool/src/duplicate_finder.py

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import imagehash
import numpy as np

from image_hasher import calculate_phash
from image_loader import discover_image_files
from image_models import ImageRecord


@dataclass(frozen=True)
class DuplicatePair:
    first: Path
    second: Path
    distance: int


@dataclass
class DuplicateGroup:
    images: list[ImageRecord]
    pairs: list[DuplicatePair] = field(default_factory=list)
    minimum_distance: int | None = None

    @property
    def paths(self) -> list[Path]:
        return [image.path for image in self.images]

    def to_dict(self, root_path: str | Path | None = None) -> dict[str, object]:
        root = Path(root_path).expanduser().resolve() if root_path is not None else None
        return {
            "minimum_distance": self.minimum_distance,
            "images": [
                {
                    "path": str(image.path),
                    "relative_path": (
                        str(image.metadata.relative_path)
                        if root is None
                        else str(_relative_path(image.path, root))
                    ),
                    "filename": image.metadata.filename,
                    "size_bytes": image.metadata.size_bytes,
                    "width": image.metadata.width,
                    "height": image.metadata.height,
                    "image_format": image.metadata.image_format,
                }
                for image in self.images
            ],
            "pairs": [
                {
                    "first": str(pair.first),
                    "second": str(pair.second),
                    "distance": pair.distance,
                }
                for pair in self.pairs
            ],
        }


@dataclass
class _HashedRecord:
    record: ImageRecord
    phash: imagehash.ImageHash


def find_duplicate_groups(
    records: Iterable[ImageRecord],
    threshold: int = 5,
    top_n: int | None = 10,
) -> list[DuplicateGroup]:
    """Group images whose perceptual hashes are within *threshold* bits.

    Groups are connected components: if A matches B and B matches C, all three images are
    considered one duplicate group. The returned groups are sorted by minimum
    pairwise distance, then by descending group size and path.
    """
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    if top_n is not None and top_n < 0:
        raise ValueError("top_n must be non-negative or None")

    hashed_records = [
        (record, phash)
        for record in records
        if (phash := _parse_phash(record.phash)) is not None
    ]
    if len(hashed_records) < 2:
        return []

    parents = list(range(len(hashed_records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    distances: dict[tuple[int, int], int] = {}
    for first_index in range(len(hashed_records)):
        for second_index in range(first_index + 1, len(hashed_records)):
            distance = hashed_records[first_index][1] - hashed_records[second_index][1]
            if distance <= threshold:
                distances[first_index, second_index] = distance
                union(first_index, second_index)

    components: dict[int, list[int]] = {}
    for index in range(len(hashed_records)):
        components.setdefault(find(index), []).append(index)

    groups: list[DuplicateGroup] = []
    for component in components.values():
        if len(component) < 2:
            continue
        component_set = set(component)
        pairs = [
            DuplicatePair(
                first=hashed_records[first][0].path,
                second=hashed_records[second][0].path,
                distance=distance,
            )
            for (first, second), distance in sorted(
                distances.items(),
                key=lambda item: (
                    hashed_records[item[0][0]][0].path,
                    hashed_records[item[0][1]][0].path,
                ),
            )
            if first in component_set and second in component_set
        ]
        group_records = sorted(
            (hashed_records[index][0] for index in component),
            key=lambda record: str(record.path).casefold(),
        )
        group_distances = [pair.distance for pair in pairs]
        groups.append(
            DuplicateGroup(
                images=group_records,
                pairs=pairs,
                minimum_distance=min(group_distances) if group_distances else None,
            )
        )

    groups.sort(
        key=lambda group: (
            group.minimum_distance if group.minimum_distance is not None else np.iinfo(np.int64).max,
            -len(group.images),
            str(group.paths[0]).casefold(),
        )
    )
    return groups if top_n is None else groups[:top_n]


def find_duplicate_groups_from_folder(
    folder_path: str | Path,
    threshold: int = 5,
    top_n: int | None = 10,
    recursive: bool = True,
) -> list[DuplicateGroup]:
    records = [
        ImageRecord(
            metadata=_metadata_from_path(path, folder_path),
            phash=(str(hash_value) if (hash_value := calculate_phash(path)) is not None else None),
        )
        for path in discover_image_files(folder_path, recursive=recursive)
    ]
    return find_duplicate_groups(records, threshold=threshold, top_n=top_n)


def find_duplicates(
    folder_path: str | Path,
    threshold: int = 5,
    recursive: bool = True,
) -> list[tuple[str, str]]:
    """Compatibility helper returning duplicate pairs as path strings."""
    groups = find_duplicate_groups_from_folder(
        folder_path,
        threshold=threshold,
        top_n=None,
        recursive=recursive,
    )
    return [
        (str(pair.first), str(pair.second))
        for group in groups
        for pair in group.pairs
    ]


def format_duplicate_groups(groups: Iterable[DuplicateGroup]) -> str:
    group_list = list(groups)
    lines: list[str] = []
    for index, group in enumerate(group_list, start=1):
        lines.append(f"Group {index}")
        lines.append(f"  Minimum distance: {group.minimum_distance}")
        lines.append("  Images:")
        lines.extend(f"    {path}" for path in group.paths)
        if index < len(group_list):
            lines.append("")
    return "\n".join(lines) if lines else "No duplicate groups found."


def _parse_phash(value: str | imagehash.ImageHash | None) -> imagehash.ImageHash | None:
    if value is None:
        return None
    if isinstance(value, imagehash.ImageHash):
        return value
    try:
        return imagehash.hex_to_hash(value)
    except (TypeError, ValueError):
        return None


def _metadata_from_path(path: str | Path, root_path: str | Path) -> ImageMetadata:
    from image_models import ImageMetadata

    return ImageMetadata.from_path(path, root_path)


def _relative_path(path: Path, root: Path) -> Path:
    try:
        return path.relative_to(root)
    except ValueError:
        return Path(path.name)
