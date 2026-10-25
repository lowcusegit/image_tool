# image_tool/src/image_models.py

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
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

    @classmethod
    def from_path(
        cls,
        image_path: str | Path,
        root_path: str | Path | None = None,
    ) -> "ImageMetadata":
        path = Path(image_path).expanduser().resolve()
        root = Path(root_path).expanduser().resolve() if root_path is not None else path.parent
        try:
            relative_path = path.relative_to(root)
        except ValueError:
            relative_path = Path(path.name)

        stat = path.stat()
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source)
            width, height = oriented.size
            image_format = oriented.format or source.format or path.suffix.lstrip(".").upper()

        return cls(
            path=path,
            relative_path=relative_path,
            filename=path.name,
            size_bytes=stat.st_size,
            width=width,
            height=height,
            image_format=image_format,
            modified_at=stat.st_mtime,
            created_at=getattr(stat, "st_ctime", None),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "relative_path": str(self.relative_path),
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "image_format": self.image_format,
            "modified_at": self.modified_at,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImageMetadata":
        return cls(
            path=Path(data["path"]),
            relative_path=Path(data["relative_path"]),
            filename=data["filename"],
            size_bytes=int(data["size_bytes"]),
            width=int(data["width"]),
            height=int(data["height"]),
            image_format=data["image_format"],
            modified_at=float(data["modified_at"]),
            created_at=(
                float(data["created_at"]) if data.get("created_at") is not None else None
            ),
        )


@dataclass(eq=False)
class ImageRecord:
    metadata: ImageMetadata
    phash: str | None = None
    keypoints: list[Any] | None = None
    descriptors: np.ndarray | None = None
    embedding: np.ndarray | None = None
    status: str = "ready"
    error: str | None = None

    @property
    def path(self) -> Path:
        return self.metadata.path

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ImageRecord):
            return NotImplemented
        return (
            self.metadata == other.metadata
            and self.phash == other.phash
            and self.keypoints == other.keypoints
            and _arrays_equal(self.descriptors, other.descriptors)
            and _arrays_equal(self.embedding, other.embedding)
            and self.status == other.status
            and self.error == other.error
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "phash": self.phash,
            "keypoints": _serialize_keypoints(self.keypoints),
            "descriptors": _serialize_array(self.descriptors),
            "embedding": _serialize_array(self.embedding),
            "status": self.status,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImageRecord":
        return cls(
            metadata=ImageMetadata.from_dict(data["metadata"]),
            phash=data.get("phash"),
            keypoints=_deserialize_keypoints(data.get("keypoints")),
            descriptors=_deserialize_array(data.get("descriptors")),
            embedding=_deserialize_array(data.get("embedding")),
            status=data.get("status", "ready"),
            error=data.get("error"),
        )


@dataclass
class DatabaseBuildResult:
    discovered: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ImageFeatureDatabase:
    database: dict[str, ImageRecord] = field(default_factory=dict)

    def add_record(self, record: ImageRecord) -> None:
        self.database[str(record.path)] = record

    def get_by_path(self, path: str | Path) -> ImageRecord | None:
        return self.database.get(str(Path(path).expanduser().resolve()))

    def remove_by_path(self, path: str | Path) -> bool:
        return self.database.pop(str(Path(path).expanduser().resolve()), None) is not None

    def records(self) -> list[ImageRecord]:
        return [self.database[key] for key in sorted(self.database, key=str.casefold)]

    def __len__(self) -> int:
        return len(self.database)

    def file_signatures(self) -> dict[str, tuple[int, float]]:
        return {
            str(record.path): (record.metadata.size_bytes, record.metadata.modified_at)
            for record in self.records()
        }

    def add_image_to_database(
        self,
        image_path: str | Path,
        keypoints: list[Any] | None,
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


def _arrays_equal(first: np.ndarray | None, second: np.ndarray | None) -> bool:
    if first is None or second is None:
        return first is second
    return first.shape == second.shape and np.array_equal(first, second)


def _serialize_array(array: np.ndarray | None) -> dict[str, Any] | None:
    if array is None:
        return None
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "data": base64.b64encode(array.tobytes()).decode("ascii"),
    }


def _deserialize_array(data: dict[str, Any] | None) -> np.ndarray | None:
    if data is None:
        return None
    return np.frombuffer(
        base64.b64decode(data["data"]),
        dtype=np.dtype(data["dtype"]),
    ).reshape(tuple(data["shape"]))


def _serialize_keypoints(keypoints: list[Any] | None) -> list[dict[str, Any]] | None:
    if keypoints is None:
        return None
    serialized: list[dict[str, Any]] = []
    for keypoint in keypoints:
        serialized.append(
            {
                "pt": list(keypoint.pt),
                "size": float(keypoint.size),
                "angle": float(keypoint.angle),
                "response": float(keypoint.response),
                "octave": int(keypoint.octave),
                "class_id": int(keypoint.class_id),
            }
        )
    return serialized


def _deserialize_keypoints(data: list[dict[str, Any]] | None) -> list[Any] | None:
    if data is None:
        return None
    try:
        import cv2
    except ImportError:
        return data

    return [
        cv2.KeyPoint(
            float(item["pt"][0]),
            float(item["pt"][1]),
            float(item["size"]),
            float(item["angle"]),
            float(item["response"]),
            int(item["octave"]),
            int(item["class_id"]),
        )
        for item in data
    ]
