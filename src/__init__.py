# image_tool/src/__init__.py

from __future__ import annotations

import logging
from pathlib import Path


logger = logging.getLogger("image_tool")
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setLevel(logging.DEBUG)
    _formatter = logging.Formatter("%(levelname)s %(name)s %(message)s")
    _handler.setFormatter(_formatter)
    logger.addHandler(_handler)


def configure_logging(*, log_file: str | Path | None = None) -> None:
    """Optionally add a FileHandler to the ``image_tool`` logger.

    Args:
        log_file: Path to a log file. When ``None``, only the default
            stream handler is used.
    """
    if log_file is None:
        return

    path = Path(log_file).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
