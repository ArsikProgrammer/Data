from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .base import RawDoc

SUFFIXES = {".txt", ".md", ".html", ".htm"}


class LocalDirectoryConnector:
    def __init__(
        self, directory: str | Path, name: str = "local", license_default: str | None = None
    ):
        self.directory = Path(directory)
        self.name = name
        self.license_default = license_default

    def documents(self) -> Iterator[RawDoc]:
        for path in sorted(self.directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUFFIXES:
                yield RawDoc(
                    content=path.read_bytes(),
                    filename=str(path),
                    content_type="text/html"
                    if path.suffix.lower() in {".html", ".htm"}
                    else "text/plain",
                    license_default=self.license_default,
                )
