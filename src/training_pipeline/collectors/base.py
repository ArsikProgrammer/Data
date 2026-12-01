from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol


@dataclass
class RawDoc:
    content: bytes
    url: str | None = None
    filename: str | None = None
    content_type: str | None = None
    license_default: str | None = None


class Connector(Protocol):
    name: str

    def documents(self) -> Iterator[RawDoc]: ...
