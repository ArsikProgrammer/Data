from __future__ import annotations

import bz2
import gzip
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Iterator

from ..wikitext import wikitext_to_text
from .base import RawDoc


def _open_stream(path: Path):
    suffixes = "".join(path.suffixes).lower()
    if ".bz2" in suffixes:
        return bz2.open(path, "rb")
    if ".gz" in suffixes:
        return gzip.open(path, "rb")
    return path.open("rb")


class DumpCollector:
    def __init__(
        self,
        path: str | Path,
        site: str = "wikipedia",
        license_default: str | None = None,
        max_pages: int | None = None,
        on_error: Callable[[str, str], None] | None = None,
    ):
        self.path = Path(path)
        self.site = site
        self.license_default = license_default
        self.max_pages = max_pages
        self.on_error = on_error
        self.name = f"dump:{self.path.name}"

    def documents(self) -> Iterator[RawDoc]:
        stream = _open_stream(self.path)
        pages = 0
        try:
            for _, element in ET.iterparse(stream, events=("end",)):
                if not element.tag.endswith("page"):
                    continue
                title = (element.findtext("title") or "").strip()
                namespace = (element.findtext("ns") or "").strip()
                is_redirect = element.find("redirect") is not None
                revisions = element.findall("revision")
                text_node = revisions[-1].find("text") if revisions else None
                raw_text = text_node.text if text_node is not None else None
                element.clear()
                if namespace != "0" or is_redirect or not title or not raw_text:
                    continue
                text = wikitext_to_text(raw_text)
                if not text.strip():
                    continue
                pages += 1
                yield RawDoc(
                    content=text.encode("utf-8"),
                    url=f"{self.site}:{title}",
                    filename=title,
                    content_type="text/plain",
                    license_default=self.license_default,
                )
                if self.max_pages is not None and pages >= self.max_pages:
                    return
        except Exception as error:
            if self.on_error:
                self.on_error(str(self.path), f"dump: {error}")
            return
        finally:
            stream.close()
