from __future__ import annotations

import re
from html.parser import HTMLParser

try:
    import trafilatura  # type: ignore
except Exception:
    trafilatura = None


class _HTMLTextExtractor(HTMLParser):
    SKIP_TAGS = {
        "script",
        "style",
        "head",
        "nav",
        "footer",
        "aside",
        "noscript",
        "form",
        "svg",
        "iframe",
        "template",
    }
    BREAK_TAGS = {
        "p",
        "div",
        "article",
        "section",
        "header",
        "main",
        "li",
        "ul",
        "ol",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "br",
        "tr",
        "td",
        "th",
        "blockquote",
        "pre",
        "table",
        "hr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
        elif tag in self.BREAK_TAGS and not self._skip_depth:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.BREAK_TAGS and not self._skip_depth:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        return "".join(self._parts)


def decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def normalize_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t\f\v\u00a0]+", " ", line).strip() for line in text.splitlines()]
    result: list[str] = []
    blank_run = 0
    for line in lines:
        if line:
            result.append(line)
            blank_run = 0
        else:
            blank_run += 1
            if blank_run <= 1:
                result.append("")
    return "\n".join(result).strip()


def html_to_text(html: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(html)
    parser.close()
    return normalize_whitespace(parser.text())


def looks_like_html(raw: bytes, filename: str = "") -> bool:
    lowered = filename.lower()
    if lowered.endswith((".html", ".htm", ".xhtml")):
        return True
    head = raw[:4096].lower()
    return b"<html" in head or b"<!doctype html" in head


def extract_text(raw: bytes, filename: str = "") -> str:
    if looks_like_html(raw, filename):
        html = decode_bytes(raw)
        if trafilatura is not None:
            try:
                extracted = trafilatura.extract(
                    html,
                    include_comments=False,
                    include_tables=True,
                    favor_precision=True,
                )
                if extracted and extracted.strip():
                    return normalize_whitespace(extracted)
            except Exception:
                pass
        return html_to_text(html)
    return normalize_whitespace(decode_bytes(raw))
