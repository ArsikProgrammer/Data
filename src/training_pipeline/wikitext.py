from __future__ import annotations

import html
import re

from .extract import normalize_whitespace

_COMMENT = re.compile(r"<!--.*?-->", re.S)
_REF = re.compile(r"<ref[^>]*?/>|<ref[^>]*?>.*?</ref>", re.S | re.I)
_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_LINK = re.compile(r"\[\[([^\[\]]*?)\]\]")
_EXTERNAL_LINK = re.compile(r"\[(?:https?|ftp)://[^\s\]]+(?:\s+([^\]]*))?\]")
_BARE_URL = re.compile(r"https?://\S+")
_HEADING = re.compile(r"^[ \t]*=+[ \t]*(.*?)[ \t]*=+[ \t]*$", re.M)
_LIST_MARKER = re.compile(r"^[ \t]*[*#:;]+[ \t]*", re.M)
_MAGIC = re.compile(r"__[A-Z]+__")
_QUOTES = re.compile(r"'{2,5}")
_TAG = re.compile(r"<[^>]+>")

_SKIP_LINK_PREFIXES = (
    "категория:",
    "category:",
    "файл:",
    "file:",
    "image:",
    "изображение:",
    "шаблон:",
    "template:",
)


def _link_replacement(match: re.Match[str]) -> str:
    inner = match.group(1)
    target, separator, label = inner.partition("|")
    if separator:
        return label
    if target.strip().lower().startswith(_SKIP_LINK_PREFIXES):
        return ""
    return target


def wikitext_to_text(wikitext: str) -> str:
    text = _COMMENT.sub("", wikitext)
    text = _REF.sub("", text)
    text = _TABLE.sub("", text)
    for _ in range(20):
        reduced = _TEMPLATE.sub("", text)
        if reduced == text:
            break
        text = reduced
    text = _LINK.sub(_link_replacement, text)
    text = _EXTERNAL_LINK.sub(lambda match: match.group(1) or "", text)
    text = _BARE_URL.sub("", text)
    text = _MAGIC.sub("", text)
    text = _QUOTES.sub("", text)
    text = _HEADING.sub(lambda match: match.group(1), text)
    text = _LIST_MARKER.sub("", text)
    text = _TAG.sub("", text)
    text = html.unescape(text)
    return normalize_whitespace(text)
