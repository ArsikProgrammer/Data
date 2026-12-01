from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_KEEP = re.compile(r"[^\W_]+", re.UNICODE)
_PARAGRAPH = re.compile(r"\n\s*\n+")


def split_paragraphs(text: str, min_chars: int = 60) -> list[str]:
    blocks = [block.strip() for block in _PARAGRAPH.split(text)]
    blocks = [block for block in blocks if len(block) >= min_chars]
    if len(blocks) < 2:
        blocks = [line.strip() for line in text.splitlines() if len(line.strip()) >= min_chars]
    return blocks

SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "cyrillic": ((0x0400, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)),
    "latin": ((0x0041, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF)),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)),
    "devanagari": ((0x0900, 0x097F),),
    "han": ((0x4E00, 0x9FFF), (0x3400, 0x4DBF)),
}


def char_script(char: str) -> str | None:
    code = ord(char)
    for script, ranges in SCRIPT_RANGES.items():
        for low, high in ranges:
            if low <= code <= high:
                return script
    return None


def script_ratio(text: str, script: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    matching = sum(1 for ch in letters if char_script(ch) == script)
    return matching / len(letters)


def _normalize(text: str) -> str:
    tokens = _KEEP.findall(text.lower())
    return " " + " ".join(tokens) + " " if tokens else ""


def _char_ngrams(text: str, n: int) -> Counter:
    counts: Counter = Counter()
    for index in range(max(0, len(text) - n + 1)):
        counts[text[index : index + n]] += 1
    return counts


def _l2_norm(vector: dict[str, float]) -> float:
    return math.sqrt(sum(value * value for value in vector.values()))


class CharNgramIdentifier:
    def __init__(self, profiles: dict[str, dict[str, float]], n: int = 3):
        self.n = n
        self.profiles = {
            lang: _unit(vector) for lang, vector in profiles.items() if vector
        }

    @classmethod
    def train(
        cls,
        corpus: dict[str, list[str]],
        n: int = 3,
        top_k: int = 400,
    ) -> "CharNgramIdentifier":
        profiles: dict[str, dict[str, float]] = {}
        for lang, texts in corpus.items():
            total: Counter = Counter()
            for text in texts:
                total.update(_char_ngrams(_normalize(text), n))
            if not total:
                continue
            profiles[lang] = {gram: float(count) for gram, count in total.most_common(top_k)}
        return cls(profiles, n=n)

    def score(self, text: str) -> dict[str, float]:
        observed = _char_ngrams(_normalize(text), self.n)
        if not observed:
            return {lang: 0.0 for lang in self.profiles}
        observed_unit = _unit({gram: float(count) for gram, count in observed.items()})
        scores: dict[str, float] = {}
        for lang, profile in self.profiles.items():
            dot = sum(
                weight * profile[gram]
                for gram, weight in observed_unit.items()
                if gram in profile
            )
            scores[lang] = dot
        return scores

    def identify(
        self, text: str, allowed: list[str] | None = None, min_score: float = 0.15
    ) -> tuple[str, dict[str, float]]:
        scores = self.score(text)
        if allowed is not None:
            scores = {lang: score for lang, score in scores.items() if lang in allowed}
        if not scores:
            return "und", {}
        best_lang = max(scores, key=scores.get)
        if scores[best_lang] < min_score:
            return "und", scores
        return best_lang, scores

    def analyze_document(
        self,
        text: str,
        allowed: list[str] | None = None,
        min_score: float = 0.15,
        min_paragraph_chars: int = 60,
    ) -> dict[str, object]:
        lang, scores = self.identify(text, allowed, min_score)
        paragraphs = split_paragraphs(text, min_paragraph_chars)
        total_chars = sum(len(paragraph) for paragraph in paragraphs)
        language_chars: dict[str, int] = {}
        paragraph_langs: dict[str, int] = {}
        for paragraph in paragraphs:
            paragraph_lang, _ = self.identify(paragraph, allowed, min_score)
            if paragraph_lang == "und":
                continue
            paragraph_langs[paragraph_lang] = paragraph_langs.get(paragraph_lang, 0) + 1
            language_chars[paragraph_lang] = (
                language_chars.get(paragraph_lang, 0) + len(paragraph)
            )
        share = (
            {
                paragraph_lang: round(chars / total_chars, 4)
                for paragraph_lang, chars in language_chars.items()
            }
            if total_chars
            else {}
        )
        if lang == "und" and share:
            best = max(share, key=share.get)
            if share[best] >= 0.6:
                lang = best
        mixed = bool(share) and max(share.values()) < 0.8
        return {
            "lang": lang,
            "scores": scores,
            "paragraph_count": len(paragraphs),
            "paragraph_langs": paragraph_langs,
            "language_share": share,
            "mixed": mixed,
        }


def _unit(vector: dict[str, float]) -> dict[str, float]:
    norm = _l2_norm(vector)
    if norm == 0:
        return {key: 0.0 for key in vector}
    return {key: value / norm for key, value in vector.items()}


def load_identifier(seed_dir: str | Path) -> CharNgramIdentifier:
    directory = Path(seed_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"seed directory not found: {directory}")
    corpus: dict[str, list[str]] = {}
    for path in sorted(directory.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        if text.strip():
            corpus.setdefault(path.stem, []).append(text)
    if not corpus:
        raise FileNotFoundError(f"no seed .txt files in {directory}")
    return CharNgramIdentifier.train(corpus)
