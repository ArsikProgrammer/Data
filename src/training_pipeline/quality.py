from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any

from .config import QualityConfig

_WORD = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
_SENTENCE_SPLIT = re.compile(r"[.!?…]+")
_TERMINAL = re.compile(r"[.!?…\"»)]$")
_BULLET = re.compile(r"^\s*(?:[-*•–—]|\d+[.)])\s+")


@dataclass
class RuleResult:
    name: str
    passed: bool
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def word_list(text: str) -> list[str]:
    return _WORD.findall(text)


def text_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def sentence_list(text: str) -> list[str]:
    return [chunk for chunk in _SENTENCE_SPLIT.split(text) if chunk.strip()]


def run_quality_rules(text: str, config: QualityConfig) -> list[RuleResult]:
    results: list[RuleResult] = []
    words = word_list(text)
    lines = text_lines(text)
    sentences = sentence_list(text)
    word_count = len(words)

    def check(name: str, passed: bool, detail: str = "") -> None:
        results.append(RuleResult(name=name, passed=bool(passed), detail=detail))

    check(
        "gopher_word_count",
        config.min_words <= word_count <= config.max_words,
        str(word_count),
    )
    mean_word_length = (
        sum(len(word) for word in words) / word_count if word_count else 0.0
    )
    check(
        "gopher_mean_word_length",
        config.min_mean_word_len <= mean_word_length <= config.max_mean_word_len,
        f"{mean_word_length:.2f}",
    )
    symbol_ratio = (text.count("#") + text.count("...")) / max(word_count, 1)
    check(
        "gopher_symbol_word_ratio",
        symbol_ratio <= config.max_symbol_word_ratio,
        f"{symbol_ratio:.3f}",
    )
    bullet_ratio = (
        sum(1 for line in lines if _BULLET.match(line)) / len(lines) if lines else 1.0
    )
    check(
        "gopher_bullet_line_ratio",
        bullet_ratio <= config.max_bullet_line_ratio,
        f"{bullet_ratio:.2f}",
    )
    ellipsis_ratio = (
        sum(1 for line in lines if line.endswith("...")) / len(lines) if lines else 0.0
    )
    check(
        "gopher_ellipsis_line_ratio",
        ellipsis_ratio <= config.max_ellipsis_line_ratio,
        f"{ellipsis_ratio:.2f}",
    )
    alpha_ratio = (
        sum(1 for line in lines if _WORD.search(line)) / len(lines) if lines else 0.0
    )
    check(
        "gopher_alpha_line_ratio",
        alpha_ratio >= config.min_alpha_line_ratio,
        f"{alpha_ratio:.2f}",
    )
    terminal_ratio = (
        sum(1 for line in lines if _TERMINAL.search(line)) / len(lines) if lines else 0.0
    )
    check(
        "c4_terminal_punctuation",
        terminal_ratio >= config.min_terminal_punctuation_ratio,
        f"{terminal_ratio:.2f}",
    )
    check(
        "c4_sentence_count",
        len(sentences) >= config.min_sentences,
        str(len(sentences)),
    )
    check("lorem_ipsum", "lorem ipsum" not in text.lower())
    brace_ratio = (text.count("{") + text.count("}")) / max(word_count, 1)
    check(
        "c4_brace_ratio",
        brace_ratio <= config.max_brace_ratio,
        f"{brace_ratio:.3f}",
    )
    unique_line_ratio = len(set(lines)) / len(lines) if lines else 0.0
    check(
        "unique_line_ratio",
        unique_line_ratio >= config.min_unique_line_ratio,
        f"{unique_line_ratio:.2f}",
    )
    return results


def quality_score(results: list[RuleResult]) -> float:
    if not results:
        return 0.0
    return sum(1 for result in results if result.passed) / len(results)
