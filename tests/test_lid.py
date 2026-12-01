from __future__ import annotations

from pathlib import Path


def test_identifies_russian(identifier, repo_root: Path) -> None:
    text = (repo_root / "examples/sample_corpus/ru_article.txt").read_text(encoding="utf-8")
    lang, scores = identifier.identify(text, allowed=["ru", "kk", "en"])
    assert lang == "ru"
    assert scores["ru"] > scores["kk"]


def test_identifies_kazakh(identifier, repo_root: Path) -> None:
    text = (repo_root / "examples/sample_corpus/kk_article.txt").read_text(encoding="utf-8")
    lang, scores = identifier.identify(text, allowed=["ru", "kk", "en"])
    assert lang == "kk"
    assert scores["kk"] > scores["ru"]


def test_identifies_english(identifier, repo_root: Path) -> None:
    text = (repo_root / "examples/sample_corpus/en_article.txt").read_text(encoding="utf-8")
    lang, _ = identifier.identify(text, allowed=["ru", "kk", "en"])
    assert lang == "en"


def test_english_text_is_not_kazakh(identifier, repo_root: Path) -> None:
    text = (repo_root / "examples/sample_corpus/kk_mixed_en.txt").read_text(encoding="utf-8")
    lang, _ = identifier.identify(text, allowed=["kk"])
    assert lang != "kk"


def test_empty_text_is_undefined(identifier) -> None:
    lang, _ = identifier.identify("   ", allowed=["ru", "kk", "en"])
    assert lang == "und"
