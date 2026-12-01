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


def test_analyze_document_reports_paragraphs(identifier, repo_root: Path) -> None:
    text = (repo_root / "examples/sample_corpus/ru_article.txt").read_text(encoding="utf-8")
    analysis = identifier.analyze_document(text, allowed=["ru", "kk", "en"])
    assert analysis["lang"] == "ru"
    assert analysis["paragraph_count"] >= 2
    assert analysis["language_share"]["ru"] >= 0.6
    assert analysis["mixed"] is False


def test_analyze_document_detects_code_switching(identifier) -> None:
    kazakh_paragraph = (
        "Көктем келгенде қала өзгереді: көшелерде гүлдер ашылады, балалар алаңда ойнайды, "
        "ал үлкендер саябақта серуендейді. Мектеп оқушылары сабаққа асығады, мұғалімдер "
        "жаңа тақырыпты түсіндіреді. Біздің отбасы демалыс күндері тауға шығуды жақсы көреді."
    )
    english_paragraph = (
        "This report describes the annual conference, its sessions and the main results."
    )
    analysis = identifier.analyze_document(
        kazakh_paragraph + "\n\n" + english_paragraph, allowed=["ru", "kk", "en"]
    )
    assert analysis["lang"] == "kk"
    assert analysis["mixed"] is True
    assert "en" in analysis["language_share"]


def test_split_paragraphs_handles_blocks_and_lines() -> None:
    from training_pipeline.lid import split_paragraphs

    blocks = "Первый абзац достаточно длинный для проверки работы алгоритма деления текста.\n\n" \
             "Второй абзац тоже достаточно длинный и содержит нормальные предложения."
    assert len(split_paragraphs(blocks)) == 2
    lines = "Первая строка достаточно длинная для проверки работы алгоритма деления.\n" \
            "Вторая строка тоже достаточно длинная и содержит нормальные предложения."
    assert len(split_paragraphs(lines)) == 2
