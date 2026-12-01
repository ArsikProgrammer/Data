from __future__ import annotations

from training_pipeline.config import QualityConfig
from training_pipeline.quality import quality_score, run_quality_rules

GOOD_TEXT = (
    "Это первый абзац с простыми предложениями о погоде и природе. "
    "На улице светит солнце, а дети играют во дворе. "
    "Мы любим гулять вечером и слушать тишину.\n"
    "Второй абзац рассказывает о книгах и учёбе. "
    "Учитель объясняет правила, ученики записывают примеры. "
    "В библиотеке всегда тихо и спокойно.\n"
    "Третий абзац говорит о путешествиях. "
    "Летом мы едем к морю, зимой катаемся на лыжах. "
    "Каждая поездка оставляет хорошие воспоминания."
)


def test_good_text_passes_all_rules() -> None:
    results = run_quality_rules(GOOD_TEXT, QualityConfig())
    failed = [result for result in results if not result.passed]
    assert failed == []
    assert quality_score(results) == 1.0


def test_junk_text_fails() -> None:
    junk = "lorem ipsum dolor sit amet. buy now! click here... best price. #deal #sale."
    results = run_quality_rules(junk, QualityConfig())
    names = {result.name for result in results if not result.passed}
    assert "gopher_word_count" in names
    assert "lorem_ipsum" in names
    assert quality_score(results) < 1.0


def test_repeated_lines_fail_uniqueness() -> None:
    repeated = "\n".join(["Одна и та же строка повторяется снова и снова."] * 10)
    results = run_quality_rules(repeated, QualityConfig())
    by_name = {result.name: result for result in results}
    assert not by_name["unique_line_ratio"].passed


def test_caps_rule_detects_shouting() -> None:
    shouting = GOOD_TEXT + " " + " ".join(["СРОЧНО"] * 40)
    results = run_quality_rules(shouting, QualityConfig())
    by_name = {result.name: result for result in results}
    assert not by_name["gopher_caps_word_ratio"].passed


def test_compression_rule_detects_repetition() -> None:
    repeated = "Одна и та же фраза повторяется снова и снова, и так далее по кругу. " * 30
    results = run_quality_rules(repeated, QualityConfig())
    by_name = {result.name: result for result in results}
    assert not by_name["repetition_compression"].passed


def test_stopword_rule_applies_by_language() -> None:
    gibberish = " ".join(f"слово{index}" for index in range(120))
    results = run_quality_rules(gibberish, QualityConfig(), lang="ru")
    by_name = {result.name: result for result in results}
    assert not by_name["stopword_ratio"].passed
    short_results = run_quality_rules(GOOD_TEXT, QualityConfig(), lang="ru")
    short_by_name = {result.name: result for result in short_results}
    assert short_by_name["stopword_ratio"].detail == "not_applicable"
