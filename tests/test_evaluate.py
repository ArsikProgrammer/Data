from __future__ import annotations

import json
from pathlib import Path

from training_pipeline.evaluate import contamination_report, dataset_stats


def _write_build(tmp_path: Path, texts: list[str]) -> Path:
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    with (build_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
        for index, text in enumerate(texts):
            handle.write(
                json.dumps(
                    {
                        "doc_id": index,
                        "text": text,
                        "lang": "ru",
                        "license": "CC-BY-4.0",
                        "tags": ["general"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return build_dir


def test_dataset_stats(tmp_path: Path) -> None:
    build_dir = _write_build(tmp_path, ["одно два три четыре пять шесть семь восемь"])
    stats = dataset_stats(build_dir / "train.jsonl")
    assert stats["documents"] == 1
    assert stats["estimated_tokens"] > 0
    assert stats["languages"] == {"ru": 1}


def test_contamination_detects_overlap(tmp_path: Path) -> None:
    shared = "весенний город просыпается рано кафе открывают двери музыка на площади"
    build_dir = _write_build(
        tmp_path,
        [f"Первое предложение текста. {shared}. Последнее предложение тоже есть."],
    )
    eval_path = tmp_path / "eval.txt"
    eval_path.write_text("данные для проверки. " + shared + ". конец файла.", encoding="utf-8")
    report = contamination_report(build_dir / "train.jsonl", eval_path, ngram_size=5)
    assert report["flagged_documents"] == 1
    assert report["flagged_share"] == 1.0


def test_contamination_clean_dataset(tmp_path: Path) -> None:
    build_dir = _write_build(
        tmp_path, ["совершенно другой текст про животных и растения в лесу"]
    )
    eval_path = tmp_path / "eval.txt"
    eval_path.write_text("посторонний набор слов для оценки качества модели", encoding="utf-8")
    report = contamination_report(build_dir / "train.jsonl", eval_path, ngram_size=13)
    assert report["flagged_documents"] == 0
