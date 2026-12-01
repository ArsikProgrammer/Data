from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from training_pipeline.build import build_dataset
from training_pipeline.config import Config
from training_pipeline.db import Database
from training_pipeline.judge import (
    RUBRICS,
    Judge,
    build_prompt,
    judge_documents,
    parse_scores,
    score_from_criteria,
)

GOOD_JSON = '{"coherence": 3, "informativeness": 2, "cleanliness": 3, "language_purity": 3}'
TEXT = "Это достаточно длинный и связный текст для проверки работы судьи качества."


class FakeClient:
    model = "fake-model"

    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.calls = 0
        self._lock = threading.Lock()

    def chat(self, messages, temperature: float = 0.0, max_tokens: int = 200) -> str:
        with self._lock:
            index = min(self.calls, len(self._replies) - 1)
            self.calls += 1
            return self._replies[index]


def _add_document(db: Database, tmp_path: Path, name: str, text: str) -> int:
    path = tmp_path / f"{name}.txt"
    path.write_text(text, encoding="utf-8")
    source_id = db.source_upsert("fixture")
    doc_id = db.document_add(
        sha256=hashlib.sha256(name.encode()).hexdigest(),
        source_id=source_id,
        status="kept",
        lang="ru",
        license="CC-BY-4.0",
        quality_score=1.0,
        path_text=str(path),
        url=f"file://{name}",
    )
    assert doc_id is not None
    return doc_id


def test_build_prompt_contains_criteria() -> None:
    rubric = RUBRICS["v1"]
    prompt = build_prompt(rubric, TEXT)
    for name, _ in rubric.criteria:
        assert name in prompt
    assert TEXT in prompt


def test_parse_scores_accepts_noisy_json() -> None:
    rubric = RUBRICS["v1"]
    values = parse_scores("Вот результат: " + GOOD_JSON + " готово", rubric)
    assert values == {
        "coherence": 3,
        "informativeness": 2,
        "cleanliness": 3,
        "language_purity": 3,
    }


def test_parse_scores_falls_back_to_key_value_pairs() -> None:
    rubric = RUBRICS["v1"]
    messy = "coherence: 3, informativeness=2, cleanliness: 3, language_purity: 3"
    assert parse_scores(messy, rubric) is not None


def test_parse_scores_rejects_invalid() -> None:
    rubric = RUBRICS["v1"]
    assert parse_scores("ничего не понятно", rubric) is None
    assert parse_scores('{"coherence": 9}', rubric) is None
    assert parse_scores('{"coherence": true, "informativeness": 2, '
                        '"cleanliness": 3, "language_purity": 3}', rubric) is None


def test_score_from_criteria() -> None:
    rubric = RUBRICS["v1"]
    assert score_from_criteria(
        {"coherence": 3, "informativeness": 2, "cleanliness": 3, "language_purity": 3},
        rubric,
    ) == 11 / 12


def test_judge_uses_cache() -> None:
    client = FakeClient([GOOD_JSON])
    cache: dict[str, str] = {}

    class DictCache:
        def get(self, key: str) -> str | None:
            return cache.get(key)

        def set(self, key: str, response: str) -> None:
            cache[key] = response

    judge = Judge(client, DictCache())
    first = judge.evaluate(TEXT)
    second = judge.evaluate(TEXT)
    assert first is not None and second is not None
    assert first[2] is False
    assert second[2] is True
    assert client.calls == 1


def test_judge_documents_provenance(tmp_path: Path) -> None:
    db = Database(tmp_path / "judge.db")
    first_id = _add_document(db, tmp_path, "first", TEXT)
    second_id = _add_document(db, tmp_path, "second", TEXT + " Ещё одно предложение.")
    client = FakeClient([GOOD_JSON])
    summary = judge_documents(db, client, db.documents(status="kept"), workers=2)
    assert summary["judged"] == 2
    assert summary["errors"] == 0
    assert summary["rubric_version"] == "v1"
    assert summary["mean_score"] == round(11 / 12, 4)
    assert client.calls == 2

    scores = db.judgment_scores("ru")
    assert set(scores) == {first_id, second_id}
    assert scores[first_id]["model"] == "fake-model"

    second_run = judge_documents(db, client, db.documents(status="kept"), workers=2)
    assert second_run["judged"] == 0
    assert second_run["skipped_existing"] == 2
    assert client.calls == 2

    exported = db.judgments("ru")
    assert len(exported) == 2
    assert json.loads(exported[0]["criteria"])["coherence"] == 3


def test_judge_parallel_produces_same_results(tmp_path: Path) -> None:
    db = Database(tmp_path / "parallel.db")
    _add_document(db, tmp_path, "first", TEXT)
    _add_document(db, tmp_path, "second", TEXT + " Ещё одно предложение здесь.")
    _add_document(db, tmp_path, "third", TEXT + " И третье предложение тоже.")
    client = FakeClient([GOOD_JSON])
    summary = judge_documents(db, client, db.documents(status="kept"), workers=4)
    assert summary["judged"] == 3
    assert summary["errors"] == 0
    assert len(db.judgment_scores("ru")) == 3


def test_judge_weights_relative_to_mean(tmp_path: Path) -> None:
    db = Database(tmp_path / "build.db")
    weak_id = _add_document(db, tmp_path, "weak", TEXT)
    strong_id = _add_document(db, tmp_path, "strong", TEXT + " Другое содержимое для отличия.")
    other_id = _add_document(db, tmp_path, "other", TEXT + " Третий текст документа.")
    criteria = {"coherence": 2, "informativeness": 2, "cleanliness": 2, "language_purity": 2}
    db.judgment_add(weak_id, "ru", 0.2, criteria, "fake-model", "v1")
    db.judgment_add(strong_id, "ru", 0.9, criteria, "fake-model", "v1")
    out_dir = tmp_path / "build"
    manifest = build_dataset(db, Config(), "ru", 10_000, None, out_dir)
    assert manifest["judge_summary"]["scored_documents"] == 2
    assert manifest["judge_summary"]["coverage"] == round(2 / 3, 4)
    assert manifest["judge_summary"]["unjudged_multiplier"] == 0.55
    assert manifest["sampler"]["name"] == "weighted-a-res"
    records = [
        json.loads(line)
        for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    weights = {record["doc_id"]: record["weight"] for record in records}
    assert weights[weak_id] < weights[other_id] < weights[strong_id]
