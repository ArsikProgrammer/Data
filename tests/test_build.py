from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from training_pipeline.build import build_dataset, dimension_tags, estimate_tokens, weighted_sample_order
from training_pipeline.config import Config
from training_pipeline.db import Database

NUMERAL_TEXT = (
    "В 2020 году в школе училось 350 учеников, а в 2021 году их стало 412. "
    "Каждый день 15 учителей проводили по 6 уроков, и в сумме это давало 90 занятий. "
    "На олимпиаде 27 школьников решили 120 задач за 180 минут, что стало рекордом."
)
GENERAL_TEXT = (
    "Весной город просыпается рано: дворники подметают улицы, кафе открывают двери, "
    "а на площади играет музыка. Школьники спешат на занятия, взрослые едут на работу. "
    "В парке цветут яблони, дети пускают кораблики по ручьям, а вечером все гуляют."
)


def _add_document(db: Database, tmp_path: Path, text: str, name: str) -> int:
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


def test_dimension_tags() -> None:
    assert "numerals" in dimension_tags(NUMERAL_TEXT)
    assert dimension_tags(GENERAL_TEXT) == ["general"]


def test_estimate_tokens_positive() -> None:
    assert estimate_tokens("одно два три четыре пять") > 0


def test_build_weights_target_weak_dimension(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    numeral_id = _add_document(db, tmp_path, NUMERAL_TEXT, "numerals")
    general_id = _add_document(db, tmp_path, GENERAL_TEXT, "general")
    profile = {
        "pass_threshold": 0.6,
        "trigger_points": [{"dimension": "numerals", "pass_rate": 0.1}],
    }
    out_dir = tmp_path / "build"
    manifest = build_dataset(db, Config(), "ru", 10_000, profile, out_dir)
    assert manifest["documents"] == 2
    assert manifest["needs"] == {"numerals": 0.5}
    records = [
        json.loads(line)
        for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    weights = {record["doc_id"]: record["weight"] for record in records}
    assert weights[numeral_id] > weights[general_id]
    assert manifest["build_id"] > 0


def test_build_without_documents_raises(tmp_path: Path) -> None:
    db = Database(tmp_path / "empty.db")
    try:
        build_dataset(db, Config(), "ru", 1000, None, tmp_path / "out")
    except ValueError as error:
        assert "no kept documents" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_weighted_sample_order_is_full_permutation() -> None:
    order = weighted_sample_order([1.0, 2.0, 0.5, 3.0], random.Random(7))
    assert sorted(order) == [0, 1, 2, 3]


def test_build_sampling_deterministic_and_versioned(tmp_path: Path) -> None:
    db = Database(tmp_path / "det.db")
    for index in range(4):
        _add_document(
            db,
            tmp_path,
            GENERAL_TEXT + f" Ещё одно предложение номер {index} для объёма.",
            f"doc{index}",
        )
    first = build_dataset(db, Config(), "ru", 10_000, None, tmp_path / "build1")
    second = build_dataset(db, Config(), "ru", 10_000, None, tmp_path / "build2")
    ids1 = [
        json.loads(line)["doc_id"]
        for line in (tmp_path / "build1" / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids2 = [
        json.loads(line)["doc_id"]
        for line in (tmp_path / "build2" / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert ids1 == ids2
    assert first["sampler"] == {"name": "weighted-a-res", "version": 1}
    assert second["sampler"] == first["sampler"]
    assert first["config_hash"] == second["config_hash"]
    assert len(first["config_hash"]) == 16
    assert first["input_hash"] == second["input_hash"]
    assert len(first["input_hash"]) == 16
