from __future__ import annotations

from training_pipeline.dedup import (
    MinHashDeduper,
    exact_hash,
    jaccard_estimate,
    minhash_signature,
)


def _text(size: int = 60, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{index}" for index in range(size))


def test_exact_hash_ignores_case_and_punctuation() -> None:
    assert exact_hash("Привет, мир!") == exact_hash("привет мир")


def test_nfkc_normalization_equates_ligatures() -> None:
    assert exact_hash("ﬁle and text") == exact_hash("file and text")


def test_near_duplicate_detected() -> None:
    base = _text()
    words = base.split()
    words[30] = "replacement"
    modified = " ".join(words)
    first = minhash_signature(base)
    second = minhash_signature(modified)
    assert jaccard_estimate(first, second) >= 0.8
    deduper = MinHashDeduper(threshold=0.8)
    deduper.add(1, first)
    match = deduper.find_similar(second)
    assert match is not None
    assert match[0] == 1
    assert match[1] >= 0.8


def test_distinct_texts_not_detected() -> None:
    deduper = MinHashDeduper(threshold=0.8)
    deduper.add(1, minhash_signature(_text(prefix="alpha")))
    assert deduper.find_similar(minhash_signature(_text(prefix="beta"))) is None


def test_short_text_signature_is_stable() -> None:
    signature = minhash_signature("короткий текст")
    assert len(signature) == 128
    assert all(value >= 0 for value in signature)
