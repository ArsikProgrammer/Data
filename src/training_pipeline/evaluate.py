from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .build import estimate_tokens
from .dedup import normalize_words


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[index : index + n]) for index in range(len(words) - n + 1)}


def dataset_stats(train_path: str | Path) -> dict[str, Any]:
    documents = 0
    estimated_tokens = 0
    languages: Counter = Counter()
    licenses: Counter = Counter()
    tags: Counter = Counter()
    with Path(train_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            documents += 1
            estimated_tokens += estimate_tokens(record.get("text", ""))
            languages[record.get("lang") or "unknown"] += 1
            licenses[record.get("license") or "unknown"] += 1
            for tag in record.get("tags", []):
                tags[tag] += 1
    return {
        "documents": documents,
        "estimated_tokens": estimated_tokens,
        "languages": dict(languages),
        "licenses": dict(licenses),
        "tags": dict(tags),
    }


def contamination_report(
    train_path: str | Path, eval_path: str | Path, ngram_size: int = 13
) -> dict[str, Any]:
    eval_words = normalize_words(Path(eval_path).read_text(encoding="utf-8"))
    eval_grams = _ngrams(eval_words, ngram_size)
    total = 0
    flagged = 0
    examples: list[dict[str, Any]] = []
    with Path(train_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            total += 1
            grams = _ngrams(normalize_words(record.get("text", "")), ngram_size)
            overlap = grams & eval_grams
            if overlap:
                flagged += 1
                if len(examples) < 5:
                    examples.append(
                        {
                            "doc_id": record.get("doc_id"),
                            "overlap_ngrams": len(overlap),
                        }
                    )
    return {
        "train_documents": total,
        "flagged_documents": flagged,
        "flagged_share": round(flagged / total, 4) if total else 0.0,
        "eval_ngram_size": ngram_size,
        "eval_ngrams": len(eval_grams),
        "examples": examples,
    }
