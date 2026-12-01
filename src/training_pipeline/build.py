from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config
from .db import Database
from .quality import word_list

_DIGITS = re.compile(r"\d+")

TAG_TO_DIMENSIONS = {
    "numerals": ("numerals",),
    "dialogue": ("instruction_following", "language_stability"),
    "general": ("grammar", "knowledge"),
}


def estimate_tokens(text: str) -> int:
    return max(1, int(round(len(word_list(text)) * 1.33)))


def dimension_tags(text: str) -> list[str]:
    tags = {"general"}
    words = word_list(text)
    word_count = max(len(words), 1)
    digit_count = len(_DIGITS.findall(text))
    if digit_count / word_count >= 0.01:
        tags.add("numerals")
    if text.count("?") >= 3:
        tags.add("dialogue")
    return sorted(tags)


def profile_needs(profile: dict[str, Any] | None) -> dict[str, float]:
    if not profile:
        return {}
    threshold = float(profile.get("pass_threshold", 0.6))
    needs: dict[str, float] = {}
    for point in profile.get("trigger_points", []):
        dimension = point.get("dimension")
        if not dimension:
            continue
        need = max(0.0, threshold - float(point.get("pass_rate", 0.0)))
        needs[dimension] = max(needs.get(dimension, 0.0), need)
    return needs


SAMPLER_NAME = "weighted-a-res"
SAMPLER_VERSION = 1


def weighted_sample_order(weights: list[float], rng: random.Random) -> list[int]:
    keyed: list[tuple[float, int]] = []
    for index, weight in enumerate(weights):
        safe_weight = max(weight, 1e-9)
        key = rng.random() ** (1.0 / safe_weight)
        keyed.append((key, index))
    keyed.sort(reverse=True)
    return [index for _, index in keyed]


def _read_text(document: dict[str, Any]) -> str:
    path = document.get("path_text")
    if not path:
        return ""
    return Path(path).read_text(encoding="utf-8")


def build_dataset(
    db: Database,
    config: Config,
    lang: str,
    target_tokens: int,
    profile: dict[str, Any] | None,
    out_dir: str | Path,
) -> dict[str, Any]:
    documents = db.documents(status="kept", lang=lang)
    documents = [
        document
        for document in documents
        if (document.get("quality_score") or 0.0) >= config.build.min_quality
    ]
    if not documents:
        raise ValueError(f"no kept documents for language {lang!r}")

    texts = [_read_text(document) for document in documents]
    needs = profile_needs(profile)
    rng = random.Random(config.build.seed)
    judgment_data = db.judgment_scores(lang)
    judged_scores = [row["score"] for row in judgment_data.values()]
    unjudged_multiplier = (
        sum(judged_scores) / len(judged_scores) if judged_scores else 1.0
    )

    weights: list[float] = []
    tags_per_doc: list[list[str]] = []
    for document, text in zip(documents, texts):
        tags = dimension_tags(text)
        tags_per_doc.append(tags)
        bonus = 1.0
        for tag in tags:
            for dimension in TAG_TO_DIMENSIONS.get(tag, ()):
                bonus += needs.get(dimension, 0.0)
        judgment = judgment_data.get(int(document["id"]))
        judge_multiplier = (
            max(config.judge.weight_floor, judgment["score"])
            if judgment
            else unjudged_multiplier
        )
        weights.append(bonus * (document.get("quality_score") or 1.0) * judge_multiplier)

    estimated_tokens = 0
    chosen: list[int] = []
    for index in weighted_sample_order(weights, rng):
        if estimated_tokens >= target_tokens:
            break
        chosen.append(index)
        estimated_tokens += estimate_tokens(texts[index])

    config_hash = hashlib.sha256(
        json.dumps(config.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    input_hash = hashlib.sha256(
        "\n".join(
            sorted(documents[index]["sha256"] for index in chosen)
        ).encode("utf-8")
    ).hexdigest()[:16]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_path = out_path / "train.jsonl"
    license_counter: Counter = Counter()
    tag_counter: Counter = Counter()
    source_counter: Counter = Counter()
    with train_path.open("w", encoding="utf-8") as handle:
        for index in chosen:
            document = documents[index]
            tags = tags_per_doc[index]
            for tag in tags:
                tag_counter[tag] += 1
            license_counter[document.get("license") or "unknown"] += 1
            source_counter[str(document.get("source_id"))] += 1
            record = {
                "doc_id": document["id"],
                "text": texts[index],
                "lang": lang,
                "url": document.get("url"),
                "license": document.get("license"),
                "tags": tags,
                "quality_score": document.get("quality_score"),
                "weight": round(weights[index], 4),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    judge_summary = None
    if judgment_data:
        scored_documents = [
            document for document in documents if int(document["id"]) in judgment_data
        ]
        scored_values = [judgment_data[int(document["id"])]["score"] for document in scored_documents]
        judge_summary = {
            "scored_documents": len(scored_documents),
            "coverage": round(len(scored_documents) / len(documents), 4),
            "mean_score": round(sum(scored_values) / len(scored_values), 4),
            "unjudged_multiplier": round(unjudged_multiplier, 4),
            "models": sorted(
                {
                    row["model"]
                    for row in judgment_data.values()
                    if row.get("model")
                }
            ),
            "rubric_versions": sorted(
                {
                    row["rubric_version"]
                    for row in judgment_data.values()
                    if row.get("rubric_version")
                }
            ),
        }

    manifest: dict[str, Any] = {
        "format_version": 1,
        "lang": lang,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target_tokens": target_tokens,
        "estimated_tokens": estimated_tokens,
        "documents": len(chosen),
        "seed": config.build.seed,
        "profile_id": (profile or {}).get("id"),
        "profile_summary": {
            "overall_pass_rate": (profile or {}).get("overall_pass_rate"),
            "trigger_points": (profile or {}).get("trigger_points", []),
        }
        if profile
        else None,
        "judge_summary": judge_summary,
        "sampler": {"name": SAMPLER_NAME, "version": SAMPLER_VERSION},
        "config_hash": config_hash,
        "input_hash": input_hash,
        "needs": needs,
        "license_summary": dict(license_counter),
        "tag_summary": dict(tag_counter),
        "source_summary": dict(source_counter),
        "file": "train.jsonl",
    }
    build_id = db.build_create(
        lang=lang,
        target_tokens=target_tokens,
        profile_id=manifest["profile_id"],
        manifest=manifest,
    )
    manifest["build_id"] = build_id
    for index in chosen:
        db.build_item_add(build_id, documents[index]["id"], weights[index])
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    db.build_finalize(build_id, manifest)
    return manifest
