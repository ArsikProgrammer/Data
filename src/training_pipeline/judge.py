from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from .db import Database

RUBRIC_VERSION_DEFAULT = "v1"


@dataclass(frozen=True)
class Rubric:
    version: str
    criteria: tuple[tuple[str, str], ...]
    scale_max: int = 3


RUBRICS: dict[str, Rubric] = {
    "v1": Rubric(
        version="v1",
        criteria=(
            ("coherence", "Текст связный: логичный поток, связные предложения, без рубленых обрывков."),
            ("informativeness", "Текст информативный: факты, объяснения или рассуждения, а не вода."),
            ("cleanliness", "Текст чистый: без рекламы, спама, навигации, списков ссылок и мусора."),
            ("language_purity", "Текст в основном на одном языке, без случайных вставок другого языка."),
        ),
    ),
}


class ChatLike(Protocol):
    model: str

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 200,
    ) -> str: ...


class CacheLike(Protocol):
    def get(self, key: str) -> str | None: ...

    def set(self, key: str, response: str) -> None: ...


class DbJudgeCache:
    def __init__(self, db: Database):
        self.db = db

    def get(self, key: str) -> str | None:
        return self.db.cache_get(key)

    def set(self, key: str, response: str) -> None:
        self.db.cache_set(key, response)


_JSON_BLOCK = re.compile(r"\{.*?\}", re.S)


def build_prompt(rubric: Rubric, text: str, max_chars: int = 4000) -> str:
    criteria_lines = "\n".join(
        f"- {name}: {description}" for name, description in rubric.criteria
    )
    keys = ", ".join(f'"{name}"' for name, _ in rubric.criteria)
    return (
        f"Оцени фрагмент текста по каждому критерию целым числом "
        f"от 0 до {rubric.scale_max}.\n"
        f"{criteria_lines}\n"
        f"Ответь строго одним JSON-объектом без пояснений: {{{keys}}}.\n\n"
        f"Фрагмент:\n{text[:max_chars]}"
    )


def parse_scores(response: str | None, rubric: Rubric) -> dict[str, int] | None:
    if not response:
        return None
    for match in _JSON_BLOCK.finditer(response):
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        values: dict[str, int] = {}
        valid = True
        for name, _ in rubric.criteria:
            value = payload.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= rubric.scale_max
            ):
                valid = False
                break
            values[name] = value
        if valid:
            return values
    values = {}
    for name, _ in rubric.criteria:
        match = re.search(rf'"?{re.escape(name)}"?\s*[:=]\s*(\d)', response)
        if not match:
            return None
        value = int(match.group(1))
        if value > rubric.scale_max:
            return None
        values[name] = value
    return values


def score_from_criteria(values: dict[str, int], rubric: Rubric) -> float:
    maximum = rubric.scale_max * len(rubric.criteria)
    return sum(values.values()) / maximum if maximum else 0.0


class Judge:
    def __init__(
        self,
        client: ChatLike,
        cache: CacheLike | None = None,
        rubric_version: str = RUBRIC_VERSION_DEFAULT,
        max_chars: int = 4000,
    ):
        if rubric_version not in RUBRICS:
            raise ValueError(f"unknown rubric version: {rubric_version}")
        self.client = client
        self.cache = cache
        self.rubric = RUBRICS[rubric_version]
        self.max_chars = max_chars

    def cache_key(self, text: str) -> str:
        normalized = " ".join(text.split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        key_source = f"{self.client.model}|{self.rubric.version}|{digest}"
        return hashlib.sha256(key_source.encode("utf-8")).hexdigest()

    def evaluate(self, text: str) -> tuple[float, dict[str, int], bool] | None:
        key = self.cache_key(text)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                values = parse_scores(cached, self.rubric)
                if values is None:
                    return None
                return score_from_criteria(values, self.rubric), values, True
        response = self.client.chat(
            [
                {
                    "role": "user",
                    "content": build_prompt(self.rubric, text, self.max_chars),
                }
            ],
            temperature=0.0,
            max_tokens=120,
        )
        if self.cache is not None:
            self.cache.set(key, response)
        values = parse_scores(response, self.rubric)
        if values is None:
            return None
        return score_from_criteria(values, self.rubric), values, False


def judge_documents(
    db: Database,
    client: ChatLike,
    documents: list[dict[str, Any]],
    rubric_version: str = RUBRIC_VERSION_DEFAULT,
    max_chars: int = 4000,
    workers: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    judge = Judge(client, cache=None, rubric_version=rubric_version, max_chars=max_chars)
    cache = DbJudgeCache(db)
    judged = 0
    skipped = 0
    errors = 0
    cached_responses = 0
    scores: list[float] = []
    cache_buffer: list[tuple[str, str]] = []
    judgment_buffer: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal cache_buffer, judgment_buffer
        if cache_buffer:
            db.cache_set_many(cache_buffer)
            cache_buffer = []
        if judgment_buffer:
            db.judgment_add_many(judgment_buffer)
            judgment_buffer = []

    pending: list[tuple[dict[str, Any], str, str]] = []
    for document in documents:
        doc_id = int(document["id"])
        if db.judgment_exists(doc_id, client.model, rubric_version):
            skipped += 1
            continue
        path = document.get("path_text")
        text = Path(path).read_text(encoding="utf-8") if path else ""
        if not text.strip():
            errors += 1
            continue
        key = judge.cache_key(text)
        cached_response = cache.get(key)
        if cached_response is not None:
            values = parse_scores(cached_response, judge.rubric)
            if values is None:
                errors += 1
            else:
                judgment_buffer.append(
                    {
                        "doc_id": doc_id,
                        "lang": document.get("lang"),
                        "score": score_from_criteria(values, judge.rubric),
                        "criteria": values,
                        "model": client.model,
                        "rubric_version": rubric_version,
                    }
                )
                judged += 1
                scores.append(score_from_criteria(values, judge.rubric))
                cached_responses += 1
        else:
            pending.append((document, text, key))

    def record(document: dict[str, Any], key: str, response: str) -> None:
        nonlocal judged, errors
        cache_buffer.append((key, response))
        values = parse_scores(response, judge.rubric)
        if values is None:
            errors += 1
            return
        judgment_buffer.append(
            {
                "doc_id": int(document["id"]),
                "lang": document.get("lang"),
                "score": score_from_criteria(values, judge.rubric),
                "criteria": values,
                "model": client.model,
                "rubric_version": rubric_version,
            }
        )
        judged += 1
        scores.append(score_from_criteria(values, judge.rubric))

    if pending:
        prompt_args = [
            (
                [
                    {
                        "role": "user",
                        "content": build_prompt(judge.rubric, text, max_chars),
                    }
                ],
                0.0,
                120,
            )
            for _, text, _ in pending
        ]
        executor = ThreadPoolExecutor(max_workers=max(1, workers))
        futures = {
            executor.submit(client.chat, *args): (document, key)
            for args, (document, _, key) in zip(prompt_args, pending)
        }
        done = 0
        for future in as_completed(futures):
            document, key = futures[future]
            done += 1
            try:
                response = future.result()
            except Exception:
                errors += 1
            else:
                record(document, key, response)
            if len(judgment_buffer) >= 200 or len(cache_buffer) >= 200:
                flush()
            if progress is not None:
                progress(done, len(pending))
        executor.shutdown()

    flush()
    return {
        "documents_seen": len(documents),
        "judged": judged,
        "skipped_existing": skipped,
        "errors": errors,
        "cached_responses": cached_responses,
        "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
        "model": client.model,
        "rubric_version": rubric_version,
        "workers": workers,
    }
