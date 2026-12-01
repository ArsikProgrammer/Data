from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    license_default TEXT,
    kind TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE,
    source_id INTEGER,
    url TEXT,
    filename TEXT,
    path_raw TEXT,
    path_text TEXT,
    content_type TEXT,
    lang TEXT,
    license TEXT,
    license_evidence TEXT,
    words INTEGER,
    chars INTEGER,
    quality_score REAL,
    status TEXT NOT NULL,
    scores TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL,
    stage TEXT NOT NULL,
    rule TEXT,
    passed INTEGER,
    value REAL,
    detail TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS probe_runs (
    id INTEGER PRIMARY KEY,
    model TEXT,
    endpoint TEXT,
    lang TEXT,
    items INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS probe_results (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    probe_id TEXT NOT NULL,
    dimension TEXT NOT NULL,
    prompt TEXT,
    response TEXT,
    passed INTEGER,
    detail TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY,
    run_id INTEGER,
    lang TEXT,
    data TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS builds (
    id INTEGER PRIMARY KEY,
    lang TEXT,
    target_tokens INTEGER,
    profile_id INTEGER,
    manifest TEXT,
    status TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS build_items (
    id INTEGER PRIMARY KEY,
    build_id INTEGER NOT NULL,
    doc_id INTEGER NOT NULL,
    weight REAL
);
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY,
    response TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS judgments (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL,
    lang TEXT,
    score REAL NOT NULL,
    criteria TEXT,
    model TEXT,
    rubric_version TEXT,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_judgments_unique
    ON judgments(doc_id, model, rubric_version);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def source_upsert(self, name: str, license_default: str | None = None, kind: str | None = None) -> int:
        row = self.conn.execute("SELECT id FROM sources WHERE name = ?", (name,)).fetchone()
        if row:
            return int(row["id"])
        cur = self.conn.execute(
            "INSERT INTO sources (name, license_default, kind, created_at) VALUES (?, ?, ?, ?)",
            (name, license_default, kind, _now()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def document_add(
        self,
        *,
        sha256: str,
        source_id: int,
        status: str,
        url: str | None = None,
        filename: str | None = None,
        path_raw: str | None = None,
        path_text: str | None = None,
        content_type: str | None = None,
        lang: str | None = None,
        license: str | None = None,
        license_evidence: str | None = None,
        words: int | None = None,
        chars: int | None = None,
        quality_score: float | None = None,
        scores: dict[str, Any] | None = None,
    ) -> int | None:
        try:
            cur = self.conn.execute(
                """INSERT INTO documents
                (sha256, source_id, url, filename, path_raw, path_text, content_type, lang,
                 license, license_evidence, words, chars, quality_score, status, scores,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    sha256,
                    source_id,
                    url,
                    filename,
                    path_raw,
                    path_text,
                    content_type,
                    lang,
                    license,
                    license_evidence,
                    words,
                    chars,
                    quality_score,
                    status,
                    json.dumps(scores, ensure_ascii=False) if scores is not None else None,
                    _now(),
                    _now(),
                ),
            )
        except sqlite3.IntegrityError:
            return None
        self.conn.commit()
        return int(cur.lastrowid)

    def document_get(self, doc_id: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def document_update(self, doc_id: int, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = _now()
        columns = ", ".join(f"{key} = ?" for key in fields)
        self.conn.execute(
            f"UPDATE documents SET {columns} WHERE id = ?", (*fields.values(), doc_id)
        )
        self.conn.commit()

    def documents(
        self, status: str | None = None, lang: str | None = None
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM documents"
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if lang is not None:
            clauses.append("lang = ?")
            params.append(lang)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        return [dict(row) for row in self.conn.execute(query, params)]

    def event_add(
        self,
        doc_id: int,
        stage: str,
        rule: str | None = None,
        passed: bool | None = None,
        value: float | None = None,
        detail: str | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO events (doc_id, stage, rule, passed, value, detail, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                doc_id,
                stage,
                rule,
                None if passed is None else int(passed),
                value,
                detail,
                _now(),
            ),
        )
        self.conn.commit()

    def probe_run_start(self, model: str | None, endpoint: str | None, lang: str, items: int) -> int:
        cur = self.conn.execute(
            "INSERT INTO probe_runs (model, endpoint, lang, items, created_at) VALUES (?, ?, ?, ?, ?)",
            (model, endpoint, lang, items, _now()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def probe_result_add(
        self,
        run_id: int,
        probe_id: str,
        dimension: str,
        prompt: str,
        response: str,
        passed: bool,
        detail: str,
    ) -> None:
        self.conn.execute(
            """INSERT INTO probe_results
            (run_id, probe_id, dimension, prompt, response, passed, detail, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, probe_id, dimension, prompt, response, int(passed), detail, _now()),
        )
        self.conn.commit()

    def profile_save(self, run_id: int | None, lang: str, payload: dict[str, Any]) -> int:
        cur = self.conn.execute(
            "INSERT INTO profiles (run_id, lang, data, created_at) VALUES (?, ?, ?, ?)",
            (run_id, lang, json.dumps(payload, ensure_ascii=False), _now()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def profile_get(self, profile_id: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
        if not row:
            return None
        payload = json.loads(row["data"])
        payload["id"] = int(row["id"])
        payload["lang"] = row["lang"]
        return payload

    def profile_latest(self, lang: str | None = None) -> dict[str, Any] | None:
        if lang is None:
            row = self.conn.execute("SELECT id FROM profiles ORDER BY id DESC LIMIT 1").fetchone()
        else:
            row = self.conn.execute(
                "SELECT id FROM profiles WHERE lang = ? ORDER BY id DESC LIMIT 1", (lang,)
            ).fetchone()
        return self.profile_get(int(row["id"])) if row else None

    def build_create(
        self, lang: str, target_tokens: int, profile_id: int | None, manifest: dict[str, Any]
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO builds (lang, target_tokens, profile_id, manifest, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                lang,
                target_tokens,
                profile_id,
                json.dumps(manifest, ensure_ascii=False),
                "writing",
                _now(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def build_finalize(self, build_id: int, manifest: dict[str, Any]) -> None:
        self.conn.execute(
            "UPDATE builds SET manifest = ?, status = ? WHERE id = ?",
            (json.dumps(manifest, ensure_ascii=False), "complete", build_id),
        )
        self.conn.commit()

    def build_item_add(self, build_id: int, doc_id: int, weight: float) -> None:
        self.conn.execute(
            "INSERT INTO build_items (build_id, doc_id, weight) VALUES (?, ?, ?)",
            (build_id, doc_id, weight),
        )
        self.conn.commit()

    def build_get(self, build_id: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM builds WHERE id = ?", (build_id,)).fetchone()
        return dict(row) if row else None

    def cache_get(self, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT response FROM llm_cache WHERE key = ?", (key,)
        ).fetchone()
        return row["response"] if row else None

    def cache_set(self, key: str, response: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO llm_cache (key, response, created_at) VALUES (?, ?, ?)",
            (key, response, _now()),
        )
        self.conn.commit()

    def cache_set_many(self, items: list[tuple[str, str]]) -> None:
        if not items:
            return
        self.conn.executemany(
            "INSERT OR REPLACE INTO llm_cache (key, response, created_at) VALUES (?, ?, ?)",
            [(key, response, _now()) for key, response in items],
        )
        self.conn.commit()

    def judgment_add(
        self,
        doc_id: int,
        lang: str | None,
        score: float,
        criteria: dict[str, int],
        model: str | None,
        rubric_version: str,
    ) -> bool:
        try:
            self.conn.execute(
                """INSERT INTO judgments
                (doc_id, lang, score, criteria, model, rubric_version, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    doc_id,
                    lang,
                    score,
                    json.dumps(criteria, ensure_ascii=False),
                    model,
                    rubric_version,
                    _now(),
                ),
            )
        except sqlite3.IntegrityError:
            return False
        self.conn.commit()
        return True

    def judgment_add_many(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        before = self.conn.total_changes
        self.conn.executemany(
            """INSERT OR IGNORE INTO judgments
            (doc_id, lang, score, criteria, model, rubric_version, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    row["doc_id"],
                    row.get("lang"),
                    row["score"],
                    json.dumps(row["criteria"], ensure_ascii=False),
                    row.get("model"),
                    row["rubric_version"],
                    _now(),
                )
                for row in rows
            ],
        )
        self.conn.commit()
        return self.conn.total_changes - before

    def judgment_exists(self, doc_id: int, model: str | None, rubric_version: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM judgments WHERE doc_id = ? AND model = ? AND rubric_version = ? LIMIT 1",
            (doc_id, model, rubric_version),
        ).fetchone()
        return row is not None

    def judgment_scores(self, lang: str | None = None) -> dict[int, dict[str, Any]]:
        query = """SELECT j.doc_id, j.score, j.model, j.rubric_version
        FROM judgments j
        JOIN (SELECT doc_id, MAX(id) AS max_id FROM judgments GROUP BY doc_id) latest
        ON j.id = latest.max_id"""
        params: list[Any] = []
        if lang is not None:
            query += " WHERE j.lang = ?"
            params.append(lang)
        result: dict[int, dict[str, Any]] = {}
        for row in self.conn.execute(query, params):
            result[int(row["doc_id"])] = {
                "score": float(row["score"]),
                "model": row["model"],
                "rubric_version": row["rubric_version"],
            }
        return result

    def judgments(self, lang: str | None = None) -> list[dict[str, Any]]:
        query = """SELECT j.doc_id, d.sha256, j.lang, j.score, j.criteria,
        j.model, j.rubric_version, j.created_at
        FROM judgments j JOIN documents d ON d.id = j.doc_id"""
        params: list[Any] = []
        if lang is not None:
            query += " WHERE j.lang = ?"
            params.append(lang)
        query += " ORDER BY j.id"
        return [dict(row) for row in self.conn.execute(query, params)]

    def stats(self) -> dict[str, Any]:
        by_status = {
            row["status"]: int(row["n"])
            for row in self.conn.execute(
                "SELECT status, COUNT(*) AS n FROM documents GROUP BY status"
            )
        }
        by_lang = {
            row["lang"] or "unknown": int(row["n"])
            for row in self.conn.execute(
                "SELECT lang, COUNT(*) AS n FROM documents GROUP BY lang"
            )
        }
        license_rows = self.conn.execute(
            "SELECT COALESCE(license, 'unknown') AS license, COUNT(*) AS n "
            "FROM documents WHERE status = 'kept' GROUP BY license"
        )
        avg_quality = self.conn.execute(
            "SELECT AVG(quality_score) AS q FROM documents WHERE status = 'kept'"
        ).fetchone()["q"]
        return {
            "documents_by_status": by_status,
            "documents_by_lang": by_lang,
            "kept_licenses": {row["license"]: int(row["n"]) for row in license_rows},
            "kept_avg_quality_score": round(float(avg_quality), 4) if avg_quality is not None else None,
            "probe_runs": int(self.conn.execute("SELECT COUNT(*) AS n FROM probe_runs").fetchone()["n"]),
            "profiles": int(self.conn.execute("SELECT COUNT(*) AS n FROM profiles").fetchone()["n"]),
            "builds": int(self.conn.execute("SELECT COUNT(*) AS n FROM builds").fetchone()["n"]),
        }
