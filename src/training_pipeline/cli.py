from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .build import build_dataset
from .config import Config
from .db import Database
from .dedup import MinHashDeduper, exact_hash, minhash_signature
from .diagnose import battery, run_diagnostics
from .evaluate import contamination_report, dataset_stats
from .extract import decode_bytes, extract_text
from .judge import judge_documents
from .licensing import detect_license, license_allowed
from .lid import load_identifier
from .llm_client import ChatClient
from .quality import quality_score, run_quality_rules
from .collectors.dump import DumpCollector
from .collectors.huggingface import HuggingFaceCollector, hf_dataset_info
from .collectors.local import LocalDirectoryConnector
from .collectors.web import SitemapCollector


def _print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _ingest_documents(
    db: Database,
    source_id: int,
    documents_iter,
    data_dir: Path,
) -> Counter:
    counts: Counter = Counter()
    raw_dir = data_dir / "raw"
    text_dir = data_dir / "text"
    for raw_doc in documents_iter:
        counts["seen"] += 1
        sha = hashlib.sha256(raw_doc.content).hexdigest()
        raw_path = raw_dir / sha[:2] / sha
        if not raw_path.exists():
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(raw_doc.content)
        text = extract_text(raw_doc.content, raw_doc.filename or raw_doc.url or "")
        if not text.strip():
            counts["empty"] += 1
            continue
        text_path = text_dir / f"{sha}.txt"
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(text, encoding="utf-8")
        license_info = detect_license(
            decode_bytes(raw_doc.content)[:200_000], default=raw_doc.license_default
        )
        doc_id = db.document_add(
            sha256=sha,
            source_id=source_id,
            status="collected",
            url=raw_doc.url,
            filename=raw_doc.filename,
            path_raw=str(raw_path),
            path_text=str(text_path),
            content_type=raw_doc.content_type,
            license=license_info.name,
            license_evidence=license_info.evidence,
            words=len(text.split()),
            chars=len(text),
        )
        if doc_id is None:
            counts["duplicate_raw"] += 1
            continue
        counts["ingested"] += 1
    return counts


def cmd_collect_local(args: argparse.Namespace) -> None:
    config = Config.load(args.config)
    db = Database(args.db)
    connector = LocalDirectoryConnector(
        args.dir, name=args.source, license_default=args.license
    )
    source_id = db.source_upsert(connector.name, license_default=args.license, kind="local")
    data_dir = Path(args.data_dir) if args.data_dir else Path(config.data_dir)
    counts = _ingest_documents(db, source_id, connector.documents(), data_dir)
    _print(dict(counts))


def cmd_collect_web(args: argparse.Namespace) -> None:
    config = Config.load(args.config)
    db = Database(args.db)
    errors: list[dict[str, str]] = []

    def on_error(url: str, message: str) -> None:
        errors.append({"url": url, "error": message})

    collector = SitemapCollector(
        sitemap_url=args.sitemap,
        user_agent=config.user_agent,
        allowed_hosts=set(args.allow_host) if args.allow_host else None,
        delay=config.politeness_delay,
        max_urls=args.max_urls,
        license_default=args.license_default,
        on_error=on_error,
    )
    source_id = db.source_upsert(
        args.source or collector.name, license_default=args.license_default, kind="web"
    )
    data_dir = Path(args.data_dir) if args.data_dir else Path(config.data_dir)
    counts = _ingest_documents(db, source_id, collector.documents(), data_dir)
    _print({"counts": dict(counts), "errors": errors[:20], "error_count": len(errors)})


def cmd_curate(args: argparse.Namespace) -> None:
    config = Config.load(args.config)
    db = Database(args.db)
    identifier = load_identifier(config.seed_dir)
    min_quality = (
        args.min_quality if args.min_quality is not None else config.build.min_quality
    )
    dedupers: dict[str, MinHashDeduper] = {}
    exact_seen: dict[str, int] = {}
    counts: Counter = Counter()
    documents = db.documents(status="collected")
    if args.limit:
        documents = documents[: args.limit]

    for document in documents:
        doc_id = int(document["id"])
        text_path = document.get("path_text")
        text = Path(text_path).read_text(encoding="utf-8") if text_path else ""
        if not text.strip():
            db.document_update(doc_id, status="rejected")
            db.event_add(doc_id, "curate", "empty", False)
            counts["rejected_empty"] += 1
            continue

        license_ok = license_allowed(
            document.get("license"), config.allowed_licenses, config.strict_licenses
        )
        db.event_add(
            doc_id, "curate", "license", license_ok, detail=document.get("license")
        )
        if not license_ok:
            db.document_update(doc_id, status="rejected")
            counts["rejected_license"] += 1
            continue

        analysis = identifier.analyze_document(
            text,
            allowed=config.languages,
            min_score=config.lid.min_score,
            min_paragraph_chars=config.lid.min_paragraph_chars,
        )
        lang = str(analysis["lang"])
        language_share = dict(analysis["language_share"])
        db.document_update(doc_id, lang=lang)
        db.event_add(
            doc_id, "curate", "lid", lang != "und", detail=json.dumps(analysis["scores"])
        )
        if config.strict_languages and lang == "und":
            db.document_update(doc_id, status="rejected")
            counts["rejected_lang"] += 1
            continue
        target_share = language_share.get(lang)
        if (
            target_share is not None
            and int(analysis["paragraph_count"]) >= 2
            and target_share < config.lid.mixed_share_min
        ):
            db.document_update(doc_id, status="rejected")
            db.event_add(
                doc_id,
                "curate",
                "lid_mixed",
                False,
                value=target_share,
                detail=json.dumps(language_share),
            )
            counts["rejected_mixed"] += 1
            continue

        rule_results = run_quality_rules(text, config.quality, lang=lang)
        score = quality_score(rule_results)
        db.document_update(
            doc_id,
            quality_score=score,
            scores=json.dumps(
                {
                    "lid": {
                        "scores": analysis["scores"],
                        "language_share": language_share,
                        "mixed": analysis["mixed"],
                        "paragraph_count": analysis["paragraph_count"],
                    },
                    "quality": [result.as_dict() for result in rule_results],
                },
                ensure_ascii=False,
            ),
        )
        db.event_add(doc_id, "curate", "quality", score >= min_quality, value=score)
        if score < min_quality:
            db.document_update(doc_id, status="rejected")
            counts["rejected_quality"] += 1
            continue

        text_signature = exact_hash(text)
        if text_signature in exact_seen:
            db.document_update(doc_id, status="rejected")
            db.event_add(
                doc_id, "curate", "dup_exact", False, detail=str(exact_seen[text_signature])
            )
            counts["rejected_dup_exact"] += 1
            continue
        exact_seen[text_signature] = doc_id

        deduper = dedupers.setdefault(
            lang,
            MinHashDeduper(
                num_hashes=config.dedup.num_hashes,
                bands=config.dedup.bands,
                threshold=config.dedup.threshold,
            ),
        )
        signature = minhash_signature(
            text,
            num_hashes=config.dedup.num_hashes,
            shingle_size=config.dedup.shingle_size,
        )
        similar = deduper.find_similar(signature, exclude=doc_id)
        if similar is not None:
            other_id, similarity = similar
            db.document_update(doc_id, status="rejected")
            db.event_add(
                doc_id,
                "curate",
                "dup_near",
                False,
                value=similarity,
                detail=f"similar_to:{other_id}",
            )
            counts["rejected_dup_near"] += 1
            continue
        deduper.add(doc_id, signature)
        db.document_update(doc_id, status="kept")
        counts["kept"] += 1

    counts["processed"] = len(documents)
    _print(dict(counts))


def cmd_diagnose(args: argparse.Namespace) -> None:
    config = Config.load(args.config)
    identifier = load_identifier(config.seed_dir)
    client = ChatClient(
        base_url=args.base_url,
        model=args.model,
        api_key=os.environ.get(args.api_key_env) if args.api_key_env else None,
        timeout=config.diagnose.timeout,
    )
    probes = battery(args.lang)
    payload = run_diagnostics(
        client,
        probes,
        args.lang,
        identifier,
        pass_threshold=config.diagnose.pass_threshold,
        temperature=0.0,
        max_tokens=config.diagnose.max_tokens,
    )
    db = Database(args.db)
    run_id = db.probe_run_start(args.model, args.base_url, args.lang, len(probes))
    for result in payload["results"]:
        db.probe_result_add(
            run_id,
            result["probe_id"],
            result["dimension"],
            result["prompt"],
            result["response"],
            result["passed"],
            result["detail"],
        )
    profile_payload = {
        key: payload[key]
        for key in (
            "lang",
            "pass_threshold",
            "overall_pass_rate",
            "dimensions",
            "trigger_points",
            "failures",
            "probe_count",
        )
    }
    profile_id = db.profile_save(run_id, args.lang, profile_payload)
    _print({**profile_payload, "profile_id": profile_id, "run_id": run_id})


def cmd_collect_dump(args: argparse.Namespace) -> None:
    config = Config.load(args.config)
    db = Database(args.db)
    errors: list[dict[str, str]] = []

    def on_error(source: str, message: str) -> None:
        errors.append({"source": source, "error": message})

    collector = DumpCollector(
        path=args.file,
        site=args.source,
        license_default=args.license,
        max_pages=args.max_pages,
        on_error=on_error,
    )
    source_id = db.source_upsert(args.source, license_default=args.license, kind="dump")
    data_dir = Path(args.data_dir) if args.data_dir else Path(config.data_dir)
    counts = _ingest_documents(db, source_id, collector.documents(), data_dir)
    _print(
        {
            "counts": dict(counts),
            "license": args.license,
            "errors": errors[:20],
            "error_count": len(errors),
        }
    )


def cmd_collect_hf(args: argparse.Namespace) -> None:
    config = Config.load(args.config)
    db = Database(args.db)
    errors: list[dict[str, str]] = []
    info: dict[str, Any] | None = None
    try:
        info = hf_dataset_info(
            args.dataset, user_agent=config.user_agent, timeout=60.0
        )
    except Exception as error:
        errors.append({"source": args.dataset, "error": f"info: {error}"})
    license_value = args.license or (info or {}).get("license")

    def on_error(source: str, message: str) -> None:
        errors.append({"source": source, "error": message})

    collector = HuggingFaceCollector(
        dataset=args.dataset,
        config_name=args.hf_config,
        split=args.split,
        text_field=args.text_field,
        license_default=license_value,
        limit=args.limit,
        user_agent=config.user_agent,
        on_error=on_error,
    )
    source_id = db.source_upsert(
        args.source or collector.name, license_default=license_value, kind="hf"
    )
    data_dir = Path(args.data_dir) if args.data_dir else Path(config.data_dir)
    counts = _ingest_documents(db, source_id, collector.documents(), data_dir)
    _print(
        {
            "counts": dict(counts),
            "license": license_value,
            "revision": (info or {}).get("revision"),
            "errors": errors[:20],
            "error_count": len(errors),
        }
    )


def _stratified_sample(
    documents: list[dict[str, Any]], limit: int, rng: random.Random
) -> list[dict[str, Any]]:
    by_source: dict[Any, list[dict[str, Any]]] = {}
    for document in documents:
        by_source.setdefault(document.get("source_id"), []).append(document)
    for bucket in by_source.values():
        rng.shuffle(bucket)
    sampled: list[dict[str, Any]] = []
    keys = sorted(by_source, key=str)
    while len(sampled) < limit and keys:
        next_keys: list[Any] = []
        for key in keys:
            bucket = by_source[key]
            if bucket and len(sampled) < limit:
                sampled.append(bucket.pop())
            if bucket:
                next_keys.append(key)
        keys = next_keys
    return sampled


def cmd_judge(args: argparse.Namespace) -> None:
    config = Config.load(args.config)
    db = Database(args.db)
    min_quality = (
        args.min_quality if args.min_quality is not None else config.build.min_quality
    )
    documents = [
        document
        for document in db.documents(status="kept", lang=args.lang)
        if (document.get("quality_score") or 0.0) >= min_quality
    ]
    if args.sample > 0:
        rng = random.Random(args.seed if args.seed is not None else config.build.seed)
        documents = _stratified_sample(documents, args.sample, rng)

    client = ChatClient(
        base_url=args.base_url,
        model=args.model,
        api_key=os.environ.get(args.api_key_env) if args.api_key_env else None,
        timeout=config.diagnose.timeout,
    )
    rubric_version = args.rubric_version or config.judge.rubric_version
    workers = args.workers if args.workers is not None else config.judge.workers
    summary = judge_documents(
        db,
        client,
        documents,
        rubric_version=rubric_version,
        max_chars=config.judge.max_chars,
        workers=workers,
        progress=lambda index, total: print(
            f"judge {index}/{total}", file=sys.stderr
        ),
    )
    summary["lang"] = args.lang
    if args.export_labels:
        export_path = Path(args.export_labels)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        rows = db.judgments(lang=args.lang)
        with export_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary["export_labels"] = str(export_path)
        summary["exported_rows"] = len(rows)
    _print(summary)


def cmd_build(args: argparse.Namespace) -> None:
    config = Config.load(args.config)
    db = Database(args.db)
    profile: dict[str, Any] | None
    if args.profile_id is not None:
        profile = db.profile_get(args.profile_id)
    elif args.no_profile:
        profile = None
    else:
        profile = db.profile_latest(args.lang)
    out_dir = Path(args.out) if args.out else Path(config.data_dir) / "builds" / args.lang
    manifest = build_dataset(
        db, config, args.lang, args.target_tokens, profile, out_dir
    )
    _print(manifest)


def cmd_report(args: argparse.Namespace) -> None:
    db = Database(args.db)
    _print(db.stats())


def cmd_eval(args: argparse.Namespace) -> None:
    train_path = Path(args.build_dir) / "train.jsonl"
    stats = dataset_stats(train_path)
    report = contamination_report(train_path, args.eval_file, args.ngram)
    _print({"stats": stats, "contamination": report})


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(prog="training-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default="data/pipeline.db")
    common.add_argument("--config", default=None)

    collect_local = subparsers.add_parser("collect-local", parents=[common])
    collect_local.add_argument("--dir", required=True)
    collect_local.add_argument("--source", default="local")
    collect_local.add_argument("--license", default=None)
    collect_local.add_argument("--data-dir", default=None)
    collect_local.set_defaults(func=cmd_collect_local)

    collect_web = subparsers.add_parser("collect-web", parents=[common])
    collect_web.add_argument("--sitemap", required=True)
    collect_web.add_argument("--allow-host", action="append", default=None)
    collect_web.add_argument("--source", default=None)
    collect_web.add_argument("--license-default", default=None)
    collect_web.add_argument("--max-urls", type=int, default=None)
    collect_web.add_argument("--data-dir", default=None)
    collect_web.set_defaults(func=cmd_collect_web)

    collect_dump = subparsers.add_parser("collect-dump", parents=[common])
    collect_dump.add_argument("--file", required=True)
    collect_dump.add_argument("--source", default="wikipedia")
    collect_dump.add_argument("--license", default="CC-BY-SA-4.0")
    collect_dump.add_argument("--max-pages", type=int, default=None)
    collect_dump.add_argument("--data-dir", default=None)
    collect_dump.set_defaults(func=cmd_collect_dump)

    collect_hf = subparsers.add_parser("collect-hf", parents=[common])
    collect_hf.add_argument("--dataset", required=True)
    collect_hf.add_argument("--hf-config", default="default")
    collect_hf.add_argument("--split", default="train")
    collect_hf.add_argument("--text-field", default=None)
    collect_hf.add_argument("--limit", type=int, default=1000)
    collect_hf.add_argument("--license", default=None)
    collect_hf.add_argument("--source", default=None)
    collect_hf.add_argument("--data-dir", default=None)
    collect_hf.set_defaults(func=cmd_collect_hf)

    curate = subparsers.add_parser("curate", parents=[common])
    curate.add_argument("--limit", type=int, default=None)
    curate.add_argument("--min-quality", type=float, default=None)
    curate.set_defaults(func=cmd_curate)

    diagnose = subparsers.add_parser("diagnose", parents=[common])
    diagnose.add_argument("--lang", required=True)
    diagnose.add_argument("--base-url", required=True)
    diagnose.add_argument("--model", required=True)
    diagnose.add_argument("--api-key-env", default="LLM_API_KEY")
    diagnose.set_defaults(func=cmd_diagnose)

    judge = subparsers.add_parser("judge", parents=[common])
    judge.add_argument("--lang", required=True)
    judge.add_argument("--base-url", required=True)
    judge.add_argument("--model", required=True)
    judge.add_argument("--api-key-env", default="LLM_API_KEY")
    judge.add_argument("--sample", type=int, default=0)
    judge.add_argument("--seed", type=int, default=None)
    judge.add_argument("--workers", type=int, default=None)
    judge.add_argument("--rubric-version", default=None)
    judge.add_argument("--min-quality", type=float, default=None)
    judge.add_argument("--export-labels", default=None)
    judge.set_defaults(func=cmd_judge)

    build = subparsers.add_parser("build", parents=[common])
    build.add_argument("--lang", required=True)
    build.add_argument("--target-tokens", type=int, required=True)
    build.add_argument("--profile-id", type=int, default=None)
    build.add_argument("--no-profile", action="store_true")
    build.add_argument("--out", default=None)
    build.set_defaults(func=cmd_build)

    report = subparsers.add_parser("report", parents=[common])
    report.set_defaults(func=cmd_report)

    evaluate = subparsers.add_parser("eval", parents=[common])
    evaluate.add_argument("--build-dir", required=True)
    evaluate.add_argument("--eval-file", required=True)
    evaluate.add_argument("--ngram", type=int, default=13)
    evaluate.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
