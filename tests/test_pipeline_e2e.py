from __future__ import annotations

import json
from pathlib import Path

from training_pipeline.cli import main
from training_pipeline.db import Database


def test_pipeline_end_to_end(tmp_path: Path, repo_root: Path, capsys) -> None:
    db_path = tmp_path / "pipeline.db"
    data_dir = tmp_path / "data"
    corpus = repo_root / "examples" / "sample_corpus"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"dedup": {"threshold": 0.7}}), encoding="utf-8")

    main(
        [
            "collect-local",
            "--db",
            str(db_path),
            "--dir",
            str(corpus),
            "--source",
            "fixtures",
            "--license",
            "CC-BY-4.0",
            "--data-dir",
            str(data_dir),
        ]
    )
    capsys.readouterr()

    main(["curate", "--db", str(db_path), "--config", str(config_path)])
    capsys.readouterr()

    db = Database(db_path)
    kept = db.documents(status="kept")
    rejected = db.documents(status="rejected")
    assert len(kept) >= 3
    assert any(
        document["filename"] and "near_duplicate" in document["filename"]
        for document in rejected
    )
    assert any(
        document["filename"] and "junk_short" in document["filename"]
        for document in rejected
    )

    kk_documents = [document for document in kept if document["lang"] == "kk"]
    assert len(kk_documents) >= 1
    html_document = next(
        document for document in kept if document["filename"] and "marketing" in document["filename"]
    )
    assert html_document["license"] == "CC-BY-4.0"

    build_dir = tmp_path / "builds" / "kk"
    main(
        [
            "build",
            "--db",
            str(db_path),
            "--lang",
            "kk",
            "--target-tokens",
            "100000",
            "--out",
            str(build_dir),
        ]
    )
    capsys.readouterr()
    manifest = json.loads((build_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["lang"] == "kk"
    assert manifest["documents"] >= 1
    assert (build_dir / "train.jsonl").exists()

    main(
        [
            "eval",
            "--db",
            str(db_path),
            "--build-dir",
            str(build_dir),
            "--eval-file",
            str(repo_root / "examples" / "eval_ru_sample.txt"),
        ]
    )
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload["stats"]["documents"] == manifest["documents"]
    assert payload["contamination"]["flagged_documents"] == 0

    main(["report", "--db", str(db_path)])
    report = json.loads(capsys.readouterr().out)
    assert report["builds"] == 1
    assert report["documents_by_status"]["kept"] >= 3


def test_report_counts_probe_profiles(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "pipeline.db"
    main(["report", "--db", str(db_path)])
    payload = json.loads(capsys.readouterr().out)
    assert payload["probe_runs"] == 0
    assert payload["profiles"] == 0
