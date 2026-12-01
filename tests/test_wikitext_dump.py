from __future__ import annotations

import bz2
import json
from pathlib import Path

from training_pipeline.cli import main
from training_pipeline.collectors.dump import DumpCollector
from training_pipeline.db import Database
from training_pipeline.wikitext import wikitext_to_text

ARTICLE_TEXT = (
    "Весной город просыпается рано: дворники подметают улицы, кафе открывают двери, "
    "а на площади играет музыка. Школьники спешат на занятия, взрослые едут на работу, "
    "и всюду слышна русская речь. В парке цветут яблони, дети пускают кораблики по ручьям, "
    "а вечером молодёжь катается на велосипедах. Летом мы часто ездим на дачу, где растут "
    "огурцы, помидоры и смородина. После ужина вся семья садится на террасе и смотрит, "
    "как садится солнце."
)

DUMP_XML = f"""<?xml version="1.0" encoding="utf-8"?>
<mediawiki>
  <page>
    <title>Весна</title>
    <ns>0</ns>
    <revision><text xml:space="preserve">'''Весна''' — время года. [[Город|Города]] просыпаются. {ARTICLE_TEXT}</text></revision>
  </page>
  <page>
    <title>Обсуждение:Весна</title>
    <ns>1</ns>
    <revision><text xml:space="preserve">Это страница обсуждения, её брать нельзя.</text></revision>
  </page>
  <page>
    <title>Редирект</title>
    <ns>0</ns>
    <redirect title="Весна"/>
    <revision><text xml:space="preserve">#REDIRECT [[Весна]]</text></revision>
  </page>
  <page>
    <title>Пустая</title>
    <ns>0</ns>
    <revision><text xml:space="preserve"></text></revision>
  </page>
</mediawiki>
"""


def test_wikitext_cleaning() -> None:
    raw = (
        "== Заголовок ==\n"
        "'''Жирный''' и ''наклонный'' текст. "
        "[[Цель|видимая подпись]] и [[Просто ссылка]]. "
        "{{Карточка|параметр=значение}} "
        "Внешняя [https://example.org ссылка] и голый https://example.org адрес. "
        "<ref>Сноска</ref> Конец.\n"
        "[[Категория:Тест]]\n"
        "{| class=\"wikitable\"\n| ячейка\n|}\n"
    )
    text = wikitext_to_text(raw)
    assert "Заголовок" in text
    assert "видимая подпись" in text
    assert "Просто ссылка" in text
    assert "Карточка" not in text
    assert "Сноска" not in text
    assert "Категория" not in text
    assert "example.org" not in text
    assert "'''" not in text
    assert "ячейка" not in text


def test_dump_collector_filters_namespaces_and_redirects(tmp_path: Path) -> None:
    dump_path = tmp_path / "wiki.xml"
    dump_path.write_text(DUMP_XML, encoding="utf-8")
    collector = DumpCollector(dump_path, site="wikipedia", license_default="CC-BY-SA-4.0")
    documents = list(collector.documents())
    assert len(documents) == 1
    document = documents[0]
    assert document.filename == "Весна"
    assert document.url == "wikipedia:Весна"
    assert document.license_default == "CC-BY-SA-4.0"
    text = document.content.decode("utf-8")
    assert "Весна" in text
    assert "Города" in text


def test_dump_collector_reads_bz2(tmp_path: Path) -> None:
    dump_path = tmp_path / "wiki.xml.bz2"
    dump_path.write_bytes(bz2.compress(DUMP_XML.encode("utf-8")))
    documents = list(DumpCollector(dump_path).documents())
    assert len(documents) == 1
    assert documents[0].filename == "Весна"


def test_collect_dump_cli(tmp_path: Path, capsys) -> None:
    dump_path = tmp_path / "wiki.xml"
    dump_path.write_text(DUMP_XML, encoding="utf-8")
    db_path = tmp_path / "pipeline.db"
    data_dir = tmp_path / "data"
    main(
        [
            "collect-dump",
            "--db",
            str(db_path),
            "--file",
            str(dump_path),
            "--source",
            "wikipedia",
            "--license",
            "CC-BY-SA-4.0",
            "--data-dir",
            str(data_dir),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["ingested"] == 1

    main(["curate", "--db", str(db_path)])
    capsys.readouterr()
    db = Database(db_path)
    kept = db.documents(status="kept")
    assert len(kept) == 1
    assert kept[0]["lang"] == "ru"
    assert kept[0]["license"] == "CC-BY-SA-4.0"
    assert kept[0]["url"] == "wikipedia:Весна"
