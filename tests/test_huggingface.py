from __future__ import annotations

from training_pipeline.collectors.huggingface import (
    ROWS_URL,
    HuggingFaceCollector,
    hf_dataset_info,
)
from training_pipeline.licensing import normalize_license


def _page(rows: list[dict], features: list[dict]) -> dict:
    return {"features": features, "rows": rows}


FEATURES = [
    {"name": "text", "type": {"dtype": "string", "_type": "Value"}},
    {"name": "label", "type": {"dtype": "string", "_type": "Value"}},
]


def _fake_fetch(pages: dict[int, dict]):
    def fetch(url, params=None, **kwargs):
        if url == ROWS_URL:
            offset = params["offset"]
            return pages.get(offset, {"features": FEATURES, "rows": []})
        raise AssertionError(f"unexpected url {url}")

    return fetch


def test_collector_paginates_and_picks_text_field() -> None:
    pages = {
        0: _page(
            [
                {"row_idx": 0, "row": {"text": "первый длинный текст документа", "label": "pos"}},
                {"row_idx": 1, "row": {"text": "второй текст", "label": "neg"}},
            ],
            FEATURES,
        ),
        2: _page(
            [{"row_idx": 2, "row": {"text": "третий текст", "label": "pos"}}],
            FEATURES,
        ),
        3: _page([], FEATURES),
    }
    collector = HuggingFaceCollector(
        dataset="org/data",
        limit=5,
        page_size=2,
        fetch=_fake_fetch(pages),
    )
    documents = list(collector.documents())
    assert len(documents) == 3
    assert documents[0].url == "hf://org/data/default/train#0"
    assert documents[2].content.decode("utf-8") == "третий текст"


def test_collector_respects_explicit_field() -> None:
    pages = {
        0: _page(
            [{"row_idx": 0, "row": {"text": "длинный текст", "label": "коротк"}}],
            FEATURES,
        ),
    }
    collector = HuggingFaceCollector(
        dataset="org/data", text_field="label", limit=1, fetch=_fake_fetch(pages)
    )
    documents = list(collector.documents())
    assert documents[0].content.decode("utf-8") == "коротк"


def test_collector_reports_errors() -> None:
    errors: list[str] = []

    def failing_fetch(url, params=None, **kwargs):
        raise RuntimeError("network down")

    collector = HuggingFaceCollector(
        dataset="org/data",
        limit=1,
        fetch=failing_fetch,
        on_error=lambda source, message: errors.append(message),
    )
    assert list(collector.documents()) == []
    assert errors and "network down" in errors[0]


def test_dataset_info_normalizes_license() -> None:
    def fake_fetch(url, params=None, **kwargs):
        return {"cardData": {"license": "cc-by-sa-4.0"}, "sha": "abc123"}

    info = hf_dataset_info("org/data", fetch=fake_fetch)
    assert info == {"license": "CC-BY-SA-4.0", "revision": "abc123"}


def test_license_normalization_aliases() -> None:
    assert normalize_license("cc-by-4.0") == "CC-BY-4.0"
    assert normalize_license(["mit", "apache-2.0"]) == "MIT"
    assert normalize_license("unknown-license") == "unknown-license"
    assert normalize_license(None) is None
