from __future__ import annotations

from typing import Any, Callable, Iterator

from ..licensing import normalize_license
from .base import RawDoc
from .web import fetch_json

ROWS_URL = "https://datasets-server.huggingface.co/rows"
INFO_URL = "https://huggingface.co/api/datasets/{dataset}"

Fetch = Callable[..., dict]


def hf_dataset_info(
    dataset: str,
    user_agent: str = "training-pipeline/0.1",
    timeout: float = 60.0,
    fetch: Fetch | None = None,
) -> dict[str, Any]:
    fetcher = fetch or fetch_json
    payload = fetcher(
        INFO_URL.format(dataset=dataset),
        None,
        user_agent=user_agent,
        timeout=timeout,
    )
    card = payload.get("cardData") or {}
    return {
        "license": normalize_license(card.get("license")),
        "revision": payload.get("sha"),
    }


def _string_fields(features: list[dict[str, Any]]) -> list[str]:
    fields: list[str] = []
    for feature in features:
        feature_type = feature.get("type")
        if isinstance(feature_type, dict):
            dtype = feature_type.get("dtype")
            if dtype == "string":
                fields.append(feature.get("name", ""))
        elif feature_type == "string":
            fields.append(feature.get("name", ""))
    return [field for field in fields if field]


def _pick_text_field(payload: dict[str, Any], rows: list[dict[str, Any]]) -> str | None:
    candidates = _string_fields(payload.get("features") or [])
    if not candidates:
        sample = rows[0].get("row", {}) if rows else {}
        candidates = [key for key, value in sample.items() if isinstance(value, str)]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    best_field = candidates[0]
    best_length = -1
    for field in candidates:
        total = sum(
            len(entry.get("row", {}).get(field, "") or "")
            for entry in rows
            if isinstance(entry.get("row", {}).get(field), str)
        )
        if total > best_length:
            best_field, best_length = field, total
    return best_field


class HuggingFaceCollector:
    def __init__(
        self,
        dataset: str,
        config_name: str = "default",
        split: str = "train",
        text_field: str | None = None,
        license_default: str | None = None,
        limit: int = 1000,
        page_size: int = 100,
        user_agent: str = "training-pipeline/0.1",
        timeout: float = 60.0,
        fetch: Fetch | None = None,
        on_error: Callable[[str, str], None] | None = None,
    ):
        self.dataset = dataset
        self.config_name = config_name
        self.split = split
        self.text_field = text_field
        self.license_default = license_default
        self.limit = limit
        self.page_size = max(1, min(page_size, 100))
        self.user_agent = user_agent
        self.timeout = timeout
        self.on_error = on_error
        self.name = f"hf:{dataset}"
        self._fetch: Fetch = fetch or fetch_json

    def documents(self) -> Iterator[RawDoc]:
        offset = 0
        field = self.text_field
        while offset < self.limit:
            length = min(self.page_size, self.limit - offset)
            try:
                payload = self._fetch(
                    ROWS_URL,
                    {
                        "dataset": self.dataset,
                        "config": self.config_name,
                        "split": self.split,
                        "offset": offset,
                        "length": length,
                    },
                    user_agent=self.user_agent,
                    timeout=self.timeout,
                )
            except Exception as error:
                if self.on_error:
                    self.on_error(self.dataset, f"rows: {error}")
                return
            rows = payload.get("rows") or []
            if not rows:
                return
            if field is None:
                field = _pick_text_field(payload, rows)
                if field is None:
                    if self.on_error:
                        self.on_error(self.dataset, "no string field found")
                    return
            for entry in rows:
                row = entry.get("row") or {}
                text = row.get(field)
                if isinstance(text, str) and text.strip():
                    row_index = entry.get("row_idx", offset)
                    yield RawDoc(
                        content=text.encode("utf-8"),
                        url=f"hf://{self.dataset}/{self.config_name}/{self.split}#{row_index}",
                        content_type="text/plain",
                        license_default=self.license_default,
                    )
            offset += len(rows)
