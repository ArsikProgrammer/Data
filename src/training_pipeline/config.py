from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class QualityConfig:
    min_words: int = 50
    max_words: int = 100_000
    min_mean_word_len: float = 3.0
    max_mean_word_len: float = 10.0
    max_symbol_word_ratio: float = 0.1
    max_bullet_line_ratio: float = 0.9
    max_ellipsis_line_ratio: float = 0.3
    min_alpha_line_ratio: float = 0.8
    min_terminal_punctuation_ratio: float = 0.7
    min_sentences: int = 3
    max_brace_ratio: float = 0.1
    min_unique_line_ratio: float = 0.7
    max_caps_word_ratio: float = 0.2
    min_stopword_ratio: float = 0.05
    min_compression_ratio: float = 0.15
    compression_min_chars: int = 600
    stopword_min_words: int = 100


@dataclass
class DedupConfig:
    shingle_size: int = 5
    num_hashes: int = 128
    bands: int = 16
    threshold: float = 0.72


@dataclass
class LidConfig:
    min_score: float = 0.15
    min_paragraph_chars: int = 60
    mixed_share_min: float = 0.6


@dataclass
class DiagnoseConfig:
    pass_threshold: float = 0.6
    timeout: float = 60.0
    max_tokens: int = 200


@dataclass
class BuildConfig:
    seed: int = 1337
    min_quality: float = 1.0


@dataclass
class JudgeConfig:
    rubric_version: str = "v1"
    weight_floor: float = 0.05
    max_chars: int = 4000
    workers: int = 4


@dataclass
class Config:
    languages: list[str] = field(default_factory=lambda: ["ru", "kk", "en"])
    seed_dir: str = "seeds"
    data_dir: str = "data"
    strict_languages: bool = True
    strict_licenses: bool = True
    allowed_licenses: list[str] = field(
        default_factory=lambda: [
            "CC-BY-4.0",
            "CC-BY-SA-4.0",
            "CC-BY-SA-3.0",
            "CC-BY-3.0",
            "CC0-1.0",
            "PDM-1.0",
            "MIT",
            "Apache-2.0",
            "BSD-3-Clause",
            "MPL-2.0",
            "Unlicense",
        ]
    )
    user_agent: str = "training-pipeline/0.1 (language data curation)"
    politeness_delay: float = 0.5
    quality: QualityConfig = field(default_factory=QualityConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    lid: LidConfig = field(default_factory=LidConfig)
    diagnose: DiagnoseConfig = field(default_factory=DiagnoseConfig)
    build: BuildConfig = field(default_factory=BuildConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        config = cls()
        if path is None:
            return config
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"config not found: {file_path}")
        data = json.loads(file_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        config = cls()
        for key, value in data.items():
            if not hasattr(config, key):
                raise ValueError(f"unknown config key: {key}")
            current = getattr(config, key)
            if is_dataclass(current) and isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    if not hasattr(current, nested_key):
                        raise ValueError(f"unknown config key: {key}.{nested_key}")
                    setattr(current, nested_key, nested_value)
            else:
                setattr(config, key, value)
        return config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
