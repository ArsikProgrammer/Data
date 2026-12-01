from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training_pipeline.config import Config
from training_pipeline.lid import load_identifier


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def config() -> Config:
    cfg = Config()
    cfg.seed_dir = str(ROOT / "seeds")
    return cfg


@pytest.fixture(scope="session")
def identifier(config: Config):
    return load_identifier(config.seed_dir)
