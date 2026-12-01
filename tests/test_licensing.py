from __future__ import annotations

from training_pipeline.config import Config
from training_pipeline.licensing import detect_license, license_allowed


def test_detects_cc_by_sa() -> None:
    html = '<a rel="license" href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>'
    info = detect_license(html)
    assert info.name == "CC-BY-SA-4.0"
    assert "by-sa" in info.evidence.lower()


def test_detects_mit() -> None:
    assert detect_license("Released under the MIT License.").name == "MIT"


def test_detects_spdx_identifier() -> None:
    info = detect_license("# SPDX-License-Identifier: BSD-3-Clause\nsome code")
    assert info.name == "BSD-3-Clause"
    assert info.evidence.startswith("spdx:")


def test_detects_extended_licenses() -> None:
    assert detect_license("Licensed under the Mozilla Public License 2.0.").name == "MPL-2.0"
    text = "This is free and unencumbered software released into the public domain. The Unlicense."
    assert detect_license(text).name == "Unlicense"
    assert detect_license("CC BY-NC 4.0").name == "CC-BY-NC-4.0"
    assert detect_license("GNU General Public License, Version 3").name == "GPL-3.0"


def test_nc_license_rejected_by_default() -> None:
    assert not license_allowed("CC-BY-NC-4.0", Config().allowed_licenses, strict=True)


def test_unknown_license_returns_none() -> None:
    assert detect_license("Все права защищены.", default=None).name is None


def test_default_applied_when_nothing_detected() -> None:
    assert detect_license("текст без пометок", default="CC-BY-4.0").name == "CC-BY-4.0"


def test_strict_policy() -> None:
    assert license_allowed("MIT", ["MIT"], strict=True)
    assert not license_allowed("GPL-3.0", ["MIT"], strict=True)
    assert not license_allowed(None, ["MIT"], strict=True)
    assert license_allowed(None, [], strict=False)
