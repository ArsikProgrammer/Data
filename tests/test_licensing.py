from __future__ import annotations

from training_pipeline.licensing import detect_license, license_allowed


def test_detects_cc_by_sa() -> None:
    html = '<a rel="license" href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>'
    info = detect_license(html)
    assert info.name == "CC-BY-SA-4.0"
    assert "by-sa" in info.evidence.lower()


def test_detects_mit() -> None:
    assert detect_license("Released under the MIT License.").name == "MIT"


def test_unknown_license_returns_none() -> None:
    assert detect_license("Все права защищены.", default=None).name is None


def test_default_applied_when_nothing_detected() -> None:
    assert detect_license("текст без пометок", default="CC-BY-4.0").name == "CC-BY-4.0"


def test_strict_policy() -> None:
    assert license_allowed("MIT", ["MIT"], strict=True)
    assert not license_allowed("GPL-3.0", ["MIT"], strict=True)
    assert not license_allowed(None, ["MIT"], strict=True)
    assert license_allowed(None, [], strict=False)
