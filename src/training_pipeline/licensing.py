from __future__ import annotations

import re
from dataclasses import dataclass

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("CC-BY-SA-4.0", re.compile(r"creativecommons\.org/licenses/by-sa/4\.0|CC[\s-]?BY[\s-]?SA[\s-]?4\.0", re.I)),
    ("CC-BY-SA-3.0", re.compile(r"creativecommons\.org/licenses/by-sa/3\.0|CC[\s-]?BY[\s-]?SA[\s-]?3\.0", re.I)),
    ("CC-BY-4.0", re.compile(r"creativecommons\.org/licenses/by/4\.0|CC[\s-]?BY[\s-]?4\.0", re.I)),
    ("CC-BY-3.0", re.compile(r"creativecommons\.org/licenses/by/3\.0|CC[\s-]?BY[\s-]?3\.0", re.I)),
    ("CC0-1.0", re.compile(r"creativecommons\.org/publicdomain/zero/1\.0|\bCC0\b", re.I)),
    ("PDM-1.0", re.compile(r"creativecommons\.org/publicdomain/mark|public domain mark", re.I)),
    ("MIT", re.compile(r"\bMIT License\b|SPDX-License-Identifier:\s*MIT", re.I)),
    ("Apache-2.0", re.compile(r"apache\.org/licenses/LICENSE-2\.0|Apache License,?\s*Version 2\.0", re.I)),
]


@dataclass
class LicenseInfo:
    name: str | None
    evidence: str


def detect_license(text: str, default: str | None = None) -> LicenseInfo:
    for name, pattern in _PATTERNS:
        match = pattern.search(text)
        if match:
            start = max(0, match.start() - 40)
            snippet = text[start : match.end() + 40].replace("\n", " ")
            return LicenseInfo(name=name, evidence=snippet[:200])
    return LicenseInfo(name=default, evidence="default" if default else "not_found")


_LICENSE_ALIASES = {
    "cc-by-4.0": "CC-BY-4.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
    "cc-by-3.0": "CC-BY-3.0",
    "cc-by-sa-3.0": "CC-BY-SA-3.0",
    "cc0-1.0": "CC0-1.0",
    "cc0": "CC0-1.0",
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "public domain": "PDM-1.0",
    "pdm-1.0": "PDM-1.0",
}


def normalize_license(value: str | list[str] | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            normalized = normalize_license(item)
            if normalized:
                return normalized
        return None
    text = str(value).strip()
    if not text:
        return None
    return _LICENSE_ALIASES.get(text.lower(), text)


def license_allowed(name: str | None, allowed: list[str], strict: bool) -> bool:
    if not strict:
        return True
    return name is not None and name in set(allowed)
