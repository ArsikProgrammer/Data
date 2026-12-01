from __future__ import annotations

import hashlib
import re
import unicodedata

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_MAX_HASH = (1 << 64) - 1


def normalize_words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


def normalize_text(text: str) -> str:
    return " ".join(normalize_words(text))


def exact_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _shingle_hash(shingle: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big"
    )


def minhash_signature(
    text: str, num_hashes: int = 128, shingle_size: int = 5
) -> tuple[int, ...]:
    words = normalize_words(text)
    if not words:
        return tuple(_MAX_HASH for _ in range(num_hashes))
    if len(words) < shingle_size:
        hashes = {_shingle_hash(" ".join(words))}
    else:
        hashes = {
            _shingle_hash(" ".join(words[index : index + shingle_size]))
            for index in range(len(words) - shingle_size + 1)
        }
    smallest = sorted(hashes)[:num_hashes]
    while len(smallest) < num_hashes:
        smallest.append(_MAX_HASH)
    return tuple(smallest)


def jaccard_estimate(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    left_values = {value for value in left if value != _MAX_HASH}
    right_values = {value for value in right if value != _MAX_HASH}
    if not left_values and not right_values:
        return 1.0
    union = sorted(left_values | right_values)[: len(left)]
    if not union:
        return 0.0
    shared = sum(1 for value in union if value in left_values and value in right_values)
    return shared / len(union)


class MinHashDeduper:
    def __init__(self, num_hashes: int = 128, bands: int = 16, threshold: float = 0.8):
        if bands <= 0 or num_hashes <= 0:
            raise ValueError("num_hashes and bands must be positive")
        self.num_hashes = num_hashes
        self.bands = bands
        self.rows = max(1, num_hashes // bands)
        self.threshold = threshold
        self._signatures: dict[int, tuple[int, ...]] = {}
        self._buckets: list[dict[tuple[int, ...], list[int]]] = [
            {} for _ in range(self.bands)
        ]

    def _band_keys(self, signature: tuple[int, ...]) -> list[tuple[int, ...]]:
        return [
            signature[band * self.rows : (band + 1) * self.rows]
            for band in range(self.bands)
        ]

    def add(self, doc_id: int, signature: tuple[int, ...]) -> None:
        self._signatures[doc_id] = signature
        for band, key in enumerate(self._band_keys(signature)):
            self._buckets[band].setdefault(key, []).append(doc_id)

    def find_similar(
        self, signature: tuple[int, ...], exclude: int | None = None
    ) -> tuple[int, float] | None:
        if len(self._signatures) <= 256:
            candidates: set[int] = set(self._signatures)
        else:
            candidates = set()
            for band, key in enumerate(self._band_keys(signature)):
                for doc_id in self._buckets[band].get(key, ()):
                    candidates.add(doc_id)
        if exclude is not None:
            candidates.discard(exclude)
        best_id: int | None = None
        best_similarity = 0.0
        for doc_id in candidates:
            similarity = jaccard_estimate(signature, self._signatures[doc_id])
            if similarity > best_similarity:
                best_id, best_similarity = doc_id, similarity
        if best_id is not None and best_similarity >= self.threshold:
            return best_id, best_similarity
        return None
