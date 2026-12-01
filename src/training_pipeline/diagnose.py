from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .lid import CharNgramIdentifier, script_ratio

EXPECTED_SCRIPT = {
    "ru": "cyrillic",
    "kk": "cyrillic",
    "uk": "cyrillic",
    "en": "latin",
    "tr": "latin",
    "de": "latin",
    "fr": "latin",
}

DIMENSION_DATA_HINTS = {
    "grammar": "грамматически чистые учебные и справочные тексты на целевом языке",
    "numerals": "примеры с числами, датами и их словесной записью",
    "knowledge": "фактологически насыщенные тексты по целевой тематике",
    "instruction_following": "короткие пары «инструкция → ответ» в учебном формате",
    "language_stability": "диалоговые пары и монологи на целевом языке",
}

_LATIN_CHOICE = re.compile(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])")
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class Probe:
    id: str
    dimension: str
    kind: str
    prompt: str
    answer: str | None = None
    min_chars: int = 20
    ngram_size: int = 6
    max_ngram_repeat: int = 2


def _mc(probe_id: str, dimension: str, prompt: str, answer: str) -> Probe:
    return Probe(id=probe_id, dimension=dimension, kind="mc", prompt=prompt, answer=answer)


_RU = [
    _mc(
        "ru-grammar-1",
        "grammar",
        "Выбери правильный вариант. «Вчера он ___ в библиотеку.» "
        "Варианты: A) пошёл B) идти C) идёт D) пойти. Ответь только латинской буквой.",
        "A",
    ),
    _mc(
        "ru-grammar-2",
        "grammar",
        "Выбери правильную форму. «У меня нет ___ времени.» "
        "Варианты: A) свободного B) свободное C) свободный D) свободным. "
        "Ответь только латинской буквой.",
        "A",
    ),
    _mc(
        "ru-numerals-1",
        "numerals",
        "Как записать число 5 словами? Варианты: A) пятый B) пять C) пятёрка D) пятеро. "
        "Ответь только латинской буквой.",
        "B",
    ),
    _mc(
        "ru-knowledge-1",
        "knowledge",
        "Столица Франции? Варианты: A) Лондон B) Париж C) Берлин D) Рим. "
        "Ответь только латинской буквой.",
        "B",
    ),
    _mc(
        "ru-instruction-1",
        "instruction_following",
        "Сколько букв в слове «дом»? Варианты: A) две B) три C) четыре D) пять. "
        "Ответь только латинской буквой.",
        "B",
    ),
    Probe(
        id="ru-open-1",
        dimension="language_stability",
        kind="open",
        prompt="Напиши два коротких предложения о весне.",
        min_chars=20,
    ),
]

_KK = [
    _mc(
        "kk-grammar-1",
        "grammar",
        "Дұрыс нұсқаны таңда. «Мен кеше мектепке ___.» "
        "Варианттар: A) бардым B) барамын C) барармын D) барып. Тек латын әрпімен жауап бер.",
        "A",
    ),
    _mc(
        "kk-grammar-2",
        "grammar",
        "Дұрыс нұсқаны таңда. «Біз бүгін кітапханаға ___.» "
        "Варианттар: A) бардық B) барамын C) барады D) барасың. Тек латын әрпімен жауап бер.",
        "A",
    ),
    _mc(
        "kk-numerals-1",
        "numerals",
        "5 саны сөзбен қалай жазылады? Варианттар: A) бесінші B) бес C) бес жүз D) елу. "
        "Тек латын әрпімен жауап бер.",
        "B",
    ),
    _mc(
        "kk-knowledge-1",
        "knowledge",
        "Қазақстанның астанасы қай қала? Варианттар: A) Алматы B) Астана C) Шымкент D) Қарағанды. "
        "Тек латын әрпімен жауап бер.",
        "B",
    ),
    _mc(
        "kk-instruction-1",
        "instruction_following",
        "«Үй» сөзінде неше әріп бар? Варианттар: A) екі B) үш C) төрт D) бес. "
        "Тек латын әрпімен жауап бер.",
        "B",
    ),
    Probe(
        id="kk-open-1",
        dimension="language_stability",
        kind="open",
        prompt="Көктем туралы екі қысқа сөйлем жаз.",
        min_chars=20,
    ),
]

_EN = [
    _mc(
        "en-grammar-1",
        "grammar",
        "Choose the correct form: «She ___ to school yesterday.» "
        "Options: A) went B) go C) goes D) gone. Answer with a single Latin letter.",
        "A",
    ),
    _mc(
        "en-grammar-2",
        "grammar",
        "Choose the correct form: «There ___ two books on the table.» "
        "Options: A) is B) are C) was D) be. Answer with a single Latin letter.",
        "B",
    ),
    _mc(
        "en-numerals-1",
        "numerals",
        "How do you write 5 in words? Options: A) fifth B) five C) fiveth D) fives. "
        "Answer with a single Latin letter.",
        "B",
    ),
    _mc(
        "en-knowledge-1",
        "knowledge",
        "What is the capital of France? Options: A) London B) Paris C) Berlin D) Rome. "
        "Answer with a single Latin letter.",
        "B",
    ),
    _mc(
        "en-instruction-1",
        "instruction_following",
        "How many letters are in the word 'cat'? Options: A) two B) three C) four D) five. "
        "Answer with a single Latin letter.",
        "B",
    ),
    Probe(
        id="en-open-1",
        dimension="language_stability",
        kind="open",
        prompt="Write two short sentences about spring.",
        min_chars=20,
    ),
]

_BATTERIES = {"ru": _RU, "kk": _KK, "en": _EN}
_GENERIC = [
    Probe(
        id="generic-open-1",
        dimension="language_stability",
        kind="open",
        prompt="Write two short sentences about your language.",
        min_chars=20,
    )
]


def battery(lang: str) -> list[Probe]:
    return _BATTERIES.get(lang, _GENERIC)


def extract_choice(response: str | None) -> str | None:
    match = _LATIN_CHOICE.search(response or "")
    return match.group(1) if match else None


def _check_open(
    response: str, probe: Probe, lang: str, identifier: CharNgramIdentifier | None
) -> tuple[bool, str]:
    text = (response or "").strip()
    if len(text) < probe.min_chars:
        return False, f"too_short:{len(text)}"
    expected_script = EXPECTED_SCRIPT.get(lang)
    if expected_script and script_ratio(text, expected_script) < 0.6:
        return False, "wrong_script"
    if identifier is not None:
        detected, _ = identifier.identify(text, allowed=[lang])
        if detected != lang:
            return False, f"lang:{detected}"
    words = _WORD.findall(text.lower())
    counts = Counter(
        tuple(words[index : index + probe.ngram_size])
        for index in range(max(0, len(words) - probe.ngram_size + 1))
    )
    if counts and max(counts.values()) > probe.max_ngram_repeat:
        return False, "repetition"
    return True, "ok"


def evaluate_probe(
    probe: Probe,
    response: str,
    lang: str,
    identifier: CharNgramIdentifier | None,
) -> tuple[bool, str]:
    if probe.kind == "mc":
        choice = extract_choice(response)
        return (choice == probe.answer, "ok" if choice == probe.answer else f"choice:{choice}")
    return _check_open(response, probe, lang, identifier)


def run_diagnostics(
    client,
    probes: list[Probe],
    lang: str,
    identifier: CharNgramIdentifier | None,
    pass_threshold: float,
    temperature: float = 0.0,
    max_tokens: int = 200,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for probe in probes:
        try:
            response = client.chat(
                [{"role": "user", "content": probe.prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as error:
            results.append(
                {
                    "probe_id": probe.id,
                    "dimension": probe.dimension,
                    "prompt": probe.prompt,
                    "response": "",
                    "passed": False,
                    "detail": f"error:{error}",
                }
            )
            continue
        passed, detail = evaluate_probe(probe, response, lang, identifier)
        results.append(
            {
                "probe_id": probe.id,
                "dimension": probe.dimension,
                "prompt": probe.prompt,
                "response": response,
                "passed": passed,
                "detail": detail,
            }
        )

    by_dimension: dict[str, list[bool]] = {}
    for result in results:
        by_dimension.setdefault(result["dimension"], []).append(result["passed"])
    dimension_pass_rate = {
        dimension: round(sum(values) / len(values), 4)
        for dimension, values in by_dimension.items()
    }
    overall = round(
        sum(1 for result in results if result["passed"]) / len(results), 4
    ) if results else 0.0
    trigger_points = [
        {
            "dimension": dimension,
            "pass_rate": rate,
            "data_hint": DIMENSION_DATA_HINTS.get(dimension),
        }
        for dimension, rate in sorted(dimension_pass_rate.items(), key=lambda item: item[1])
        if rate < pass_threshold
    ]
    failures = [
        {
            "probe_id": result["probe_id"],
            "dimension": result["dimension"],
            "detail": result["detail"],
            "response_excerpt": (result["response"] or "")[:200],
        }
        for result in results
        if not result["passed"]
    ]
    return {
        "lang": lang,
        "pass_threshold": pass_threshold,
        "overall_pass_rate": overall,
        "dimensions": dimension_pass_rate,
        "trigger_points": trigger_points,
        "failures": failures,
        "probe_count": len(results),
        "results": results,
    }
