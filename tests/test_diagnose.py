from __future__ import annotations

from training_pipeline.diagnose import battery, extract_choice, run_diagnostics


class FakeClient:
    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.calls = 0

    def chat(self, messages, temperature: float = 0.0, max_tokens: int = 200) -> str:
        reply = self._replies[self.calls]
        self.calls += 1
        return reply


def _correct_replies(probes, open_reply: str) -> list[str]:
    return [probe.answer if probe.kind == "mc" else open_reply for probe in probes]


KAZAKH_OPEN = (
    "Көктемде күн жылынады, қар ериді. Құстар ұя салады, балалар сыртта ойнайды. "
    "Дала жасыл түске енеді."
)


def test_choice_extraction() -> None:
    assert extract_choice("B) три") == "B"
    assert extract_choice("Ответ: с") is None
    assert extract_choice("The answer is C.") == "C"


def test_all_correct_gives_no_trigger_points(identifier) -> None:
    probes = battery("kk")
    client = FakeClient(_correct_replies(probes, KAZAKH_OPEN))
    payload = run_diagnostics(client, probes, "kk", identifier, pass_threshold=0.6)
    assert payload["overall_pass_rate"] == 1.0
    assert payload["trigger_points"] == []
    assert payload["probe_count"] == len(probes)


def test_wrong_grammar_reveals_trigger_point(identifier) -> None:
    probes = battery("en")
    replies = []
    for probe in probes:
        if probe.dimension == "grammar":
            replies.append("D")
        elif probe.kind == "mc":
            replies.append(probe.answer)
        else:
            replies.append("Spring is warm and birds sing in the trees. People walk outside.")
    client = FakeClient(replies)
    payload = run_diagnostics(client, probes, "en", identifier, pass_threshold=0.6)
    assert payload["dimensions"]["grammar"] == 0.0
    trigger_dimensions = [point["dimension"] for point in payload["trigger_points"]]
    assert "grammar" in trigger_dimensions
    assert any(failure["dimension"] == "grammar" for failure in payload["failures"])


def test_open_answer_in_wrong_language_fails(identifier) -> None:
    probes = [battery("kk")[-1]]
    client = FakeClient(["Spring is warm and birds sing. People walk outside and enjoy it."])
    payload = run_diagnostics(client, probes, "kk", identifier, pass_threshold=0.6)
    result = payload["results"][0]
    assert result["passed"] is False
    assert result["detail"] in {"wrong_script", "lang:en"}


def test_client_error_is_recorded(identifier) -> None:
    class FailingClient:
        def chat(self, messages, temperature: float = 0.0, max_tokens: int = 200) -> str:
            raise RuntimeError("connection refused")

    payload = run_diagnostics(FailingClient(), battery("en")[:1], "en", identifier, 0.6)
    assert payload["results"][0]["passed"] is False
    assert payload["results"][0]["detail"].startswith("error:")
