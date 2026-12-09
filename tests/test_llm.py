from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from claimguard import llm

GEMINI = llm.Settings("gemini", "gemini-3.5-flash-lite", "test-key")
OLLAMA = llm.Settings("ollama", "gemma4:12b", "local")
MESSAGES = [{"role": "user", "content": "Assess this claim."}]


class Answer(BaseModel):
    outcome: Literal["APPROVE", "REVIEW"]
    score: int = Field(ge=0, le=100)


class OtherAnswer(BaseModel):
    outcome: str


class FakeClient:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request) -> SimpleNamespace:
        self.requests.append(request)
        message = SimpleNamespace(content=self.replies.pop(0))
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=50, total_tokens=1080)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch) -> None:
    monkeypatch.setattr(llm._throttle, "wait", lambda interval: None)


def test_valid_reply_is_parsed_and_cached(tmp_path) -> None:
    client = FakeClient('{"outcome": "REVIEW", "score": 48}')
    first = llm.complete(MESSAGES, Answer, GEMINI, client, tmp_path)
    assert first.value == Answer(outcome="REVIEW", score=48)
    assert not first.cache_hit
    assert first.usage == llm.Usage(input_tokens=1000, output_tokens=80)

    second = llm.complete(MESSAGES, Answer, GEMINI, client, tmp_path)
    assert second.cache_hit and second.value == first.value
    assert second.usage == first.usage and second.latency_ms == first.latency_ms
    assert len(client.requests) == 1


def test_invalid_reply_raises_and_is_not_cached(tmp_path) -> None:
    client = FakeClient('{"outcome": "REJECT", "score": 48}', '{"outcome": "APPROVE", "score": 5}')
    with pytest.raises(llm.InvalidReply) as raised:
        llm.complete(MESSAGES, Answer, GEMINI, client, tmp_path)
    assert "outcome" in raised.value.error and raised.value.usage.input_tokens == 1000
    assert raised.value.model == "gemini-3.5-flash-lite"
    assert list(tmp_path.iterdir()) == []

    again = llm.complete(MESSAGES, Answer, GEMINI, client, tmp_path)
    assert again.value.outcome == "APPROVE" and not again.cache_hit


def test_cache_key_depends_on_schema_messages_and_provider() -> None:
    base = llm.cache_key("gemini", llm.build_request(GEMINI, MESSAGES, Answer))
    assert base == llm.cache_key("gemini", llm.build_request(GEMINI, MESSAGES, Answer))
    assert base != llm.cache_key("gemini", llm.build_request(GEMINI, MESSAGES, OtherAnswer))
    other_messages = [{"role": "user", "content": "Assess another claim."}]
    assert base != llm.cache_key("gemini", llm.build_request(GEMINI, other_messages, Answer))
    assert base != llm.cache_key("ollama", llm.build_request(GEMINI, MESSAGES, Answer))


def test_sampling_goes_only_to_providers_that_honour_it() -> None:
    gemini = llm.build_request(GEMINI, MESSAGES, Answer)
    ollama = llm.build_request(OLLAMA, MESSAGES, Answer)
    assert "temperature" not in gemini and "seed" not in gemini
    assert (ollama["temperature"], ollama["seed"]) == (0, 42)
    assert gemini["response_format"]["json_schema"]["schema"] == Answer.model_json_schema()


def test_cost_uses_list_prices_per_million() -> None:
    usage = llm.Usage(input_tokens=2000, output_tokens=300)
    assert usage.cost_usd("gemini-3.5-flash-lite") == pytest.approx(0.00135)
    assert usage.cost_usd("gemma4:12b") is None


def test_throttle_spaces_calls(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    throttle = llm.Throttle()
    throttle.wait(5.0)
    throttle.wait(5.0)
    assert sleeps and 4.9 < sleeps[0] <= 5.0


def test_settings_never_print_the_key() -> None:
    assert "test-key" not in repr(GEMINI)


@pytest.mark.network
def test_real_provider_round_trip(tmp_path) -> None:
    result = llm.complete(
        MESSAGES + [{"role": "user", "content": "Use REVIEW, 40."}], Answer, cache_dir=tmp_path
    )
    assert result.value.outcome in ("APPROVE", "REVIEW")
