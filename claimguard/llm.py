import argparse
import functools
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2
from openai import DefaultHttpxClient, OpenAI
from pydantic import BaseModel, ValidationError

from claimguard import config


@dataclass(frozen=True)
class Provider:
    base_url: str
    key_env: str | None
    sampling: dict[str, Any]
    min_interval_s: float


PROVIDERS = {
    "gemini": Provider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_env="GEMINI_API_KEY",
        sampling={},
        min_interval_s=5.0,
    ),
    "ollama": Provider(
        base_url="http://localhost:11434/v1",
        key_env=None,
        sampling={"temperature": 0, "seed": config.SEED, "reasoning_effort": "none"},
        min_interval_s=0.0,
    ),
}


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    api_key: str = field(repr=False)


def load_settings() -> Settings:
    provider = os.environ.get("LLM_PROVIDER", "gemini")
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, not {provider!r}")
    key_env = PROVIDERS[provider].key_env
    api_key = os.environ.get(key_env, "") if key_env else "local"
    if not api_key:
        raise RuntimeError(f"set {key_env} in .env")
    return Settings(provider, os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite"), api_key)


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int

    def cost_usd(self, model: str) -> float | None:
        if model not in config.PRICES_PER_1M:
            return None
        price_in, price_out = config.PRICES_PER_1M[model]
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1_000_000


@dataclass(frozen=True)
class Completion[T: BaseModel]:
    value: T
    usage: Usage
    latency_ms: int
    cache_hit: bool
    cache_key: str
    model: str


class InvalidReply(Exception):
    def __init__(self, error: str, content: str, usage: Usage, latency_ms: int, model: str) -> None:
        super().__init__(error)
        self.error, self.content, self.usage = error, content, usage
        self.latency_ms, self.model = latency_ms, model


def build_request(
    settings: Settings, messages: list[dict[str, str]], schema: type[BaseModel]
) -> dict[str, Any]:
    return {
        "model": settings.model,
        "messages": messages,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": schema.model_json_schema(),
            },
        },
        **PROVIDERS[settings.provider].sampling,
    }


def cache_key(provider: str, request: dict[str, Any]) -> str:
    payload = json.dumps({"provider": provider, **request}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class Throttle:
    def __init__(self) -> None:
        self.last_call = float("-inf")

    def wait(self, interval: float) -> None:
        gap = time.monotonic() - self.last_call
        if gap < interval:
            time.sleep(interval - gap)
        self.last_call = time.monotonic()


_throttle = Throttle()


@functools.cache
def _client(provider: str, api_key: str) -> OpenAI:
    ipv4_only = httpx2.HTTPTransport(local_address="0.0.0.0")
    return OpenAI(
        base_url=PROVIDERS[provider].base_url,
        api_key=api_key,
        max_retries=5,
        timeout=120,
        http_client=DefaultHttpxClient(transport=ipv4_only),
    )


def complete[T: BaseModel](
    messages: list[dict[str, str]],
    schema: type[T],
    settings: Settings | None = None,
    client: Any = None,
    cache_dir: Path = config.LLM_CACHE_DIR,
) -> Completion[T]:
    settings = settings or load_settings()
    request = build_request(settings, messages, schema)
    key = cache_key(settings.provider, request)
    path = cache_dir / f"{key}.json"
    if path.exists():
        entry = json.loads(path.read_text())
        return Completion(
            value=schema.model_validate_json(entry["content"]),
            usage=Usage(**entry["usage"]),
            latency_ms=entry["latency_ms"],
            cache_hit=True,
            cache_key=key,
            model=settings.model,
        )

    client = client or _client(settings.provider, settings.api_key)
    _throttle.wait(PROVIDERS[settings.provider].min_interval_s)
    start = time.perf_counter()
    response = client.chat.completions.create(**request)
    latency_ms = round((time.perf_counter() - start) * 1000)
    content = response.choices[0].message.content or ""
    tokens = response.usage
    usage = Usage(tokens.prompt_tokens, tokens.total_tokens - tokens.prompt_tokens)
    try:
        value = schema.model_validate_json(content)
    except ValidationError as error:
        raise InvalidReply(str(error), content, usage, latency_ms, settings.model) from error

    cache_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "provider": settings.provider,
        "model": settings.model,
        "content": content,
        "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
        "latency_ms": latency_ms,
    }
    path.write_text(json.dumps(entry, indent=1))
    return Completion(value, usage, latency_ms, False, key, settings.model)


class _Ping(BaseModel):
    ok: bool
    word: str


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the LLM provider and the cache.")
    parser.add_argument("--ping", action="store_true", help="make one small call, twice")
    if parser.parse_args().ping:
        messages = [{"role": "user", "content": "Reply with ok=true and word='claims'."}]
        for _ in range(2):
            c = complete(messages, _Ping)
            print(
                f"{c.model}: {c.value} | tokens in {c.usage.input_tokens}, "
                f"out {c.usage.output_tokens} | {c.latency_ms} ms | cache hit: {c.cache_hit}"
            )


if __name__ == "__main__":
    main()
