import functools
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from opentelemetry import trace

from claimguard import config

TRACE_FILE: Path = config.TRACES_PATH
tracer = trace.get_tracer("claimguard")


def setup_tracing() -> None:
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": "claimguard"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)


def _summary(value: Any) -> Any:
    if isinstance(value, list) and value and isinstance(value[0], dict):
        key = "id" if "id" in value[0] else "claim_id" if "claim_id" in value[0] else None
        if key:
            return [item[key] for item in value]
    if isinstance(value, str) and len(value) > 300:
        return value[:300] + "..."
    return value


def traced[F: Callable[[Any], dict[str, Any]]](node: str) -> Callable[[F], F]:
    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(state: dict[str, Any]) -> dict[str, Any]:
            start = time.perf_counter()
            with tracer.start_as_current_span(node) as span:
                span.set_attribute("claimguard.run_id", state.get("run_id", ""))
                span.set_attribute("claimguard.claim_id", state.get("claim_id", ""))
                out = fn(state)
                calls = out.get("llm_calls", [])
                tokens = {
                    "input": sum(c["input_tokens"] for c in calls),
                    "output": sum(c["output_tokens"] for c in calls),
                }
                cache_hit = all(c["cache_hit"] for c in calls) if calls else None
                if calls:
                    span.set_attribute("gen_ai.operation.name", "chat")
                    span.set_attribute("gen_ai.request.model", calls[-1]["model"])
                    span.set_attribute("gen_ai.usage.input_tokens", tokens["input"])
                    span.set_attribute("gen_ai.usage.output_tokens", tokens["output"])
                    span.set_attribute("claimguard.cache_hit", bool(cache_hit))
            write_line(state, node, out, start, tokens, cache_hit)
            return out

        return cast(F, wrapper)

    return decorator


def write_line(
    state: dict[str, Any],
    node: str,
    out: dict[str, Any],
    start: float,
    tokens: dict[str, int] | None = None,
    cache_hit: bool | None = None,
) -> None:
    line = {
        "run_id": state.get("run_id"),
        "node": node,
        "input_summary": {"claim_id": state.get("claim_id"), "mode": state.get("mode")},
        "output": {k: _summary(v) for k, v in out.items() if k != "facts"},
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        "tokens": tokens or {"input": 0, "output": 0},
        "cache_hit": cache_hit,
    }
    with TRACE_FILE.open("a") as f:
        f.write(json.dumps(line, default=str) + "\n")


def read_trace(run_id: str, path: Path | None = None) -> list[dict[str, Any]]:
    path = path or TRACE_FILE
    if not path.exists():
        return []
    lines = [json.loads(line) for line in path.read_text().splitlines() if line]
    return [line for line in lines if line["run_id"] == run_id]
