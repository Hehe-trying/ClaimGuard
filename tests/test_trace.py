import pytest
from opentelemetry import trace as otel
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from claimguard import trace

_exporter = InMemorySpanExporter()


@pytest.fixture(scope="module", autouse=True)
def span_recorder() -> None:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(_exporter))
    otel.set_tracer_provider(provider)


@pytest.fixture(autouse=True)
def trace_file(tmp_path, monkeypatch):
    path = tmp_path / "traces.jsonl"
    monkeypatch.setattr(trace, "TRACE_FILE", path)
    _exporter.clear()
    return path


CALL = {"model": "m", "input_tokens": 900, "output_tokens": 70, "latency_ms": 5, "cache_hit": False}


def test_a_node_writes_one_line_and_one_span(trace_file) -> None:
    @trace.traced("assess")
    def assess(state):
        return {"attempts": 1, "llm_calls": [CALL], "facts": {"secret": "x"}}

    out = assess({"run_id": "r1", "claim_id": "C0001", "mode": "agent"})
    assert out["attempts"] == 1

    [line] = trace.read_trace("r1", trace_file)
    assert line["node"] == "assess" and line["input_summary"]["claim_id"] == "C0001"
    assert line["tokens"] == {"input": 900, "output": 70} and line["cache_hit"] is False
    assert "facts" not in line["output"]

    [span] = _exporter.get_finished_spans()
    assert span.name == "assess"
    assert span.attributes["gen_ai.usage.input_tokens"] == 900
    assert span.attributes["claimguard.run_id"] == "r1"


def test_records_become_ids_and_nodes_without_llm_calls_have_no_cache_flag(trace_file) -> None:
    @trace.traced("retrieve_policy")
    def retrieve(state):
        return {"policy_passages": [{"id": "a", "text": "long"}, {"id": "b", "text": "long"}]}

    retrieve({"run_id": "r2"})
    [line] = trace.read_trace("r2", trace_file)
    assert line["output"]["policy_passages"] == ["a", "b"]
    assert line["cache_hit"] is None and line["tokens"] == {"input": 0, "output": 0}
