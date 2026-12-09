import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from api import main
from claimguard import data, intake, service, trace
from claimguard.graph import Deps
from claimguard.records import RecordStore
from tests.fakes import FakeLLM, new_claim, reply

NOTE = "Repair estimate and police report on file."


@pytest.fixture
def client(make_row, passages, similar_claims, form_options, tmp_path, monkeypatch):
    rows = {
        "C0123": make_row(),
        "C0456": make_row(claim_id="C0456", incident_severity="Minor Damage"),
    }

    real_load_claim = service.load_claim

    def load_claim(claim_id, records=None):
        if claim_id.startswith("N"):
            return real_load_claim(claim_id, records)
        if claim_id not in rows:
            raise service.ClaimNotFound(f"no claim has id {claim_id!r}")
        return data.claim_facts(rows[claim_id]), "IN"

    monkeypatch.setattr(service, "load_claim", load_claim)
    monkeypatch.setattr(intake, "form_options", lambda *args, **kwargs: form_options)
    monkeypatch.setattr(trace, "TRACE_FILE", tmp_path / "traces.jsonl")

    def complete(messages, schema):
        minor = "Minor Damage" in messages[1]["content"]
        return FakeLLM(reply(12, "APPROVE", cited=[]) if minor else reply(55))(messages, schema)

    deps = Deps(
        model_score=lambda facts: 30,
        retrieve=lambda facts, flags, state: passages,
        find_similar=lambda facts, claim_id: similar_claims,
        complete=complete,
        data_sha256="0" * 64,
    )
    saver = InMemorySaver()
    main.app.dependency_overrides[main.backend] = lambda: main.Backend(
        saver, RecordStore(tmp_path / "r.sqlite"), deps
    )
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def test_health(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and len(body["prompt_version"]) == 12


def test_review_round_trip_over_http(client) -> None:
    paused = client.post("/claims/C0123/triage")
    assert paused.status_code == 202
    thread_id = paused.json()["thread_id"]
    assert paused.json()["pending_review"] and paused.json()["resolution"] is None

    again = client.post("/claims/C0123/triage")
    assert again.status_code == 202 and again.json()["thread_id"] == thread_id

    [listed] = client.get("/reviews").json()
    assert (listed["thread_id"], listed["claim_id"]) == (thread_id, "C0123")
    review = client.get(f"/reviews/{thread_id}").json()
    assert list(review["review_payload"]) == ["claim_id", "summary", "evidence", "assessment"]

    done = client.post(f"/reviews/{thread_id}", json={"decision": "APPROVE", "note": NOTE})
    assert done.status_code == 200
    assert done.json()["resolution"] == "APPROVE"
    assert done.json()["review_decision"]["note"] == NOTE
    assert client.get("/reviews").json() == []


def test_an_approved_claim_answers_200(client) -> None:
    response = client.post("/claims/C0456/triage")
    assert response.status_code == 200 and response.json()["resolution"] == "APPROVE"


def test_errors_map_to_status_codes(client) -> None:
    decision = {"decision": "APPROVE", "note": NOTE}
    assert client.post("/claims/C9999/triage").status_code == 404
    assert client.get("/reviews/no-such-thread").status_code == 404
    assert client.post("/reviews/no-such-thread", json=decision).status_code == 404

    thread_id = client.post("/claims/C0123/triage").json()["thread_id"]
    assert client.post(f"/reviews/{thread_id}", json={"decision": "APPROVE"}).status_code == 422
    assert client.post(f"/reviews/{thread_id}", json={**decision, "note": " "}).status_code == 422
    assert client.post(f"/reviews/{thread_id}", json=decision).status_code == 200
    second = client.post(f"/reviews/{thread_id}", json=decision)
    assert second.status_code == 409 and "no pending review" in second.json()["detail"]
    assert client.get(f"/reviews/{thread_id}").status_code == 409


def test_form_options_are_not_a_claim_id(client) -> None:
    response = client.get("/claims/form-options")
    assert response.status_code == 200 and "OH" in response.json()["policy_state"]


def test_file_a_claim_over_http(client) -> None:
    filed = client.post("/claims", json=new_claim(incident_severity="Minor Damage"))
    assert filed.status_code == 201
    assert filed.json()["claim_id"] == "N0001" and filed.json()["status"] == "Approved"
    assert client.get("/claims/N0001/status").json() == filed.json()
    assert client.get("/claims").json()["claims"][0]["source"] == "new"
    facts = client.get("/claims/N0001").json()["facts"]
    assert facts["total_claim_amount"] == (
        facts["injury_claim"] + facts["property_claim"] + facts["vehicle_claim"]
    )


@pytest.mark.parametrize(
    "payload",
    [
        new_claim(policy_state="TX"),
        new_claim(incident_date="2999-01-01"),
        {k: v for k, v in new_claim().items() if k != "auto_make"},
    ],
)
def test_a_bad_claim_is_422(client, payload) -> None:
    assert client.post("/claims", json=payload).status_code == 422


def test_filters_over_http(client) -> None:
    client.post("/claims/C0123/triage")
    client.post("/claims/C0456/triage")
    pending = client.get("/claims", params={"status": "pending"}).json()
    assert [c["claim_id"] for c in pending["claims"]] == ["C0123"]
    assert pending["counts"]["decided"] == 1
    blank = client.get("/claims?status=&severity=&q=")
    assert blank.status_code == 200 and len(blank.json()["claims"]) == 2


def test_record_and_status_404s(client) -> None:
    client.post("/claims/C0123/triage")
    assert len(client.get("/claims/C0123").json()["runs"]) == 1
    assert client.get("/claims/C9999").status_code == 404
    assert client.get("/claims/N0042/status").status_code == 404
