import httpx2
import openai

from claimguard import llm

INVALID = "invalid"
API_ERROR = "api_error"
PASSAGE = "test-in-doc:p004:k01"


def reply(score: int, outcome: str = "REVIEW", cited: list[str] | None = None) -> dict:
    return {
        "proposed_outcome": outcome,
        "fraud_score": score,
        "reasons": ["Major damage on a large claim."],
        "cited_passage_ids": [PASSAGE] if cited is None else cited,
        "coverage_notes": [],
    }


class FakeLLM:
    def __init__(self, *script: dict | str) -> None:
        self.script = list(script)
        self.messages: list[list[dict[str, str]]] = []

    def __call__(self, messages, schema):
        self.messages.append(messages)
        step = self.script.pop(0)
        usage = llm.Usage(input_tokens=1200, output_tokens=90)
        if step == INVALID:
            raise llm.InvalidReply("fraud_score: must be at most 100", "{}", usage, 800, "fake")
        if step == API_ERROR:
            raise openai.APIConnectionError(request=httpx2.Request("POST", "http://test"))
        return llm.Completion(schema.model_validate(step), usage, 800, False, "key", "fake")
