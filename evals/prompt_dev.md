# Prompt development notes

All of this ran on the 40 train claims sampled with seed 42 (`evals/prompt_dev.py`), before the test split was scored. 2 of the 40 were fast-tracked, so 38 reached the LLM. On 38 claims (8 of them fraud), every number below is noisy.

## Prompt `ca8989127ece` (frozen)

- 38 LLM calls: 0 invalid replies, 0 retries, 0 fallbacks.
- Citations: 20 kept, 0 dropped. 22 of 38 claims cited no passage; their reasons rest on claim facts, flags or the model score.
- 3 or 4 reasons per claim. About 1,570 input and 164 output tokens per call.
- Outcomes: 29 APPROVE (2 fraud), 9 REVIEW (5 fraud), 2 ESCALATE_SIU (1 fraud).
- **The LLM adopts the classifier's score.** Its score equalled the model score on 31 of 38 claims and was never lower (mean gap +1.1), so the bound `max(LLM, model − 15)` never had to act.

## Experiment: hide the model score from the LLM

Anchoring was the likely cause, so the same 38 claims were rerun with the model score block left out of the prompt and the system prompt's model-score rule removed. Code still applied `max(LLM, model − 15)`.

| | Model score shown | Model score hidden |
|---|---|---|
| LLM score equals the model score | 31 / 38 | 3 / 38 |
| ROC-AUC of the fraud score | 0.877 (the classifier's own) | 0.760 (the LLM alone: 0.704) |
| APPROVE / REVIEW / ESCALATE_SIU | 29 / 9 / 2 | 25 / 15 / 0 |
| Fraud inside APPROVE | 2 of 29 | 2 of 25 |

Without the model score, the LLM ranks claims worse than the classifier. The data has one real signal (`incident_severity == "Major Damage"`), and the classifier captures it exactly. Through `max()`, the LLM's own judgement mostly raised non-fraud claims into REVIEW, and it never reached ESCALATE_SIU.

**Decision:** keep the model score in the evidence and freeze prompt `ca8989127ece`. This is ADR 0003 as written: the classifier sets the number, and the LLM explains it with the evidence and can raise it but not overrule it.
