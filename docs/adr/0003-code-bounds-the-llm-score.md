# Code bounds the LLM's score

The triage outcome comes from a fraud score that code computes as `max(LLM score, model score − 15)`. Fixed bands map that score to an outcome: under 35 is APPROVE, 35–69 is REVIEW, and 70 or more is ESCALATE_SIU. The bands were set before any eval run and were never tuned on the test split. The LLM can raise a claim's risk freely, but it can lower the calibrated classifier's score by at most 15 points. A failed assessment forces REVIEW and never falls through to a band. The LLM's job is to weigh the evidence and explain it, not to overrule a validated number. Red flags explain a claim but carry no points.

## Consequences

Claims the model scores near 60 always reach an adjuster, so at least about a quarter of claims go to REVIEW. In practice these are Major Damage claims, 63% of which are fraud on train. ESCALATE_SIU will be rare, which matches real SIU referral rates.
