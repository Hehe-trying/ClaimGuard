# ClaimGuard

An agent that triages auto-insurance claims: it decides whether a claim can be paid straight away, needs an adjuster's review, or should go to fraud investigators. It never denies a claim.

## Language

### Claims and outcomes

**Claim**:
A policyholder's request for payment after one auto incident.
_Avoid_: case, row, record

**Triage**:
Routing a claim to exactly one of APPROVE, REVIEW or ESCALATE_SIU.
_Avoid_: adjudication, classification, decisioning

**APPROVE**:
The claim can be paid without further scrutiny (straight-through processing).
_Avoid_: accept, pass, auto-pay

**REVIEW**:
The claim needs an adjuster's desk review before it is paid or escalated.
_Avoid_: manual review, hold, pending

**ESCALATE_SIU**:
The claim is referred to the SIU for investigation. This is not a denial.
_Avoid_: REJECT, REFER_SIU, deny, decline, fraud

**Triage outcome**:
The APPROVE, REVIEW or ESCALATE_SIU that the guardrails derive for a claim; the only thing the graph routes on.
_Avoid_: verdict, final verdict, decision

**Resolution**:
Where a claim ends up: APPROVE or ESCALATE_SIU, taken either straight from the triage outcome or from the adjuster's review decision.
_Avoid_: final status, verdict

**Fast-track**:
An APPROVE decided without the LLM, for a small claim with no red flags and a low model score.
_Avoid_: auto-approve, short-circuit, hard verdict

**Integrity failure**:
A claim record whose facts contradict each other, such as an incident before the policy began. It goes to REVIEW without the LLM.
_Avoid_: invalid claim, hard verdict, validation error

**Pending review**:
A claim paused in REVIEW, waiting for an adjuster's review decision.
_Avoid_: queue item, interrupt, open thread

**New claim**:
A claim filed through the intake form, not taken from the dataset.
_Avoid_: submission, ticket

**Claim status**:
What the policyholder sees: Received, Approved or In review. An SIU referral shows as In review.
_Avoid_: verdict

**Decided**:
A claim with a resolution.
_Avoid_: settled (in insurance, settled means paid), closed

**Referral packet**:
What an ESCALATE_SIU hands to the SIU: the red flags, the reasons, the cited policy passages and the similar claims.
_Avoid_: case file, report

### People

**Policyholder**:
The insured person who files a claim and follows its claim status.
_Avoid_: user, customer, claimant

**Adjuster**:
The insurer's claims handler who performs a REVIEW.
_Avoid_: reviewer, human, operator

**Review decision**:
The adjuster's choice for a claim in REVIEW: APPROVE or ESCALATE_SIU, always with a note.
_Avoid_: verdict, approval, resume value

**SIU**:
Special Investigations Unit: the insurer's team that investigates suspected fraud. Only the SIU, after investigating, can conclude a claim is fraudulent.
_Avoid_: fraud team

### Evidence

**Claim facts**:
The allow-listed details of the incident, the policy's cover and the vehicle. The agent reasons over these and nothing else.
_Avoid_: features, columns, inputs

**Excluded attribute**:
A detail about the insured person, or a proxy for one (sex, age, tenure, education, occupation, relationship, location, wealth, hobbies), that the agent never sees.
_Avoid_: sensitive feature

**Evidence**:
Everything shown about a claim besides its facts: red flags, the model score, policy passages and similar claims. It is always shown before the assessment.
_Avoid_: context, signals, features

**Red flag**:
A rule that fired on a claim: a sign the claim needs closer scrutiny, never proof of fraud.
_Avoid_: fired rule, fraud indicator, alert

**Past claim**:
A claim whose outcome is already known.
_Avoid_: historical record, training example

**Similar claim**:
A past claim that resembles the claim being triaged, shown with its known outcome.
_Avoid_: neighbour, precedent, match

**Assessment**:
The LLM's validated view of a claim: a proposed outcome, a fraud score, reasons, coverage notes and the policy passages it cites. Guardrails may override it.
_Avoid_: verdict, LLM decision, prediction

**Coverage note**:
A remark that a policy passage may exclude or limit cover for the claim. It informs people and never changes the triage outcome.
_Avoid_: exclusion flag, coverage red flag

### Scores

**Model score**:
The trained classifier's calibrated estimate, from 0 to 100, of how often past claims like this one were fraud.
_Avoid_: ML score, risk score, probability

**Fraud score**:
The bounded 0–100 score from which the triage outcome is derived. Code computes it from the assessment's score and the model score; the LLM never sets it directly.
_Avoid_: final score, risk score, rule score

### Policy wording

**Policy document**:
The wording of one personal auto policy: one per policy state in the data (OH, IL, IN), plus the ISO standard form.
_Avoid_: motor policy wording, PDF

**Policy state**:
The state where the policy was issued. It decides which policy document governs the claim and is never used as evidence.
_Avoid_: jurisdiction, state

**Policy passage**:
A short, citable excerpt of a policy document: one or more whole clauses under their heading, identified by document, page and position.
_Avoid_: clause, chunk, snippet
