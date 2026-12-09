# ClaimGuard

An agent that triages auto-insurance claims as **APPROVE**, **REVIEW** or **ESCALATE_SIU**, explains why with cited policy passages, and pauses REVIEW claims for an adjuster. It never denies a claim.

Results on 200 held-out test claims ([full results](evals/results.md)):

| | rules only | model only | agent |
|---|---|---|---|
| F1, REVIEW or ESCALATE_SIU counted as fraud | 0.53 (0.42–0.64) | 0.58 (0.47–0.69) | 0.57 (0.46–0.68) |
| ROC-AUC of the score | 0.71 | 0.74 | 0.73 |
| ESCALATE_SIU precision | n/a (can't escalate) | n/a (can't escalate) | 0.42 (5 of 12) |
| Fraud rate inside APPROVE | 12% | 12% | 12% |
| Mean latency / list-price cost per claim | 1 ms / $0 | 1 ms / $0 | 1.5 s / $0.00082 |

The intervals overlap: on this dataset the three modes are indistinguishable at catching fraud, and the [results](evals/results.md) open by saying why. The agent's value here is what it adds around the number: escalations with reasons, 113 of 113 citations valid, a review payload and a referral packet. Policy retrieval scored hit@3 0.933 and MRR 0.866 on 15 held-out questions.

## Walkthrough

After the setup in [How to run it](#how-to-run-it), four commands show an approval and a review round trip. Both claims are from the test split, picked after it was scored. The outputs below are from this repo's run; on a fresh clone the LLM is called again and may word the reasons differently.

1. **An approval.** `uv run python run.py --claim C0006` prints the outcome and the scores:
   ```
   claim C0006 (agent mode): APPROVE, decided by agent
   fraud score 10 | model score 10 | LLM score 10
   ```
   Then the LLM's reasons, the two policy passages it cites by id (`iso-pp0001-0918:p008:k03` and `oa-in-pap-0620:p016:k05`), a coverage note, and the call's tokens and latency.
2. **A review that pauses.** `uv run python run.py --claim C0413` gives REVIEW at a fraud score of 57, with one red flag (major damage) and three cited passages. The graph stops at `interrupt()`, saves its state to `.checkpoints/claimguard.sqlite`, and prints the thread id.
3. **The queue, from another process.** `uv run python run.py --list-pending` reads the paused claim back from the checkpoint, with its thread id and scores.
4. **The adjuster decides.** `uv run python run.py --resume <thread_id> --decision escalate_siu --note "Estimate is double the damage in the photos"` resumes the graph with the decision. The resolution is ESCALATE_SIU, and the SIU gets a referral packet with the claim, why it was referred, the red flags, the cited passages with their pages, coverage notes, similar past claims, and what the agent couldn't see. `--list-pending` then shows 0 pending reviews.

## The problem

Claim triage is document-heavy work: an adjuster reads the claim, checks it against the policy wording, and decides whether to pay it, look closer, or refer it to the special investigations unit (SIU). Insurers don't auto-deny on suspicion. Fraud indicators "only 'indicate' the need for further investigation" (NICB), so a suspicious claim goes to a person. ClaimGuard does the reading: it gathers the evidence, proposes an outcome with reasons, and leaves every judgement call to an adjuster.

## Architecture

```mermaid
graph TD
    start([claim]) --> red_flags
    red_flags -.->|agent mode| retrieve_policy
    red_flags -.->|APPROVE: fast-track, or rules/model mode| done([end])
    red_flags -.->|REVIEW: integrity failure, or rules/model mode| queue_review
    retrieve_policy --> similar_claims --> assess
    assess -.->|invalid reply or API error: up to 2 retries| assess
    assess -.-> guardrails
    guardrails -.->|APPROVE| done
    guardrails -.->|REVIEW| queue_review
    guardrails -.->|ESCALATE_SIU| referral
    queue_review --> human_review
    human_review -.->|adjuster approves| done
    human_review -.->|adjuster escalates| referral
    referral --> done
```

The edges come from LangGraph's own `get_graph().draw_mermaid()`. The labels were added by hand.

| Node | What it does |
|---|---|
| `red_flags` | Runs the red-flag rules, the classifier's model score and the integrity checks. It ends a claim early on an integrity failure (REVIEW) or a fast-track (APPROVE), and decides every claim in the `rules` and `model` baselines. |
| `retrieve_policy` | The top 3 passages from the claim's policy-state document plus the ISO standard form, from a Chroma index of 581 clause-level passages. |
| `similar_claims` | The 5 most similar train claims of the same severity, with their known outcomes. Never the claim itself, never a test claim. |
| `assess` | The LLM reads the evidence and returns an assessment as schema-checked JSON. A conditional edge retries it. |
| `guardrails` | Code computes the fraud score, checks the citations and derives the triage outcome from fixed bands. |
| `queue_review`, `human_review` | REVIEW pauses with LangGraph's `interrupt()` until an adjuster's review decision resumes it, possibly from another process. |
| `referral` | Builds the referral packet for the SIU. |

Who writes what:

| Written by | Fields |
|---|---|
| The LLM (`Assessment`) | `proposed_outcome`, `fraud_score`, `reasons`, `cited_passage_ids`, `coverage_notes` |
| Code | red flags, model score, integrity checks, fast-track; the bounded fraud score, the triage outcome and the checked citations (`TriageResult`); the provenance: model, prompt hash, thresholds version, data hash |
| A template | the claim narrative the LLM reads (`data.build_narrative`) |
| The adjuster | the review decision: APPROVE or ESCALATE_SIU, always with a note |

Every source of evidence becomes an `EvidenceBlock` in a fixed order (claim facts, red flags, model score, policy passages, similar claims). One list of blocks feeds the prompt, the adjuster's review payload and the referral packet, so the adjuster sees exactly what the LLM saw. The review payload shows the evidence first and the assessment last.

## Results

[`evals/results.md`](evals/results.md) holds every number with 95% bootstrap intervals: precision, recall and F1 two ways, ROC-AUC and PR-AUC, the outcome mix, latency and cost, the agent's retry, fallback and citation rates, retrieval scores, and a fairness smoke test by sex and age band. It starts with what this data can and can't show. The short version: the dataset's one real signal is `incident_severity == "Major Damage"` (63% fraud on train, against 11% otherwise). The classifier captures it, and during prompt development the LLM adopted the classifier's score on 31 of 38 claims. A variant that hid the model score from the LLM ranked claims worse (fraud-score AUC 0.760 against 0.877 on the same train claims), so the frozen prompt keeps it ([`evals/prompt_dev.md`](evals/prompt_dev.md)).

The agent row comes from the one scored run, made before a fix to similar-claim search: claims with identical situations tie exactly, and Chroma returned them in an order that changed between runs. Ties now break by claim id. The current code shows the LLM different, equally similar past claims for 70 of the 200 test claims, so re-running the agent needs 70 new LLM calls and could move its numbers. The rules and model rows don't use similar claims.

## Design choices

- **The agent never denies a claim** ([ADR 0001](docs/adr/0001-the-agent-never-denies-a-claim.md)). The worst outcome is a referral to people who investigate.
- **It sees only an allow-list of claim facts** ([ADR 0002](docs/adr/0002-the-agent-sees-only-an-allow-list-of-claim-facts.md)): 22 columns about the incident, the amounts, the cover and the vehicle. Sex, age, occupation, education, hobbies, relationship, wealth and location columns never reach the rules, the classifier, the similar claims or the prompt. A test checks that none of their values appears in the prompt.
- **Code bounds the LLM's score** ([ADR 0003](docs/adr/0003-code-bounds-the-llm-score.md)): fraud score = max(LLM score, model score − 15). Bands are fixed: under 35 APPROVE, 35–69 REVIEW, 70 and over ESCALATE_SIU. The LLM can raise a claim's risk freely but can lower the calibrated classifier's score by at most 15 points.
- **MCP can't submit review decisions** ([ADR 0004](docs/adr/0004-mcp-cannot-submit-review-decisions.md)). A review decision comes from an adjuster, not from another agent.
- **Red flags indicate; they don't prove.** They explain a claim and carry no points. Each rule cites its source, or says it is this dataset's own heuristic.
- **The narrative is a template, not LLM-written**, so the LLM can't drop or invent a fact before it reasons.
- **Retrieval was tuned on a dev set, and the held-out set was scored once.** Clause-level chunking with overlapping windows for run-on clauses reached MRR 0.933 on 20 dev questions. The 15 held-out questions were scored once, in the eval.
- **No test-set leakage.** The prompt was developed on 40 train claims. Similar claims come only from the train split. The test split was scored once, after the prompt, thresholds and classifier were frozen.

## Guardrails and failure handling

- **Invalid LLM output:** the reply must match the `Assessment` JSON schema and is validated with Pydantic. An invalid reply is never cached. The validation error is fed back, with up to 2 retries, and then the claim falls back to REVIEW. A fallback never falls through to a band.
- **API failures:** the `openai` SDK retries rate limits and server errors with backoff. If those retries fail too, the graph's retries take over, and then the fallback. The eval stops rather than count an API-caused fallback as a REVIEW.
- **Only the LLM path can reach ESCALATE_SIU.** Without an assessment, the top band is REVIEW, so a referral always comes with reasons that cite the evidence. The graph has no edge from an early exit to the referral packet.
- **Citations are checked:** a cited passage id that wasn't retrieved is dropped and logged.
- **Integrity failures go to REVIEW without the LLM:** an incident before the policy began, amounts that don't add up, or negative amounts.
- **Every override is logged** with its before and after values.
- **Fail loudly:** every index, cache and fitted model records what built it (model name, settings, input hashes), and rebuilds or raises on a mismatch.
- **Review guards:** resuming an unknown thread or an already-resolved review raises an error; LangGraph checks neither itself. Triaging a claim with a pending review returns that review instead of starting a second one.
- **Tracing:** every node writes one line to `traces.jsonl` (run id, latency, tokens, cache hit) and one OpenTelemetry span with GenAI attributes. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to send the spans to any OTLP collector.

## How to run it

You need [uv](https://docs.astral.sh/uv/) and a free [Gemini API key](https://aistudio.google.com/apikey); no card is required. Ollama works as a local backup (`LLM_PROVIDER=ollama`, `LLM_MODEL=gemma4:12b`).

```sh
uv sync                                    # installs Python 3.13 and the locked packages
cp .env.example .env                       # then set GEMINI_API_KEY in .env
uv run python -m claimguard.data --download --split    # the claims CSV, hash-checked; 800/200 split
```

The four policy documents aren't redistributable, and two of the sites forbid automated downloads, so download them by hand into `data/policies/`, named as below. The build checks each file's sha256 against [`data/policies/sources.json`](data/policies/sources.json).

| Save as | Document |
|---|---|
| `sf-oh-9835c.pdf` | [State Farm Personal Car Policy Booklet, Ohio](https://www.statefarm.com/content/dam/sf-library/en-us/pca-endorsement/auto/9835C.pdf) |
| `eq-il-pap-0819.pdf` | [Equity Insurance Personal Automobile Policy, Illinois](https://www.bluefireinsurance.com/wp-content/uploads/2021/02/EIL-PAP-08012019_v09_w-signatures_clean.pdf) |
| `oa-in-pap-0620.pdf` | [Old American Indemnity Personal Auto Policy, Indiana](https://www.bluefireinsurance.com/wp-content/uploads/2021/02/OIN-PAP-06-20.pdf) |
| `iso-pp0001-0918.pdf` | [ISO Personal Auto Policy, the multistate standard form](https://www.hagerty.com/EDocs/Download?id=5141051) |

```sh
uv run python -m claimguard.classifier --fit   # the logistic-regression classifier
uv run python -m claimguard.rag --build        # the policy index (downloads the embedding model once)
uv run python -m claimguard.similar --build    # the similar-claims index, train split only

uv run python run.py --claim C0828                 # triage one claim (agent mode)
uv run python run.py --claim C0828 --mode rules    # the rules-only or model-only baseline
uv run python run.py --list-pending                # claims waiting for an adjuster
uv run python run.py --backfill-records            # copy earlier checkpointed runs into the record store
uv run python run.py --resume <thread_id> --decision approve --note "Damage matches the estimate."

uv run python -m evals.run_eval                    # the eval: writes evals/results.md
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -q   # the check
```

After the first build, `HF_HUB_OFFLINE=1` in `.env` loads the embedding model from the local cache.

The `rules` and `model` numbers reproduce exactly (seed 42 everywhere). The agent's numbers will vary a little on a fresh run: Gemini 3.5 Flash-Lite ignores temperature and seed, and this repo's reruns were repeatable only because valid replies are cached under `.cache/llm/` (but see the note on similar-claim ties under [Results](#results)). The eval uses about 185 LLM calls, which fits in one day of the free tier at the throttled rate of 12 calls a minute.

pip users: `uv export --format requirements.txt --no-hashes > requirements.txt`, then `pip install -r requirements.txt` in a Python 3.13 virtual environment.

## API

`uv run uvicorn api.main:app --reload` serves a thin FastAPI layer over the same service functions as the CLI. Interactive docs are at http://127.0.0.1:8000/docs.

| Endpoint | Answers |
|---|---|
| `POST /claims/{claim_id}/triage?mode=agent` | 200 with the result, or 202 with a `thread_id` when the claim pauses for review. Triaging a claim with a pending review returns that review. |
| `GET /reviews` | The pending reviews, oldest first. |
| `GET /reviews/{thread_id}` | One pending review, with the payload the adjuster reads: the evidence first, the assessment last. |
| `POST /reviews/{thread_id}` | Takes `{"decision": "APPROVE" \| "ESCALATE_SIU", "note": "..."}` and returns the resolution. |
| `GET /claims/form-options` | The allowed values and ranges for the claim form. |
| `POST /claims` | Files a new claim and triages it. Answers 201 with the policyholder's view (id, time, status), or 422 for a bad value. |
| `GET /claims/{claim_id}/status` | The policyholder's view of a claim. |
| `GET /claims` | One row per claim, newest first, with counts by status (`received`, `pending` or `decided`). Filters: `status`, `resolution`, `decided_by`, `severity`, `state`, `source`, `q`, `received_from`, `received_to`. A blank value means no filter. |
| `GET /claims/{claim_id}` | The adjuster's record of a claim: the facts, every run and the latest run's evidence and assessment. |
| `GET /health` | The prompt version and thresholds version in use. |

Every triage run from the CLI, the API and the MCP server is also written to a record store, `.records/claimguard.sqlite`, which feeds the claim list (the evals write nothing). New claims are kept there too. Delete `.records/` only together with `.checkpoints/`, or run `uv run python run.py --backfill-records` before filing new claims.

An unknown claim or thread answers 404. A decision on a review that isn't pending (it never paused, or it was already resolved) answers 409, because LangGraph would otherwise drop it silently. A decision without a note answers 422.

```sh
curl -X POST localhost:8000/claims/C0828/triage                    # 202: paused for review
curl -X POST localhost:8000/reviews/<thread_id> -H 'content-type: application/json' \
     -d '{"decision": "APPROVE", "note": "Repair estimate matches the damage."}'
```

The API has no authentication; see the limitations. Run it with one worker: the SQLite checkpointer is shared across threads behind a lock, not across processes.

## MCP

`mcp_server/server.py` exposes ClaimGuard to an AI client over the Model Context Protocol (the official `mcp` SDK v2, `MCPServer`). Each tool is a thin wrapper over the same functions the CLI and API use, and each call is traced.

| Tool | What it does |
|---|---|
| `search_policy(query, policy_state=None)` | The 3 best-matching policy passages, with ids. Read-only. |
| `find_similar_claims(claim_id)` | The 5 most similar train claims of the same severity, with their outcomes. Read-only. |
| `triage_claim(claim_id)` | Triages a claim. A REVIEW pauses in the same queue the CLI and API use. |
| `list_pending_reviews()` | Claims waiting for an adjuster. Read-only. |

There is no tool to submit a review decision ([ADR 0004](docs/adr/0004-mcp-cannot-submit-review-decisions.md)): an AI client can triage a claim and see what's pending, but only a person resolves a review.

Claude Code, from the repo folder:

```sh
claude mcp add --transport stdio --scope local claimguard -- "$PWD/.venv/bin/python" "$PWD/mcp_server/server.py"
claude mcp list            # should show claimguard as connected; /mcp in a session lists the tools
```

Claude Desktop: add this to `~/Library/Application Support/Claude/claude_desktop_config.json` (Settings, Developer, Edit Config), with absolute paths, then quit and reopen the app:

```json
{
  "mcpServers": {
    "claimguard": {
      "command": "/ABS/PATH/TO/ClaimGuard/.venv/bin/python",
      "args": ["/ABS/PATH/TO/ClaimGuard/mcp_server/server.py"]
    }
  }
}
```

The project is installed into its own virtual environment by `uv sync`, so the server finds `claimguard` from any working directory. The Gemini key is read from the repo's `.env`, not from the host's environment.

## Dashboard

`dashboard/` is a Next.js app with two sides and no login. It reads from the API, so start that first:

```sh
uv run uvicorn api.main:app                    # the API, on port 8000
cd dashboard && npm ci && npm run dev          # the dashboard, on http://localhost:3000
```

`/` lets you pick a side.

**Policyholder**
- `/claim/new` is the claim form. Its dropdowns come from the API, the model list follows the make, and the total updates as you type. A filed claim is triaged straight away.
- `/claim/<id>` shows the claim's status: Received, Approved or In review. An SIU referral shows as In review, and no scores or reasons are shown. A box on `/claim` looks up another claim by id.

**Adjuster**
- `/adjuster` lists every claim, one row per claim, with counts by status. The filters (status, resolution, decided by, severity, state, source, claim id and a date range) are URL parameters set by a plain GET form, so a filtered view is a shareable link. A box triages any claim by id, a dataset claim or a new one.
- `/adjuster/claims/<id>` is the record of one claim: the facts, every run, the evidence and assessment, and the adjuster's note.
- `/adjuster/reviews` is the REVIEW queue. `/adjuster/reviews/<thread_id>` shows the evidence in the order the LLM saw it, then the agent's assessment, then Approve and Escalate to SIU buttons that need a note. There is no deny button.

Pages render on the server and read the API on every request. The forms post to Next.js route handlers that forward to the API, so the browser only talks to the dashboard and the API needs no CORS setup. Set `CLAIMGUARD_API_URL` if the API isn't at `http://127.0.0.1:8000`.

## Limitations and next steps

- **The dataset is synthetic, and its one real signal is severity.** No model or prompt can show much on it beyond Major Damage, and 200 test claims give wide intervals.
- **Most real fraud indicators can't be checked:** there's no claim history, no report timing, no statements, photos or repair documents. The prompt tells the LLM so, and the referral packet lists them as not available.
- **Fairness can only be smoke-tested:** there's no race or ethnicity column, so only sex and age can be sliced, on 200 claims.
- **A hosted LLM means claim text leaves the machine.** On Gemini's free tier, Google may use prompts to improve its products. The Ollama backup keeps everything local.
- **The checkpointer is single-node SQLite;** production would use Postgres.
- **The API and the dashboard have no authentication, on either side.** Anyone who can reach either one can file a claim, read every claim and submit a review decision.
- **A claim can't be edited or deleted** once it is filed.
- **New claims stay out of the eval and the similar-claims index.** They never enter the train or test split, so the numbers above don't move.
- **The LLM mostly restates the classifier's score.** That's acceptable under ADR 0003, but its value here is explanation, not discrimination.
- **Next steps:** a cross-encoder reranker (+0.036 dev MRR when measured during research), and a learning loop that feeds SIU outcomes back in as past claims.
- `langchain-core` is installed only because LangGraph depends on it. The code imports nothing from it and calls the LLM through the `openai` SDK directly.

## To do: a learning loop from SIU outcomes

Not built yet, on purpose. A decided claim records what was decided, not whether it was fraud, so retraining on ClaimGuard's own decisions would teach the classifier to copy itself, and the adjusters who saw its score.

- [ ] **Record the real label.** When the SIU finishes investigating an escalated claim, store its finding: fraud confirmed or not. That is the only true fraud label the system ever gets.
- [ ] **Leave approved claims unlabelled.** Nobody investigates them, so counting them as honest would teach the model that "approved" means "not fraud" (the selective-labels problem).
- [ ] **Retrain by hand on a fixed schedule.** Fit a candidate on the train split plus the labelled claims, score it and the current model on the same frozen test claims, and switch only if the candidate isn't worse.
- [ ] **Version every model.** Record the model version in each triage result, and keep the previous model for rollback.
- [ ] **Monitor between retrains:** how often adjusters overrule the agent, the outcome mix, and whether model scores drift.

## To do: the next project, ClaimGuard Intake

Claude, an AI assistant, chose this project. It listed the AI-engineering topics ClaimGuard doesn't cover, then picked one project that covers them. I, a human, have started building it.

ClaimGuard triages a claim that already exists. Intake is the step before it: a policyholder reports an accident in a chat, uploads damage photos, a repair estimate and a police report, and asks what their policy covers. The agent builds the claim record and sends it to ClaimGuard's MCP server for triage. An adjuster still makes the decision.

- [ ] **Platform:** async FastAPI, Postgres with pgvector, Redis and a job queue, Docker Compose, logins for policyholders and adjusters, and an audit log.
- [ ] **Document AI:** generated repair estimates and police reports, OCR and layout parsing, field extraction scored field by field, and redaction of personal data.
- [ ] **Damage photos:** fine-tune a small vision model in PyTorch (transfer learning, augmentation, Grad-CAM, runs tracked in MLflow), then compare it with a vision-language model on the same photos.
- [ ] **Fraud model v2:** LightGBM against logistic regression on a larger claims dataset, with Optuna tuning, SHAP explanations, a threshold set by cost, a model registry and drift monitoring, plus a repair-cost regression.
- [ ] **Coverage questions:** hybrid search, reranking and query rewriting over the policies, scored with RAGAS and an LLM judge checked against my own labels.
- [ ] **The agent:** a tool-calling chat agent that streams its replies, keeps conversation memory, hands off to specialist agents, and calls ClaimGuard's MCP server as a client.
- [ ] **Security:** red-team tests for prompt injection hidden in uploads, jailbreaks and tool misuse, mapped to the OWASP Top 10 for LLM applications.
- [ ] **LLMOps:** semantic caching, routing from a small model to a large one, fallback across providers, versioned prompts, an observability dashboard, user feedback into the eval set, and an eval gate in CI.
- [ ] **Fine-tuning:** distil the extraction step into a small open model with LoRA, quantize it to 4-bit, serve it locally, and compare quality, latency and cost with the API model.
- [ ] **Deployment:** a cloud deploy, a load test and a model card.
