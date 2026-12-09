# ClaimGuard build plan

The 15 milestones run in order, with no fixed times. Each one ends on its **Done when** line. Then run the check, show the output, commit, and fast-forward `main` to the milestone branch.

**Cut rule:** at the freeze (Thu 10 Dec 2026, 12:00 IST), cut from the end of the list: claim intake and history first, then the dashboard, the walkthrough, the MCP server and the API. Milestones 1–10 are the project. A small project that works and reports honest numbers beats a big broken one. After the freeze, only README fixes.

## 1. Setup

- `pyproject.toml`:
  - the `uv_build` backend, so `mcp_server/server.py` can `import claimguard`;
  - the CPU-only torch source for Linux;
  - ruff with `line-length = 100`;
  - mypy with `ignore_missing_imports` and `check_untyped_defs`;
  - pytest markers `slow` (needs the CSV, the PDFs or the real embedder) and `network` (calls a real LLM), both deselected by default.
- `.python-version` holding `3.13`, then `uv lock`.
- `.env.example` with `LLM_PROVIDER`, `LLM_MODEL` and `GEMINI_API_KEY`, plus the Ollama backup as a comment.
- `claimguard/__init__.py` and `config.py`. Every path is anchored to `Path(__file__)`, so a host that launches the code from another directory still finds the files.
- `tests/test_imports.py` imports every module, so a module that can't import fails CI.
- `.github/workflows/ci.yml` has one job:
  - uv 0.13.13, pinned, with checksums required;
  - `uv sync --locked`, then the four checks;
  - `HF_HUB_OFFLINE=1`, no secrets.
- The GitHub repo is created and pushed only when the project is complete. CI first runs then.

**Done when:** `uv sync` and the check pass locally. CI going green is checked on the final push.

## 2. Data

- `data.py --download` fetches the CSV and checks its sha256 against the pinned hash in `config.py`.
- `data.py --split`:
  - loads the CSV so that only `"?"` means missing, and renames `capital-gains` and `capital-loss` to snake_case;
  - assigns `claim_id = C%04d` from the raw row index;
  - takes test as `df.groupby("fraud_reported").sample(frac=0.2, random_state=42)` and train as the rest;
  - writes both splits with `na_rep="?"`.
- `CLAIM_FACTS` in `config.py`:
  - **Incident:** `incident_type`, `collision_type`, `incident_severity`, `authorities_contacted`, `police_report_available`, `witnesses`, `bodily_injuries`, `number_of_vehicles_involved`, `property_damage`, `incident_hour_of_the_day`, `incident_date`
  - **Claim amounts:** `total_claim_amount`, `injury_claim`, `property_claim`, `vehicle_claim`
  - **Cover:** `policy_bind_date`, `policy_csl`, `policy_deductable`, `policy_annual_premium`
  - **Vehicle:** `auto_make`, `auto_model`, `auto_year`
  - Every other column is excluded by default.
- `claim_facts(row)` is the only place that builds a `ClaimFacts` model. It reads the allow-list and nothing else.
- `build_narrative(facts)` writes readable text for the LLM and the adjuster:
  - incident type, collision type and severity first;
  - "no collision" for thefts and parked cars, and "no authorities were contacted" for `None`;
  - amounts in words and bands, for example "a large claim, about 45 times the annual premium".
- `build_situation(facts)` writes the short string that similar-claim search embeds.
- Tests:
  - On synthetic rows: no excluded column's name or value appears in a narrative, a situation or a prompt.
  - Marked `slow`: the split's fingerprint is 800/200 rows, with 198 and 49 frauds.

**Done when:** `--split` writes both files with the expected counts, and the tests pass.

## 3. Red flags + classifier

- `red_flags.py`. Each rule's source is given below, and red flags carry no points.
  - `major_damage`: `incident_severity == "Major Damage"` (source: empirical, this dataset only).
  - `high_claim_to_premium`: `total_claim_amount / policy_annual_premium > 70` (source: empirical, this dataset only).
  - `early_claim`: the incident is within 30 days of `policy_bind_date` (source: NJ DOBI specimen anti-fraud procedure manual (2016), Exhibit 1).
- An **integrity failure** is any of these. It routes the claim to REVIEW without the LLM.
  - The incident is before the bind date.
  - The injury, property and vehicle amounts don't sum to the total.
  - An amount is negative.
- A **fast-track** needs Trivial Damage, no red flags and a model score below 35. It routes the claim to APPROVE without the LLM.
- `classifier.py --fit`:
  - Logistic regression on severity, incident type, authorities contacted and the claim-to-premium ratio, fit on train with seed 42.
  - It prints 5-fold out-of-fold AUC and ECE on train. Expect about 0.78 and 0.02.
  - It saves to `.cache/models/` with the train file's hash.
  - `model_score = round(100 × p)`. Logistic regression is already calibrated, so there's no extra calibration step.
- Tests: each rule and each integrity check, on synthetic rows.

**Done when:** the tests pass, and `--fit` prints AUC and ECE close to the research numbers.

## 4. Policy RAG

- The four PDFs are downloaded by hand. `data/policies/sources.json` lists id, title, URL, sha256 and page count for each.
  - `rag.py --build` checks the hashes. If a file is missing, it prints that file's URL and exits.
- Extraction uses pypdf, keeping the physical 1-based page. Then:
  - drop lines repeated on at least half of a document's pages (the footers);
  - rejoin a word hyphenated across a line break, only if the joined word appears elsewhere in the corpus;
  - skip pages under 200 characters.
- Chunking is clause-aware:
  - split at headings and enumerators;
  - pack whole clauses into chunks of up to 1,000 characters, never across pages;
  - put the heading at the front of each chunk;
  - give each passage the id `{doc}:p{page:03d}:k{n:02d}` and the metadata `{doc, state, page, heading}`.
- `embed.py` loads MiniLM inside a function, so tests can swap in a fake. Vectors go to Chroma with `embedding_function=None`.
  - The collection metadata records the model, the chunker settings and the PDF hashes. A mismatch triggers a rebuild.
- `retrieve(query, policy_state=None, k=3)`:
  - With a state, it searches that state's document plus the ISO form.
  - There is no similarity cut-off. Raw cosine scores are returned and logged.
- The graph's query is built from the incident type and the red flags.
- Eval files:
  - `evals/rag_dev_questions.jsonl`: the 20 dev questions.
  - `evals/rag_questions.jsonl`: the 15 seed questions, scored by page. Hold this one out until milestone 9.
- Tests on synthetic clause text: the footer drop, the hyphen rule, clause splitting, the id format, and a numpy cross-check of Chroma's top 3.

**Done when:** `--build` indexes about 580 passages (581 built), and the dev set gives an MRR close to 0.93.

## 5. Similar claims

- `similar.py` embeds `build_situation()` for every train claim into its own Chroma collection, with the same model record as the policy index.
- `find_similar(facts, claim_id, k=5)`:
  - only claims with the same `incident_severity`;
  - never the claim itself;
  - returns each one's facts summary and known outcome.
- Tests, with a fake embedder: 5 results, none of them the query claim, all with the same severity.

**Done when:** the tests pass, and a real train claim returns 5 sensible similar claims.

## 6. LLM wrapper

- `llm.py` maps each provider to a `base_url` and an API-key variable:
  - Gemini: `https://generativelanguage.googleapis.com/v1beta/openai/`
  - Ollama: `http://localhost:11434/v1`
- It asks for structured output using the Pydantic model's JSON schema, then validates the reply.
- The cache key is a hash of provider, model, messages, schema and sampling settings, and only valid replies are cached.
- A cache hit is marked in the trace, so it doesn't count as about 0 ms of latency.
- For Gemini it throttles to about 12 requests per minute, and raises the SDK's `max_retries`.
- Prices per 1M tokens live in `config.py`: 0.30 in and 2.50 out for `gemini-3.5-flash-lite`. Thinking tokens count as output.
- Tests use a fake client: a cache hit and a cache miss, an invalid reply that isn't cached, and the key's sensitivity to the schema.

**Done when:** one real call returns a validated object, and the second identical call is a cache hit.

## 7. Graph

- `schemas.py`. The models are split by who writes them:
  - `Assessment` holds only what the LLM writes: `proposed_outcome`, `fraud_score`, `reasons`, `cited_passage_ids` and `coverage_notes`.
  - `TriageResult` and `Provenance` are written by code. Provenance holds the model, the prompt hash, the thresholds version and the data sha256.
- `evidence.py`:
  - Every source returns an `EvidenceBlock` `{source, summary, signals, score?, items}`.
  - The order is always claim facts, then red flags, the model score, policy passages and similar claims.
  - One list feeds three renderers: the prompt, the review payload and the referral packet.
  - A new evidence source means one new function.
- The prompt, frozen before milestone 9:
  - Red flags indicate; they don't prove.
  - Every reason cites a given fact or a passage id.
  - It lists what isn't available: prior claims, statements and report timing.
  - Never infer or mention age, sex, ethnicity, religion, location or occupation.
  - Similar claims' outcomes mostly restate their severity.
  - Coverage notes inform and never move the score.
- `assess` keeps an attempts counter in state.
  - On an invalid reply or an API error, the conditional edge retries. A validation error is fed back as text; an API error repeats the request. After 2 retries, it sets `fallback=True`.
- `guardrails.py`:
  - `fraud_score = max(llm_score, model_score − 15)`.
  - It drops cited ids that weren't retrieved, logging each one.
  - The bands are: under 35 APPROVE, 35–69 REVIEW, 70 and over ESCALATE_SIU.
  - A fallback forces REVIEW.
  - After any override, code recomputes every derived field from the fraud score and logs the before and after values.
- Modes:
  - `rules`: any red flag gives REVIEW; otherwise APPROVE.
  - `model`: the model score goes through the bands, with the top band capped at REVIEW: without the LLM, nothing reaches ESCALATE_SIU.
  - `agent`: the whole graph.
  - Integrity failures and fast-tracks apply in every mode.
- `service.triage(claim_id, mode, checkpointer)` creates a uuid thread id and a `run_id`. `run.py --claim` calls it.
- `trace.py`:
  - `@traced` writes `{run_id, node, input_summary, output, latency_ms, tokens, cache_hit}` to `traces.jsonl`, plus an OpenTelemetry span with `gen_ai.usage.*`.
  - Spans are exported only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
- Tests, with a fake LLM:
  - a valid reply;
  - an invalid reply, then a valid one;
  - always invalid, which gives a fallback to REVIEW;
  - an uncited id, which is removed;
  - a low LLM score, which is clamped;
  - both early exits;
  - each mode;
  - no path reaches ESCALATE_SIU without the LLM.

**Done when:** `run.py --claim <train claim>` prints the outcome, fraud score, reasons and cited passage ids, and `traces.jsonl` has a line for every node.

## 8. Human review

- `queue_review` is traced and writes the "paused" line. `human_review` isn't decorated.
  - `human_review` calls `interrupt(review_payload)`: the claim summary, then the evidence, with the assessment last.
  - It writes its trace line after `interrupt()` returns.
- `ReviewDecision` is `{decision: APPROVE | ESCALATE_SIU, note}`, and the note is required. The CLI takes the lower-case `approve | escalate_siu`. State records whether the decision agrees with the assessment's proposed outcome.
- The CLI and API use `SqliteSaver` at `.checkpoints/claimguard.sqlite`.
- `service.list_pending_reviews(claim_id=None)` lists paused claims.
- `service.resume_review(thread_id, decision)` raises "not found" for an unknown thread and "conflict" when nothing is pending. The API maps these to 404 and 409.
- Triage is idempotent while a review is pending: a claim with a pending review returns that thread. Once the review is resolved, a new triage starts a new run.
- `run.py --list-pending` and `run.py --resume <thread_id> --decision ... --note ...`.

**Done when:**

- A claim is triaged in one process, then listed and resumed in another.
- Triaging a pending claim again returns the same thread id.

## 9. Evals

- Freeze the prompt, thresholds and classifier first. Run on a fresh Gemini daily quota: about 500 requests, shared with development.
- `evals/run_eval.py` runs `rules`, `model` and `agent` mode on the 200 test claims.
  - It uses `InMemorySaver`, and REVIEW claims are counted, not resumed.
- For each mode, with 95% bootstrap CIs (seed 42):
  - precision, recall and F1, treating ESCALATE_SIU as fraud;
  - the same, treating ESCALATE_SIU or REVIEW as fraud;
  - the outcome mix, and the fraud rate inside APPROVE;
  - ROC-AUC and PR-AUC of the fraud score;
  - latency, mean and p95;
  - list-price cost per claim. Actual spend is $0 on the free tier.
  - In agent mode also: the retry rate, the fallback rate, citation validity and the early-exit rate.
- RAG:
  - hit@3 and MRR on `rag_questions.jsonl`, scored once;
  - the dev-set numbers alongside, labelled as dev.
- Fairness smoke test, computed after the run and never fed to the model:
  - the share flagged (REVIEW or ESCALATE_SIU) by `insured_sex`;
  - the same by age band: under 35, 35–49, and 50 or over.
- `evals/results.md` opens with what this dataset can and can't show: one real signal, so all three modes may land at similar F1. Then it gives the tables.

**Done when:** `results.md` is generated and its numbers are copied into the resume table below.

## 10. README

1. One line on what it does, the results table, and the walkthrough.
2. The problem: claim triage is document-heavy work, and fraud is referred to an SIU, never auto-denied.
3. Architecture: a Mermaid diagram of the graph, one line per node, and a "who writes what" table (LLM vs code).
4. Results: `evals/results.md`, starting with what the data can show.
5. Design choices:
   - The agent never denies a claim (ADR 0001).
   - It sees only an allow-list of claim facts (ADR 0002).
   - Code bounds the LLM's score (ADR 0003).
   - MCP can't submit review decisions (ADR 0004).
   - Red flags indicate; they don't prove.
   - The narrative is a template, not LLM-written.
   - The RAG settings were chosen on the dev set, and the seed set was scored once.
6. Guardrails and failure handling.
7. How to run it: `uv sync`, `.env`, the commands; one `uv export` line for pip users.
8. MCP: the tools, and how to connect from Claude Code or Claude Desktop.
9. Limitations and next steps:
   - The dataset is synthetic, and its one signal is severity.
   - There's no prior-claim, timing or statement data.
   - There's no race data, so only sex and age can be sliced, on 200 claims.
   - A hosted LLM means claim text leaves the machine.
   - It uses a single-node SQLite checkpointer; production would use Postgres.
   - The API has no authentication.
   - Next steps: a reranker (+0.036 dev MRR, measured), and a learning loop that feeds SIU outcomes back as past claims.
   - `langchain-core` is present only as a LangGraph dependency.

**Done when:** a stranger can clone the repo and reproduce the numbers by following it.

## 11. API

`api/main.py` is a thin layer over `service.py`:

- `POST /claims/{claim_id}/triage`: returns 200 with the result, or 202 with a `thread_id` when the claim pauses for review.
- `GET /reviews`: lists pending reviews.
- `GET /reviews/{thread_id}`: returns one review's payload.
- `POST /reviews/{thread_id}`: takes a `ReviewDecision`, and returns 404 or 409 as the service raises them.
- `GET /health`

Tests use FastAPI's `TestClient` and a fake LLM.

**Done when:** the review round trip works over HTTP in the tests.

## 12. MCP

- `mcp_server/server.py` uses `MCPServer`. Each tool is a 3–5 line wrapper over `claimguard/`, and each call is traced.
  - `search_policy(query, policy_state=None)`
  - `find_similar_claims(claim_id)`
  - `triage_claim(claim_id)`
  - `list_pending_reviews()`
  - There's no review-decision tool (ADR 0004).
- Nothing the server imports may write to stdout.
- The embedder loads on the first tool call, not at import.
- Tests call the tools in process, plus one stdio subprocess test.
- The README shows `claude mcp add` and the Claude Desktop JSON.

**Done when:** Claude Code lists the four tools and `search_policy` returns passages.

## 13. Demo walkthrough

- Pick the demo claims from the test split, after the milestone 9 run.
- Write the walkthrough as steps in the README, near the top: one APPROVE, and one claim that pauses for review and is then resumed. No GIF: a recording would put claim facts from the licensed CSV into git.

## 14. Next.js dashboard

- `dashboard/` is a REVIEW queue: each claim's evidence and the assessment, plus approve and escalate buttons, with a required note, that call `POST /reviews/{thread_id}`.

## 15. Claim intake and claim history

A claims team using ClaimGuard has to keep a record of every claim it triaged and how each was decided. New claims also have to come in from outside the CSV.

The dashboard gets two sides, with no login:
- the **policyholder** files a claim and follows its status;
- the **adjuster** sees every claim, filters them, and decides reviews.

The agent is untouched: the rules, the classifier, retrieval, the prompt, the LLM, the guardrails, `PROMPT_VERSION` and the eval all stay exactly as they are.

**Not in this milestone:**
- authentication;
- editing or deleting a claim;
- payments;
- retraining on decided claims (a README to-do);
- any field beyond the claim facts and the policy state.

**Storage**
- `claimguard/records.py`: a SQLite file at `.records/claimguard.sqlite`, gitignored because it holds claim text. It uses the standard library's `sqlite3`, so there's no new dependency.
  - A `meta` table records the schema version. A different version raises an error.
  - Each operation opens its own connection, so FastAPI's worker threads never share one.
- **`claims` table:** one row per new claim.
  - `claim_id`: `N0001`, `N0002` and so on, so a new id never clashes with the dataset's `C0000`–`C0999`. It's assigned inside a write transaction.
  - `policy_state`, the claim facts as JSON, and `submitted_at` (UTC, ISO 8601).
- **`runs` table:** one row per triage run, keyed by `thread_id`.
  - `claim_id`, `source` (`dataset` or `new`), `mode`, `incident_severity` and `policy_state`;
  - `triage_outcome`, `decided_by`, `fraud_score` and `model_score`;
  - `status` (`pending` or `decided`), `resolution`;
  - the review decision's `decision`, `note` and time;
  - `created_at` and `updated_at`.
- **Who writes the record:**
  - A paused run still waits in the LangGraph checkpoint file. `runs` is the record a person queries, and it never drives the graph.
  - `service.triage` writes a run's row after the graph returns, and `service.resume_review` updates it.
  - Both write only when they're given a record store. The CLI, API and MCP server use the default store. The evals pass none and the tests pass a temporary one, so eval runs never enter the history.
- `uv run python run.py --backfill-records` copies the runs already in the checkpoint file into `runs`. It's safe to run twice.

**New claims**
- `NewClaim` in `schemas.py` holds the 22 claim facts minus `total_claim_amount`, plus `policy_state`. Code computes the total as injury + property + vehicle.
- **Allowed values:** each categorical field accepts only values found in the train split.
  - The fields: incident type, collision type, severity, authorities contacted, policy state, CSL, deductible, make, and a model that belongs to that make.
  - `intake.form_options()` reads them from the train split at runtime, so no value derived from the CSV is committed.
- **Fixed ranges:** witnesses 0–3, bodily injuries 0–2, vehicles 1–4, hour 0–23, and `auto_year` within the train split's range.
- **Amounts:** whole dollars. Injury and property amounts are 0 or more, the vehicle amount is above 0, and the premium is above 0.
- **Dates:** the incident is not in the future and not before `policy_bind_date`.
- **Required fields:** everything, with these exceptions, which follow the CSV:
  - `collision_type` is required for the two collision types and must be empty for a theft or a parked car;
  - police report and property damage may be unknown (`None`).
- **`service.submit_claim(new_claim)`:**
  - It checks every value against the allowed values (an unknown value is a 422) and saves the claim.
  - It then triages the claim in agent mode straight away, as a "claim opened" event would.
  - If that triage raises, the error is logged with its traceback and the claim stays `Received`. The request still answers 201, and an adjuster can retry the triage.
  - `load_claim` finds `N` ids in the `claims` table.
- **No effect on the scored data:** new claims never enter the train or test split, the similar-claims index or the eval.

**What each side sees**
- **The policyholder:** the claim id, when it was received, and one status:
  - `Received` while no run exists;
  - `Approved` when the resolution is APPROVE;
  - `In review` otherwise.

  A REVIEW, a pending review and an ESCALATE_SIU all show as `In review`, so an SIU referral is never shown to the claimant. No scores, reasons or evidence are shown.
- **The adjuster:** everything.

**API**
- `GET /claims/form-options`: the allowed values and ranges.
- `POST /claims`: files a new claim. It answers 201 with the policyholder's view, or 422 for a bad value.
- `GET /claims/{claim_id}/status`: the policyholder's view, or 404 for an unknown claim.
- **`GET /claims`:** one row per claim (its latest run), newest first. It can be filtered by:
  - `status` (`received`, `pending` or `decided`);
  - `resolution`;
  - `decided_by`: the result's `decided_by`, or `adjuster` when a review decision exists;
  - `severity`, `state` and `source`;
  - a claim-id search and a date range.
- **`GET /claims/{claim_id}`:** the adjuster's record of a claim:
  - the facts;
  - every run, as a summary row;
  - the latest run's evidence and assessment, in the review payload's shape, rebuilt from the run's final state;
  - the review decision and the referral packet.
- The existing endpoints don't change.

**Dashboard**
- `/` lets you pick a side.
- **Policyholder:**
  - `/claim/new` is the form. Its dropdowns come from `GET /claims/form-options`, the model list is filtered by make, collision type is disabled for a theft or a parked car, and the total updates as amounts are typed. It posts through a route handler to `POST /claims`.
  - `/claim/[id]` is the status page, with a box to look up another claim by id.
- **Adjuster:**
  - `/adjuster` lists every claim. The filters are URL query parameters set by a plain GET form, so a filtered view is a shareable link. The page shows counts by status at the top, and has a box to triage any claim by id, a dataset claim or a new one.
  - `/adjuster/claims/[id]` is the record page, reusing the evidence and assessment components.
  - `/adjuster/reviews` and `/adjuster/reviews/[threadId]` are the existing queue and review page, moved.
- Labels use the glossary terms. "Decided" replaces "settled", because in insurance "settled" means paid.

**Tests**
- **The record store:** create, write and update rows, apply every filter, and raise on a schema-version mismatch.
- **The service:**
  - a new claim gets `N0001` and is triaged with the fake LLM;
  - `load_claim` finds it;
  - the policyholder's view hides ESCALATE_SIU;
  - triage without a record store writes nothing;
  - resuming a review updates its row;
  - the backfill copies a checkpointed run once, even when run twice.
- **The API:** each new endpoint, a 422 for an unknown category or a broken date rule, and a 404 for an unknown claim.
- **The dashboard:** the type check and the build.

**Done when:**
- a claim filed in the form is triaged and appears on both sides;
- every filter narrows the adjuster's list;
- a decided review shows on the record page with the adjuster's note;
- the check and the dashboard build pass;
- `PROMPT_VERSION` and the eval code are unchanged.

## Numbers the resume needs (fill these in from evals/results.md)

- Policy passages indexed: 581
- RAG hit@3: 93.3% (MRR 0.866) on 15 held-out questions (dev: 95.0%, MRR 0.933)
- Agent, test split: ESCALATE_SIU precision 42% (5 of 12); REVIEW share 28%; fraud rate inside APPROVE 12%
- F1 (REVIEW or ESCALATE_SIU as fraud), agent vs rules-only vs model-only: 0.57 / 0.53 / 0.58, with overlapping 95% intervals
- Citation validity 100% (113 of 113); retry rate 0%; fallback rate 0%
- Mean latency per claim: 1.5 s (p95 2.4 s); list-price cost per claim: $0.00082
- pytest tests: 194
