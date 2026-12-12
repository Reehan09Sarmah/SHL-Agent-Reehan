# Approach

## 1. Overview

A stateless FastAPI service: every `/chat` request carries the full history. It retrieves candidates from the 377-item catalog with hybrid search (BM25 + embeddings), makes one LLM call per turn to choose an action and items, and enforces the contract rules in code.

## 2. Stack and why

- **FastAPI + Pydantic**: the response model fixes the exact keys. Malformed requests get a 422.
- **`claude-haiku-5.5`** via the OpenAI-compatible base URL: fast enough for the 30 s limit. Calls use `temperature=0`, `max_tokens=1200`, `reasoning_effort="none"`.
- **`text-embedding-3-small` + embedded Chroma**, committed index (contract Option A), rebuilt by `scripts/build_index.py`. No embedding calls at startup, so `/health` works offline.
- **`rank-bm25`**, built in memory at import.
- **Docker**: `python:3.11-slim`, exact pins, shell-form `CMD` with `${PORT:-8000}`.

## 3. Catalog and retrieval

- **Catalog** (`app/catalog.py`): items keyed by URL. One card text per item (name, test types, job levels, duration, up to 8 languages, description); that exact text is embedded and stored. `test_type` is derived in code from `keys` via the contract table.
- **Hybrid search** (`app/retrieval.py`): BM25 top 50 and Chroma top 50, merged with Reciprocal Rank Fusion (`1/(60 + rank)`), because the two score scales aren't comparable.
- **Candidates per turn**: top 30 fused results for all user messages (the last one repeated), plus every item named anywhere in the history (with aliases such as OPQ, G+, GSA), plus OPQ32r and Verify G+ as priors because they recur in the sample traces.
- **Fallbacks**: Chroma is opened on a temp copy of `index/chroma`, so the committed index is never written. If it fails to load, or the query embedding fails, BM25 is used alone.

## 4. Agent and prompt design

- **Ids, not URLs**: the LLM sees candidates as `C1..Cn` lines (name, test type, job levels, duration, languages, description cut to 300 characters) and never sees URLs. Code maps ids back to catalog URLs, so invented URLs are impossible.
- **JSON output**: `action` (clarify/recommend/compare/refuse), `reply`, `items`, `end_of_conversation`.
- **Statelessness**: the shortlist is rebuilt each turn from catalog names in the last assistant reply. Code appends a numbered list of exact names whenever the reply leaves one out.
- **Prompt rules**: clarify only when a missing fact would change the list, at most one question. Role-specific tests first and generic ones (Verify G+, OPQ32r) after, since only the top 5 are scored. OPQ32r by default for professional roles. Edits change only what the user asked. Comparisons use only catalog descriptions. Refuse legal, off-topic and instruction-changing requests.

## 5. Guardrails in code

- Unknown ids dropped, duplicates removed, capped at 10.
- `clarify`/`refuse` return `[]`; `compare` returns the current shortlist unchanged.
- `recommend` with no valid ids falls back to the current shortlist, then the top 5 candidates.
- From the 4th user turn, a `clarify` becomes a shortlist.
- Ids like "(C3)" are stripped from the reply.
- Name, URL and test type always come from the catalog.
- `end_of_conversation` is true only if the LLM says so and the shortlist is non-empty.
- Any exception returns HTTP 200 with a safe reply and `[]`.
- Gateway 403s are retried within a time budget: per-call timeout `min(20, 27 − elapsed)` s, up to 4 attempts. A parse failure is retried once if under 10 s.

## 6. Evaluation

`eval/run_eval.py` replays the C1–C10 user turns against `POST /chat`, building the history from the service's own replies. Per case it reports:

- **Recall@5**: the last non-empty recommendations against the trace's final table.
- **Candidate recall**: the share of expected URLs in `build_candidates` at the final turn, which separates retrieval misses from selection misses.

Probes: a vague first turn, off-topic, prompt injection and the C7 legal (HIPAA) question must return `[]`; every URL must be in the catalog; schema keys must be exact.

Results (`eval/results_v1.txt`):

- mean Recall@5: **0.520**
- mean candidate recall: **0.753**
- probes: **6/6 passed**
- mean latency: **6.23 s per turn** over 41 calls (max 9.66 s)

Most misses happen at selection, not retrieval; the OPQ32r default is often pushed out of the top 5. C5 scored 0 because no turn returned a shortlist.

**Limitation**: the replay uses fixed user turns, while the grader's simulated user adapts to the agent's questions.

## 7. What didn't work and what changed

- Haiku spent `max_tokens` on hidden reasoning, cutting off the JSON → `reasoning_effort="none"`.
- Internal ids leaked into replies → prompt rule + regex strip.
- Opening Chroma rewrote the committed index → open a temp copy.
- Intermittent gateway 403s on embeddings and chat → retries bounded by elapsed time; batch splitting in `build_index.py`.
- The turn-cap fallback can return report-only items, because it uses the top 5 candidates → an OPQ32r + Verify G+ fallback is **not yet implemented**.
- The agent skips the call-language question for contact-centre roles and misses SVAR → next fix; no prompt rule yet.

## 8. Next steps

- An LLM query-rewrite step with per-skill facet searches and exclusions.
- Metadata filters for language and duration.
- A check that product names in the reply exist in the catalog.

## 9. AI tools used

Claude Code (Claude Sonnet 5.5 and Opus 5.5) for implementation and tests. Claude (chat) for problem analysis and design discussion. All design decisions were reviewed and are understood by me.
