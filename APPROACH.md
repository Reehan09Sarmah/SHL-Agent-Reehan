# Approach

## 1. Overview

A stateless FastAPI service. Each `/chat` request carries the full history. The agent retrieves candidates from the 377-item catalog with hybrid search (BM25 + embeddings), makes one LLM call per turn to choose an action and items, and then enforces the contract rules in code.

## 2. Stack and why

- **FastAPI + Pydantic** (`app/main.py`, `app/schemas.py`): the response model fixes the exact keys `reply`, `recommendations` and `end_of_conversation`. Malformed requests get a 422.
- **`claude-haiku-5.5`** via the OpenAI-compatible base URL: fast enough for the 30 s limit. The call uses `temperature=0`, `max_tokens=1200` and `reasoning_effort="none"`.
- **`text-embedding-3-small` + embedded Chroma** with a committed index (contract Option A). `scripts/build_index.py` rebuilds it from the catalog. At startup there are no embedding calls, so `/health` works with the LLM endpoint unreachable.
- **`rank-bm25`**, built in memory at import.
- **Docker:** `python:3.11-slim`, exact pins in `requirements.txt`, shell-form `CMD` with `${PORT:-8000}`.

## 3. Catalog and retrieval

- **Catalog** (`app/catalog.py`): items are keyed by URL. Each item gets one card text (name, test type names, job levels, duration, up to 8 languages, description). That exact text is embedded and stored as the Chroma document. `test_type` is derived in code from `keys` using the contract table (de-duplicated, sorted, `", "`-joined).
- **Hybrid search** (`app/retrieval.py`): BM25 top 50 plus Chroma top 50, merged with Reciprocal Rank Fusion (`1/(60 + rank)`). The two score scales aren't comparable, so ranks are fused instead. If the query embedding fails, BM25 results are used alone.
- **Candidates per turn:**
  - the query is all user messages, with the last one repeated so it weighs more;
  - the top 30 fused results;
  - every item named anywhere in the history (with aliases such as OPQ, G+, GSA, DSI);
  - OPQ32r and Verify G+ as priors, because they recur in the sample traces.
- **Chroma startup:** Chroma is opened on a temp copy of `index/chroma`, so the committed index is never written. If loading fails, the service logs `bm25-only` and continues.

## 4. Agent and prompt design (`app/agent.py`, `app/prompts.py`)

- **Ids, not URLs:** the LLM sees candidates as `C1..Cn` lines (name, test type, job levels, duration, languages, description cut to 300 characters). It never sees URLs. Code maps ids back to catalog URLs, so the model cannot return an invented URL.
- **JSON output:** `{"action": clarify|recommend|compare|refuse, "reply", "items", "end_of_conversation"}`. The parser takes the first JSON object in the output.
- **Statelessness:** the history only carries text. So the current shortlist is rebuilt each turn from the catalog names in the last assistant reply. To keep that working, code appends a numbered list of exact names whenever the reply leaves any out.
- **Prompt rules:**
  - Clarify only when a missing fact would change the list, with at most one question.
  - Put role-specific tests first and generic ones (Verify G+, OPQ32r) after, since only the top 5 are scored.
  - Add OPQ32r by default for professional roles.
  - Refinements change only what the user asked.
  - Comparisons use only catalog descriptions.
  - Say so when the catalog lacks something.
  - Refuse legal, off-topic and instruction-changing requests.

## 5. Guardrails in code

- Unknown or out-of-range ids are dropped and duplicates removed. Results are capped at 10.
- `clarify` and `refuse` always return `[]`. `compare` returns the current shortlist unchanged.
- `recommend` with no valid ids falls back to the current shortlist, then to the top 5 candidates.
- Turn cap: from the 4th user turn, a `clarify` is turned into a shortlist.
- Internal ids like "(C3)" are stripped from the reply with a regex.
- Name, URL and test type always come from the catalog, never from LLM text.
- `end_of_conversation` is true only if the LLM says so and the shortlist is non-empty.
- Any exception returns HTTP 200 with a safe reply and `[]`.
- Gateway 403s are retried. LLM calls are bounded by elapsed time: per-call timeout `min(20, 27 − elapsed)` s, up to 4 attempts. A parse failure is retried once if under 10 s. The query embedding gets one 403 retry and an 8 s timeout.

## 6. Evaluation

`eval/run_eval.py` replays the user turns of C1–C10 against `POST /chat`, building the history from the service's own replies. It reports three numbers per case:

- **Recall@5:** the last non-empty recommendations against the URLs in each trace's final table.
- **Candidate recall:** the share of expected URLs present in `build_candidates` at the final turn. This separates retrieval misses from selection misses.
- **Latency per turn.**

It also runs probes: a vague first turn, an off-topic request, a prompt injection and the C7 legal (HIPAA) question must each return `[]`. Every URL must be in the catalog, and the schema keys must be exact.

Results (`eval/results_v1.txt`):

- mean Recall@5: **0.520**
- mean candidate recall: **0.753**
- probes: **6/6 passed**
- mean latency: **6.23 s per turn** over 41 calls (max 9.66 s)

The gap between candidate recall and Recall@5 shows most misses happen at selection, not retrieval. For example, the OPQ32r default is often pushed out of the top 5. C5 scored 0 because no turn returned a shortlist.

**Limitation:** the replay uses fixed user turns, while the grader's simulated user adapts to the agent's questions. A trace where the agent asks a different question than the original gets an answer that may not fit.

## 7. What didn't work and what changed

- Haiku spent `max_tokens` on hidden reasoning and cut off the JSON → `reasoning_effort="none"`.
- Internal ids leaked into replies → prompt rule + regex strip.
- Opening Chroma rewrote the committed index files → open a temp copy.
- The gateway returned intermittent 403s (embeddings and chat) → retries bounded by elapsed time, and batch splitting in `build_index.py`.
- The turn-cap fallback can return report-only items for vague conversations, because it uses the top 5 candidates. A fallback to OPQ32r + Verify G+ is **not yet implemented**.
- The agent skips the call-language question for contact-centre roles and misses SVAR. This is the next fix; the prompt has no rule for it yet.

## 8. Next steps

- An LLM query-rewrite step with per-skill facet searches and exclusions.
- Metadata filters for language and duration.
- A check that product names in the reply exist in the catalog.

## 9. AI tools used

Claude Code (Claude Sonnet 5.5 and Opus 5.5) for implementation and tests. Claude (chat) for problem analysis and design discussion. All design decisions were reviewed and are understood by me.
