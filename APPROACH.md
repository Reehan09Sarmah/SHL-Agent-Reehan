# Approach

_Placeholder: to be written before submission._

- Hybrid retrieval: BM25 + Chroma (`text-embedding-3-small`), merged with reciprocal rank fusion.
- One LLM call per turn; ids are mapped back to catalog URLs in code, never taken from LLM text.
- Stateless: every request carries the full history; the shortlist is rebuilt from the last assistant message.
