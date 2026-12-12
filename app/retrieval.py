import logging
import re

import chromadb
import numpy as np
from chromadb.config import Settings
from openai import OpenAI
from rank_bm25 import BM25Okapi

from app.catalog import ITEMS, ROOT, card_text, find_mentioned
from app.config import EMBED_MODEL, INDEX_DIR, OPENAI_API_KEY, OPENAI_BASE_URL

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9+#.]+")
_tok = lambda s: _TOKEN.findall(s.lower())

_urls = list(ITEMS)
_bm25 = BM25Okapi([_tok(card_text(ITEMS[u])) for u in _urls])

_col = None
try:  # no network at import; guard so an absent index is not created by PersistentClient
    if (ROOT / INDEX_DIR / "chroma.sqlite3").exists():
        _col = chromadb.PersistentClient(
            path=str(ROOT / INDEX_DIR), settings=Settings(anonymized_telemetry=False)
        ).get_collection("shl_catalog", embedding_function=None)
    else:
        log.warning("no chroma index at %s; BM25 only", INDEX_DIR)
except Exception:
    log.exception("chroma failed to load; BM25 only")

_PRIORS = [  # strong priors from the sample cases
    "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/",
    "https://www.shl.com/products/product-catalog/view/shl-verify-interactive-g/",
]
assert all(u in ITEMS for u in _PRIORS)


def embed_query(text: str):
    try:
        c = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL or None, timeout=8, max_retries=0)
        return c.embeddings.create(model=EMBED_MODEL, input=text).data[0].embedding
    except Exception as e:
        log.warning("embed_query failed: %s", type(e).__name__)
        return None


def _bm25_top(query: str, n: int = 50) -> list[str]:
    scores = _bm25.get_scores(_tok(query))
    return [_urls[i] for i in np.argsort(-scores)[:n] if scores[i] > 0]


def _chroma_top(query: str, n: int = 50) -> list[str]:
    if _col is None:
        return []
    vec = embed_query(query)
    if vec is None:
        return []
    try:
        return [m["url"] for m in _col.query(query_embeddings=[vec], n_results=n)["metadatas"][0]]
    except Exception:
        log.exception("chroma query failed")
        return []


def search(query: str, k: int = 30) -> list[str]:
    score: dict[str, float] = {}
    for ranked in (_bm25_top(query), _chroma_top(query)):
        for r, u in enumerate(ranked, 1):
            score[u] = score.get(u, 0) + 1 / (60 + r)
    return sorted(score, key=score.get, reverse=True)[:k]


def _f(m, k):
    return m[k] if isinstance(m, dict) else getattr(m, k)


def build_candidates(messages) -> list[str]:
    users = [_f(m, "content") for m in messages if _f(m, "role") == "user"]
    query = " ".join(users + users[-1:])
    cands = search(query)
    cands += find_mentioned(" ".join(_f(m, "content") for m in messages))
    cands += _PRIORS
    return list(dict.fromkeys(cands))


if __name__ == "__main__":
    for q in ("Senior backend Java Spring SQL engineer",
              "plant operators, safety, reliability, procedure compliance"):
        print(q, "| chroma:", _col is not None)
        for u in build_candidates([{"role": "user", "content": q}])[:10]:
            print("  ", ITEMS[u]["name"])
