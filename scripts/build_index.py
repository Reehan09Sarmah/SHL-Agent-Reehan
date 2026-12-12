"""Rebuild index/chroma from the catalog (CONTRACT section 5, Option A).
Needs only OPENAI_API_KEY and OPENAI_BASE_URL."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb
from chromadb.config import Settings
from openai import OpenAI, PermissionDeniedError

from app.catalog import ITEMS, ROOT, card_text
from app.config import EMBED_DIM, EMBED_MODEL, INDEX_DIR, OPENAI_API_KEY, OPENAI_BASE_URL

BATCH = 32


def embed(client, texts, tries=4):
    """The gateway sometimes returns a bare nginx 403 for a batch/doc; retry, then split."""
    for t in range(tries):
        try:
            r = client.embeddings.create(model=EMBED_MODEL, input=texts)
            return [d.embedding for d in sorted(r.data, key=lambda d: d.index)]
        except PermissionDeniedError:
            time.sleep(1.5 * (t + 1))
    if len(texts) == 1:
        raise RuntimeError(f"embedding blocked (403) after {tries} tries: {texts[0][:60]!r}")
    mid = len(texts) // 2
    return embed(client, texts[:mid]) + embed(client, texts[mid:])


def main():
    items = list(ITEMS.values())
    docs = [card_text(it) for it in items]
    ids = [it["entity_id"] for it in items]
    if len(set(ids)) != len(ids):
        ids = [str(i) for i in range(len(items))]

    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL or None)
    vecs = []
    for i in range(0, len(docs), BATCH):
        vecs += embed(client, docs[i:i + BATCH])
        print(f"embedded {len(vecs)}/{len(docs)}")
    assert all(len(v) == EMBED_DIM for v in vecs), "unexpected embedding dimension"

    db = chromadb.PersistentClient(path=str(ROOT / INDEX_DIR), settings=Settings(anonymized_telemetry=False))
    try:
        db.delete_collection("shl_catalog")
    except Exception:
        pass
    col = db.create_collection(
        "shl_catalog",
        embedding_function=None,
        metadata={"embedding_model": EMBED_MODEL, "embedding_dimensions": EMBED_DIM},
    )
    col.add(ids=ids, embeddings=vecs, documents=docs, metadatas=[{"url": it["link"]} for it in items])
    print("collection count:", col.count())


if __name__ == "__main__":
    main()
