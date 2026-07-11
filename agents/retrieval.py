"""Hybrid retrieval: ChromaDB semantic search + full-corpus BM25, merged with RRF."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from ingestion.embedder import embed_query
from ingestion.indexer import get_collection

# ---------------------------------------------------------------------------
# BM25 full-corpus index — built once, cached in memory
# ---------------------------------------------------------------------------

_bm25_index: BM25Okapi | None = None
_bm25_docs: list[str] = []
_bm25_metas: list[dict] = []
_bm25_corpus_size: int = 0  # used to detect stale cache after re-ingestion


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _get_bm25_index() -> tuple[BM25Okapi | None, list[str], list[dict]]:
    """Return cached BM25 index over the full corpus. Rebuilds if corpus changed."""
    global _bm25_index, _bm25_docs, _bm25_metas, _bm25_corpus_size

    collection = get_collection()
    current_size = collection.count()

    if current_size == 0:
        return None, [], []

    if _bm25_index is not None and current_size == _bm25_corpus_size:
        return _bm25_index, _bm25_docs, _bm25_metas

    print(f"[Retrieval] Building BM25 index over {current_size} chunks…")
    all_data = collection.get(include=["documents", "metadatas"])
    _bm25_docs = all_data["documents"]
    _bm25_metas = all_data["metadatas"]
    _bm25_index = BM25Okapi([_tokenize(d) for d in _bm25_docs])
    _bm25_corpus_size = current_size
    print(f"[Retrieval] BM25 index ready.")
    return _bm25_index, _bm25_docs, _bm25_metas


# ---------------------------------------------------------------------------
# Hybrid search
# ---------------------------------------------------------------------------

def hybrid_search(query: str, n_results: int = 7) -> list[dict]:
    """
    True hybrid search:
      1. ChromaDB cosine similarity over full corpus → top 50 candidates
      2. BM25 over full corpus → top 50 candidates
      3. Merge both ranked lists with Reciprocal Rank Fusion (RRF, k=60)
      4. Return top n_results chunks
    """
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []

    n_fetch = min(50, total)
    query_tokens = _tokenize(query)

    # --- Semantic search (ChromaDB) ---
    query_embedding = embed_query(query)
    chroma_res = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_fetch,
        include=["documents", "metadatas", "distances"],
    )
    chroma_docs: list[str] = chroma_res["documents"][0]
    chroma_metas: list[dict] = chroma_res["metadatas"][0]
    chroma_dists: list[float] = chroma_res["distances"][0]

    # --- Full-corpus BM25 ---
    bm25, all_docs, all_metas = _get_bm25_index()

    # --- Reciprocal Rank Fusion ---
    K = 60
    rrf: dict[str, float] = {}
    store: dict[str, tuple[str, dict, float]] = {}  # key → (text, meta, cosine_sim)

    def _key(meta: dict, text: str) -> str:
        return meta.get("chunk_id") or text[:120]

    # Chroma contributions
    for rank, (doc, meta, dist) in enumerate(zip(chroma_docs, chroma_metas, chroma_dists)):
        k = _key(meta, doc)
        rrf[k] = rrf.get(k, 0.0) + 1.0 / (K + rank + 1)
        store[k] = (doc, meta, max(0.0, 1.0 - dist / 2.0))

    # BM25 contributions (full corpus)
    if bm25 is not None:
        bm25_scores = bm25.get_scores(query_tokens).tolist()
        bm25_ranked = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:n_fetch]
        for rank, idx in enumerate(bm25_ranked):
            doc, meta = all_docs[idx], all_metas[idx]
            k = _key(meta, doc)
            rrf[k] = rrf.get(k, 0.0) + 1.0 / (K + rank + 1)
            if k not in store:
                store[k] = (doc, meta, 0.0)

    # Sort by combined RRF score
    top = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:n_results]

    return [
        {"text": store[k][0], "metadata": store[k][1], "score": score}
        for k, score in top
        if k in store
    ]
