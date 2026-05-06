"""
Dual‑collection retrieval: returns chunks from kubectl_docs and/or project_docs.
"""
from typing import List, Dict, Any, Optional
import numpy as np
from collections import Counter
import re
from config import FINAL_TOP_K, DENSE_WEIGHT, LEXICAL_WEIGHT, USE_RERANKER, RERANKER_MODEL

# Simple lexical overlap (replicated from rag_cli_4 to avoid import issues)
def tokenize_for_lexical(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_.-]+", text.lower())

def lexical_overlap(query: str, doc: str) -> float:
    q_toks = Counter(tokenize_for_lexical(query))
    d_toks = Counter(tokenize_for_lexical(doc))
    if not q_toks or not d_toks:
        return 0.0
    overlap = sum(min(q_toks[tok], d_toks.get(tok, 0)) for tok in q_toks)
    return overlap / max(len(q_toks), 1)

def min_max_scale(values: List[float]) -> List[float]:
    if not values: return values
    lo, hi = min(values), max(values)
    if hi == lo: return [1.0]*len(values)
    return [(v - lo)/(hi - lo) for v in values]

def hybrid_retrieve_from_collection(collection, query: str, top_k: int = FINAL_TOP_K,
                                    initial_k: int = 24, reranker_model=None) -> List[Dict[str, Any]]:
    """
    Same as hybrid_retrieve in rag_cli_4 but works on any given collection.
    Returns list of dicts with keys: 'doc', 'meta', 'score'.
    """
    try:
        raw = collection.query(
            query_texts=[query],
            n_results=initial_k,
            include=["documents", "metadatas", "distances"],
        )
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw.get("distances", [[]])[0]
    except Exception as e:
        return []
    
    if not docs:
        return []

    dense = min_max_scale([1.0 - float(d) for d in dists])
    lexical = min_max_scale([lexical_overlap(query, d) for d in docs])
    fused = [{"doc": d, "meta": m, "score": (DENSE_WEIGHT * dense[i]) + (LEXICAL_WEIGHT * lexical[i])}
             for i, (d, m) in enumerate(zip(docs, metas))]
    fused.sort(key=lambda x: x["score"], reverse=True)

    # Reranker if available and requested
    if reranker_model is not None and len(fused) >= 2:
        try:
            pairs = [(query, x["doc"]) for x in fused[:12]]
            rr_scores = reranker_model.predict(pairs)
            rr_scaled = min_max_scale([float(s) for s in rr_scores])
            for i in range(len(rr_scaled)):
                fused[i]["score"] = 0.5 * fused[i]["score"] + 0.5 * rr_scaled[i]
            fused.sort(key=lambda x: x["score"], reverse=True)
        except Exception:
            pass
    return fused[:top_k]

def retrieve_for_intent(query: str, intent: str,
                        kubectl_collection, project_docs_collection,
                        reranker_model=None) -> List[Dict[str, Any]]:
    """
    Retrieve chunks based on intent.
    """
    chunks = []
    if intent in ("kubectl", "hybrid"):
        if kubectl_collection:
            chunks.extend(hybrid_retrieve_from_collection(kubectl_collection, query, top_k=FINAL_TOP_K, reranker_model=reranker_model))
    if intent in ("document", "hybrid"):
        if project_docs_collection:
            chunks.extend(hybrid_retrieve_from_collection(project_docs_collection, query, top_k=FINAL_TOP_K, reranker_model=reranker_model))
    # If hybrid, merge and re‑rank by score (simple)
    if intent == "hybrid" and chunks:
        chunks.sort(key=lambda x: x["score"], reverse=True)
        chunks = chunks[:FINAL_TOP_K]
    return chunk