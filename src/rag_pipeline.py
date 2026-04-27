import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

try:
    from groq import Groq
except Exception:  # pragma: no cover
    Groq = None  # type: ignore


class RagEngine:
    def __init__(
        self,
        chroma_path: str = "./chroma_db",
        collection_name: str = "bis_standards",
        embedder_model: str = "BAAI/bge-large-en-v1.5",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.embedder = SentenceTransformer(embedder_model)
        self.reranker = CrossEncoder(reranker_model)

        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_collection(collection_name)

        self.groq_client = None
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if Groq is not None and api_key:
            self.groq_client = Groq(api_key=api_key)

        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: List[str] = []
        self._bm25_metas: List[Dict[str, Any]] = []
        self._bm25_ids: List[str] = []

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [tok for tok in text.lower().split() if tok]

    def _ensure_bm25_ready(self) -> None:
        if self._bm25 is not None:
            return

        payload = self.collection.get(include=["documents", "metadatas"])
        docs = payload.get("documents", []) or []
        metas = payload.get("metadatas", []) or []
        ids = payload.get("ids", []) or []

        if not docs:
            raise RuntimeError("Collection is empty. Run ingestion first.")

        tokenized = [self._tokenize(doc) for doc in docs]

        self._bm25 = BM25Okapi(tokenized)
        self._bm25_docs = docs
        self._bm25_metas = metas
        self._bm25_ids = ids

    def retrieve_dense(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        query_emb = self.embedder.encode(
            ["Represent this query for searching relevant passages: " + query],
            normalize_embeddings=True,
        )

        results = self.collection.query(
            query_embeddings=query_emb.tolist(),
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]

        out: List[Dict[str, Any]] = []
        for cid, doc, meta, distance in zip(ids, docs, metas, distances):
            out.append(
                {
                    "id": cid,
                    "doc": doc,
                    "meta": meta,
                    "dense_score": 1.0 - float(distance),
                    "bm25_score": 0.0,
                }
            )
        return out

    def retrieve_bm25(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        self._ensure_bm25_ready()
        assert self._bm25 is not None

        query_tokens = self._tokenize(query)
        scores = self._bm25.get_scores(query_tokens)
        if len(scores) == 0:
            return []

        top_indices = np.argsort(scores)[::-1][:top_k]
        out: List[Dict[str, Any]] = []

        for idx in top_indices:
            out.append(
                {
                    "id": self._bm25_ids[idx],
                    "doc": self._bm25_docs[idx],
                    "meta": self._bm25_metas[idx],
                    "dense_score": 0.0,
                    "bm25_score": float(scores[idx]),
                }
            )

        return out

    @staticmethod
    def _minmax(values: Sequence[float]) -> List[float]:
        if not values:
            return []
        vmin = min(values)
        vmax = max(values)
        if np.isclose(vmin, vmax):
            return [1.0 for _ in values]
        return [(v - vmin) / (vmax - vmin) for v in values]

    def hybrid_retrieve(
        self,
        query: str,
        dense_k: int = 20,
        bm25_k: int = 20,
        alpha: float = 0.65,
        out_k: int = 25,
    ) -> List[Dict[str, Any]]:
        dense = self.retrieve_dense(query, top_k=dense_k)
        bm25 = self.retrieve_bm25(query, top_k=bm25_k)

        merged: Dict[str, Dict[str, Any]] = {}
        for item in dense + bm25:
            cid = item["id"]
            if cid not in merged:
                merged[cid] = item
            else:
                merged[cid]["dense_score"] = max(merged[cid]["dense_score"], item["dense_score"])
                merged[cid]["bm25_score"] = max(merged[cid]["bm25_score"], item["bm25_score"])

        if not merged:
            return []

        dense_norm = self._minmax([v["dense_score"] for v in merged.values()])
        bm25_norm = self._minmax([v["bm25_score"] for v in merged.values()])

        for item, d, b in zip(merged.values(), dense_norm, bm25_norm):
            item["hybrid_score"] = alpha * d + (1.0 - alpha) * b

        ranked = sorted(merged.values(), key=lambda x: x["hybrid_score"], reverse=True)
        return ranked[:out_k]

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_n: int = 8,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        if not candidates:
            return []

        pairs = [[query, item["doc"]] for item in candidates]
        scores = self.reranker.predict(pairs)

        ranked: List[Tuple[float, str, Dict[str, Any]]] = []
        for score, item in zip(scores, candidates):
            ranked.append((float(score), item["doc"], item["meta"]))

        ranked.sort(key=lambda x: x[0], reverse=True)
        return [(doc, meta) for _, doc, meta in ranked[:top_n]]

    @staticmethod
    def deduplicate_by_standard(
        ranked_results: List[Tuple[str, Dict[str, Any]]],
        max_standards: int = 5,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        seen: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for doc, meta in ranked_results:
            sid = str(meta.get("standard_id", "")).strip()
            if sid and sid not in seen:
                seen[sid] = (doc, meta)
            if len(seen) >= max_standards:
                break
        return list(seen.values())

    def generate_answer(self, query: str, context_items: List[Tuple[str, Dict[str, Any]]]) -> str:
        if not context_items:
            return "No relevant standards were found."

        context = "\n\n".join(
            [
                f"Standard: {meta.get('standard_id', 'Unknown')} - {meta.get('title', 'Untitled')}\n"
                f"Details: {doc[:500]}"
                for doc, meta in context_items
            ]
        )

        if self.groq_client is None:
            lines = [
                "Groq API key not set. Showing retrieved standards only:",
            ]
            for _, meta in context_items:
                sid = meta.get("standard_id", "Unknown")
                title = meta.get("title", "Untitled")
                lines.append(f"- {sid}: {title}")
            return "\n".join(lines)

        prompt = f"""You are a BIS (Bureau of Indian Standards) expert for building materials.

Given this product description: \"{query}\"

Relevant BIS standards found:
{context}

List the top 3-5 most applicable BIS standards for this product.
For each, provide:
1. Standard number (e.g., IS 269)
2. Title
3. One-sentence rationale why it applies

Be precise. Only recommend standards present in the context above."""

        response = self.groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=600,
            temperature=0.1,
        )
        return response.choices[0].message.content or ""

    def recommend(
        self,
        query: str,
        include_answer: bool = True,
        max_standards: int = 5,
    ) -> Dict[str, Any]:
        start = time.time()

        candidates = self.hybrid_retrieve(query=query, dense_k=20, bm25_k=20, alpha=0.65, out_k=24)
        reranked = self.rerank(query=query, candidates=candidates, top_n=10)
        deduped = self.deduplicate_by_standard(reranked, max_standards=max_standards)

        standard_ids = [meta.get("standard_id", "") for _, meta in deduped if meta.get("standard_id")]

        answer = ""
        if include_answer:
            answer = self.generate_answer(query, deduped)

        latency = time.time() - start
        return {
            "standards": standard_ids,
            "answer": answer,
            "latency": latency,
            "context_items": deduped,
        }


_ENGINE: Optional[RagEngine] = None


def get_engine() -> RagEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = RagEngine()
    return _ENGINE


def recommend(query: str, include_answer: bool = True, max_standards: int = 5) -> Dict[str, Any]:
    engine = get_engine()
    return engine.recommend(query=query, include_answer=include_answer, max_standards=max_standards)
