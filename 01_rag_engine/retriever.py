from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import httpx

from config import RAGConfig
from ingest import ChildChunk, ParentChunk

try:
    import jieba  # type: ignore

    _HAS_JIEBA = True
except ImportError:
    _HAS_JIEBA = False


CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
ALNUM_RE = re.compile(r"[a-zA-Z0-9]+(?:[.+/%-][a-zA-Z0-9]+)*")

ZH_STOPWORDS = frozenset(
    {
        "的",
        "了",
        "吗",
        "呢",
        "啊",
        "呀",
        "吧",
        "和",
        "与",
        "及",
        "或",
        "在",
        "是",
        "有",
        "我",
        "你",
        "他",
        "她",
        "它",
        "什么",
        "怎么",
        "如何",
        "可以",
        "请问",
        "一下",
        "是否",
        "哪些",
        "多少",
        "需要",
        "应该",
        "一般",
    }
)

RetrievalMode = Literal["vector", "hybrid", "hybrid_rerank"]


def tokenize_zh_en(text: str) -> list[str]:
    """Chinese + English tokenizer: optional jieba + CJK bigrams + numeric/alnum terms."""
    lowered = text.lower()
    tokens: list[str] = []

    # 1) Alphanumeric, legal codes & percentages (e.g., 21.75, 150%, 2n, 12333)
    for m in ALNUM_RE.findall(lowered):
        tokens.append(m)

    # 2) CJK segmentation + bigrams/trigrams (high recall on legal compound terms)
    for run in CJK_RUN_RE.findall(lowered):
        if _HAS_JIEBA:
            for w in jieba.lcut(run):
                if len(w) >= 2 and w not in ZH_STOPWORDS:
                    tokens.append(w)
        if len(run) == 1:
            if run not in ZH_STOPWORDS:
                tokens.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in ZH_STOPWORDS:
                    tokens.append(bg)
            for i in range(len(run) - 2):
                tg = run[i : i + 3]
                tokens.append(tg)
    return tokens


def content_bigrams(text: str) -> set[str]:
    """Meaningful lexical units for cross-overlap scoring and refusal calibration."""
    lowered = text.lower()
    units: set[str] = set()
    for m in ALNUM_RE.findall(lowered):
        units.add(m)
    for run in CJK_RUN_RE.findall(lowered):
        if len(run) >= 2:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in ZH_STOPWORDS:
                    units.add(bg)
    return units


class BM25Index:
    """Pure-Python Okapi BM25 retriever (zero external dependency)."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(documents)
        self.doc_tokens = [tokenize_zh_en(doc) for doc in documents]
        self.doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 0.0

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - cnt + 0.5) / (cnt + 0.5))
            for term, cnt in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q_tokens = tokenize_zh_en(query)
        if not q_tokens or self.n_docs == 0:
            return []
        scores: list[tuple[int, float]] = []
        for idx in range(self.n_docs):
            dl = self.doc_lens[idx]
            if dl == 0:
                continue
            tf_map = self.doc_freqs[idx]
            score = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class Embedder:
    """OpenAI-compatible Embedding client with deterministic offline fallback."""

    def __init__(self, config: RAGConfig, offline_dim: int = 256) -> None:
        self.config = config
        self.offline_dim = offline_dim

    def _offline_embed(self, text: str) -> list[float]:
        vec = [0.0] * self.offline_dim
        tokens = tokenize_zh_en(text)
        if not tokens:
            return vec
        counts = Counter(tokens)
        for tok, cnt in counts.items():
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.offline_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.0 + math.log(cnt)
            # Slightly higher weight for exact numbers/codes
            if any(ch.isdigit() for ch in tok):
                weight *= 1.35
            vec[bucket] += sign * weight
        return _l2_normalize(vec)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self.config.offline_mode or not self.config.embedding_api_key:
            return [self._offline_embed(t) for t in texts]

        headers = {
            "Authorization": f"Bearer {self.config.embedding_api_key}",
            "Content-Type": "application/json",
        }
        vectors: list[list[float]] = []
        batch_size = 32
        with httpx.Client(timeout=self.config.http_timeout) as client:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                resp = client.post(
                    f"{self.config.embedding_base_url}/embeddings",
                    headers=headers,
                    json={"model": self.config.embedding_model, "input": batch},
                )
                resp.raise_for_status()
                data = resp.json()["data"]
                data.sort(key=lambda item: item["index"])
                for item in data:
                    vectors.append(_l2_normalize([float(x) for x in item["embedding"]]))
        return vectors


class Reranker:
    """Standard /v1/rerank API client with deterministic lexical cross-scorer fallback."""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config

    def _offline_score(self, query: str, chunk: ChildChunk) -> float:
        q_units = content_bigrams(query)
        if not q_units:
            return 0.0
        doc_units = content_bigrams(chunk.text)
        sec_units = content_bigrams(chunk.section)

        hit_doc = q_units & doc_units
        hit_sec = q_units & sec_units
        coverage = len(hit_doc) / len(q_units)
        sec_coverage = len(hit_sec) / len(q_units)

        # Exact numeric / key-term match boost
        q_nums = {u for u in q_units if any(ch.isdigit() for ch in u)}
        num_bonus = 0.15 * (len(q_nums & doc_units) / len(q_nums)) if q_nums else 0.0

        # Exact contiguous substring bonus for 2-4 char CJK query phrases
        q_phrases = [run for run in CJK_RUN_RE.findall(query.lower()) if len(run) >= 3]
        phrase_hits = 0
        lowered_doc = chunk.text.lower()
        for ph in q_phrases:
            for i in range(0, len(ph) - 2):
                if ph[i : i + 3] in lowered_doc:
                    phrase_hits += 1
                    break
        phrase_bonus = 0.15 * (phrase_hits / len(q_phrases)) if q_phrases else 0.0

        raw = 0.65 * coverage + 0.25 * sec_coverage + num_bonus + phrase_bonus
        return max(0.0, min(1.0, raw))

    def rerank(self, query: str, candidates: list[ChildChunk]) -> list[tuple[int, float]]:
        if not candidates:
            return []
        if not self.config.offline_mode and self.config.rerank_api_key and self.config.rerank_base_url:
            try:
                headers = {
                    "Authorization": f"Bearer {self.config.rerank_api_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": self.config.rerank_model,
                    "query": query,
                    "documents": [c.text for c in candidates],
                    "top_n": len(candidates),
                }
                with httpx.Client(timeout=self.config.http_timeout) as client:
                    resp = client.post(self.config.rerank_base_url, headers=headers, json=payload)
                    resp.raise_for_status()
                    results = resp.json().get("results", [])
                scored = [(int(r["index"]), float(r["relevance_score"])) for r in results]
                scored.sort(key=lambda x: x[1], reverse=True)
                if scored:
                    return scored
            except Exception:
                # Safe degradation to deterministic local reranker
                pass

        scored = [(idx, self._offline_score(query, chunk)) for idx, chunk in enumerate(candidates)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


@dataclass
class RetrievedItem:
    child: ChildChunk
    parent_text: str
    score: float
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float | None = None

    @property
    def citation(self) -> str:
        return self.child.citation


class HybridRetriever:
    """Supports ablation across vector / hybrid (BM25+Vector RRF) / hybrid_rerank."""

    def __init__(
        self,
        config: RAGConfig,
        parents: dict[str, ParentChunk],
        children: list[ChildChunk],
        embeddings: list[list[float]],
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.config = config
        self.parents = parents
        self.children = children
        self.embeddings = embeddings
        self.embedder = embedder or Embedder(config)
        self.reranker = reranker or Reranker(config)
        self.bm25 = BM25Index([c.text for c in children])

    def _vector_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        q_vec = self.embedder.embed_texts([query])[0]
        scored = [(idx, max(0.0, _cosine(q_vec, vec))) for idx, vec in enumerate(self.embeddings)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
    ) -> list[RetrievedItem]:
        k = top_k or self.config.top_k
        pool_k = max(k * 3, 12)
        vec_hits = self._vector_search(query, top_k=pool_k)
        vec_map = {idx: sc for idx, sc in vec_hits}

        if mode == "vector":
            items: list[RetrievedItem] = []
            for idx, v_sc in vec_hits[:k]:
                ch = self.children[idx]
                p_txt = self.parents[ch.parent_id].text if ch.parent_id in self.parents else ch.text
                items.append(RetrievedItem(child=ch, parent_text=p_txt, score=v_sc, vector_score=v_sc))
            return items

        bm25_hits = self.bm25.search(query, top_k=pool_k)
        bm25_map = {idx: sc for idx, sc in bm25_hits}

        # Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[int, float] = {}
        rrf_k = self.config.rrf_k
        for rank, (idx, _) in enumerate(vec_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        fused_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:pool_k]

        if mode == "hybrid":
            items = []
            for idx in fused_indices[:k]:
                ch = self.children[idx]
                p_txt = self.parents[ch.parent_id].text if ch.parent_id in self.parents else ch.text
                v_sc = vec_map.get(idx, 0.0)
                b_sc = bm25_map.get(idx, 0.0)
                # Use absolute BM25 saturation (not query-local max) so out-of-domain noise stays low
                b_sat = (b_sc / (b_sc + 12.0)) if b_sc > 0.0 else 0.0
                calibrated = min(1.0, 0.55 * v_sc + 0.45 * b_sat)
                items.append(
                    RetrievedItem(
                        child=ch,
                        parent_text=p_txt,
                        score=calibrated,
                        vector_score=v_sc,
                        bm25_score=b_sc,
                    )
                )
            return items

        # mode == "hybrid_rerank"
        cand_chunks = [self.children[i] for i in fused_indices]
        reranked = self.reranker.rerank(query, cand_chunks)
        items = []
        for local_idx, r_score in reranked[:k]:
            global_idx = fused_indices[local_idx]
            ch = self.children[global_idx]
            p_txt = self.parents[ch.parent_id].text if ch.parent_id in self.parents else ch.text
            items.append(
                RetrievedItem(
                    child=ch,
                    parent_text=p_txt,
                    score=r_score,
                    vector_score=vec_map.get(global_idx, 0.0),
                    bm25_score=bm25_map.get(global_idx, 0.0),
                    rerank_score=r_score,
                )
            )
        return items
