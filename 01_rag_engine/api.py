from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from config import RAGConfig
from generator import RAGGenerator
from ingest import SQLiteKnowledgeStore, load_directory
from retriever import Embedder, HybridRetriever, Reranker

DOCS_DIR = ENGINE_DIR / "data" / "public_docs"
DB_PATH = ENGINE_DIR / "data" / "index" / "rag_index.sqlite3"


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: Literal["vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)


class RAGEngineService:
    def __init__(self, force_offline: bool | None = None) -> None:
        self.config = RAGConfig.from_env(force_offline=force_offline)
        self.store = SQLiteKnowledgeStore(DB_PATH)
        self.embedder = Embedder(self.config)
        self.reranker = Reranker(self.config)
        self.retriever: HybridRetriever | None = None
        self.generator: RAGGenerator | None = None
        self.ensure_indexed()

    def ensure_indexed(self, force_rebuild: bool = False) -> dict[str, int]:
        stats = self.store.stats()
        if force_rebuild or stats["children"] == 0:
            parents, children = load_directory(
                DOCS_DIR,
                parent_chunk_size=self.config.parent_chunk_size,
                child_chunk_size=self.config.child_chunk_size,
                child_overlap=self.config.child_overlap,
            )
            vectors = self.embedder.embed_texts([c.text for c in children])
            self.store.clear()
            self.store.upsert_all(parents, children, vectors)
        parents_map, children_list, vectors_list = self.store.load_all()
        self.retriever = HybridRetriever(
            config=self.config,
            parents=parents_map,
            children=children_list,
            embeddings=vectors_list,
            embedder=self.embedder,
            reranker=self.reranker,
        )
        self.generator = RAGGenerator(self.config, self.retriever)
        return self.store.stats()


service = RAGEngineService()
app = FastAPI(title="rag-serving-kit | 01_rag_engine", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "offline_mode": service.config.offline_mode,
        "index": service.store.stats(),
    }


@app.post("/reindex")
def reindex() -> dict:
    stats = service.ensure_indexed(force_rebuild=True)
    return {"status": "reindexed", "index": stats}


@app.post("/query")
def query(req: QueryRequest) -> dict:
    assert service.generator is not None
    res = service.generator.answer(query=req.query, mode=req.mode, top_k=req.top_k)
    return {
        "query": res.query,
        "answer": res.answer,
        "refused": res.refused,
        "refusal_reason": res.refusal_reason,
        "mode": res.mode,
        "top_score": round(res.top_score, 4),
        "citations": res.citations,
        "latency_ms": res.latency_ms,
        "estimated_cost_cny": res.estimated_cost_cny,
        "hits": [
            {
                "citation": it.citation,
                "score": round(it.score, 4),
                "is_table": it.child.is_table,
                "snippet": it.child.text[:160],
            }
            for it in res.retrieved
        ],
    }
