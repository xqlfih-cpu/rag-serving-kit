from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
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
LEARN_HTML_PATH = ENGINE_DIR / "learn_studio.html"

ALLOWED_CODE_FILES: dict[str, Path] = {
    "ingest.py": ENGINE_DIR / "ingest.py",
    "retriever.py": ENGINE_DIR / "retriever.py",
    "generator.py": ENGINE_DIR / "generator.py",
    "api.py": ENGINE_DIR / "api.py",
    "config.py": ENGINE_DIR / "config.py",
    "eval/run_eval.py": ENGINE_DIR / "eval" / "run_eval.py",
}


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: Literal["vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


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
app = FastAPI(title="rag-serving-kit | 01_rag_engine", version="0.2.0")


def _serialize_response(res) -> dict:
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
                "vector_score": round(it.vector_score, 4),
                "bm25_score": round(it.bm25_score, 4),
                "rerank_score": round(it.rerank_score, 4) if it.rerank_score is not None else None,
                "is_table": it.child.is_table,
                "snippet": it.child.text[:200],
            }
            for it in res.retrieved
        ],
    }


@app.get("/", response_class=HTMLResponse)
@app.get("/learn", response_class=HTMLResponse)
def learn_studio() -> HTMLResponse:
    if not LEARN_HTML_PATH.is_file():
        raise HTTPException(status_code=404, detail="learn_studio.html not found")
    return HTMLResponse(content=LEARN_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "offline_mode": service.config.offline_mode,
        "min_retrieval_score": service.config.min_retrieval_score,
        "index": service.store.stats(),
    }


@app.post("/reindex")
def reindex() -> dict:
    stats = service.ensure_indexed(force_rebuild=True)
    return {"status": "reindexed", "index": stats}


@app.post("/query")
def query(req: QueryRequest) -> dict:
    assert service.generator is not None
    res = service.generator.answer(
        query=req.query,
        mode=req.mode,
        top_k=req.top_k,
        min_score=req.min_score,
    )
    return _serialize_response(res)


@app.post("/compare")
def compare(req: CompareRequest) -> dict:
    """Run the same query across vector / hybrid / hybrid_rerank side-by-side for learning & ablation."""
    assert service.generator is not None
    threshold = service.config.min_retrieval_score if req.min_score is None else req.min_score
    results = {}
    for mode in ("vector", "hybrid", "hybrid_rerank"):
        res = service.generator.answer(
            query=req.query,
            mode=mode,
            top_k=req.top_k,
            min_score=threshold,
        )
        results[mode] = _serialize_response(res)
    return {
        "query": req.query,
        "threshold": threshold,
        "offline_mode": service.config.offline_mode,
        "results": results,
    }


@app.get("/code")
def read_code_slice(
    file: str = Query(..., description="Whitelisted relative path inside 01_rag_engine"),
    start: int = Query(1, ge=1, le=2000),
    end: int = Query(80, ge=1, le=2000),
) -> dict:
    target = ALLOWED_CODE_FILES.get(file)
    if target is None or not target.is_file():
        raise HTTPException(status_code=400, detail="Unsupported code file")
    lines = target.read_text(encoding="utf-8").splitlines()
    s = max(1, min(start, len(lines)))
    e = max(s, min(end, len(lines), s + 120))
    return {
        "file": file,
        "abs_path": str(target),
        "start": s,
        "end": e,
        "total_lines": len(lines),
        "lines": [{"no": idx, "text": lines[idx - 1]} for idx in range(s, e + 1)],
    }
