from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(env_path: Path) -> None:
    """Zero-dependency .env loader (does not overwrite existing OS env vars)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class RAGConfig:
    offline_mode: bool = True
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"
    rerank_base_url: str = "https://api.siliconflow.cn/v1/rerank"
    rerank_api_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    min_retrieval_score: float = 0.22
    top_k: int = 5
    child_chunk_size: int = 320
    child_overlap: int = 60
    parent_chunk_size: int = 1100
    rrf_k: int = 60
    http_timeout: float = 25.0

    @classmethod
    def from_env(cls, root_dir: Path | None = None, force_offline: bool | None = None) -> "RAGConfig":
        if root_dir is None:
            root_dir = Path(__file__).resolve().parent.parent
        load_dotenv(root_dir / ".env")

        env_offline = os.getenv("RAG_OFFLINE_MODE", "1").strip().lower() in {"1", "true", "yes"}
        llm_key = (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip()
        emb_key = os.getenv("EMBEDDING_API_KEY", "").strip()
        rerank_key = os.getenv("RERANK_API_KEY", "").strip()

        if force_offline is not None:
            offline = force_offline
        else:
            # Automatically stay offline if API keys are missing
            offline = env_offline or (not emb_key and not llm_key)

        return cls(
            offline_mode=offline,
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/"),
            llm_api_key=llm_key,
            llm_model=os.getenv("LLM_MODEL", "deepseek-flash"),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/"),
            embedding_api_key=emb_key,
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
            rerank_base_url=os.getenv("RERANK_BASE_URL", "https://api.siliconflow.cn/v1/rerank").rstrip("/"),
            rerank_api_key=rerank_key,
            rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
            min_retrieval_score=float(os.getenv("RAG_MIN_RETRIEVAL_SCORE", "0.22")),
            top_k=int(os.getenv("RAG_TOP_K", "5")),
        )
