from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "01_rag_engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from config import RAGConfig
from generator import RAGGenerator, verify_citations
from ingest import SQLiteKnowledgeStore, chunk_markdown_document, load_directory
from retriever import Embedder, HybridRetriever, Reranker


def _build_offline_generator() -> tuple[RAGGenerator, SQLiteKnowledgeStore]:
    cfg = RAGConfig.from_env(root_dir=ROOT, force_offline=True)
    parents, children = load_directory(
        ENGINE_DIR / "data" / "public_docs",
        parent_chunk_size=cfg.parent_chunk_size,
        child_chunk_size=cfg.child_chunk_size,
        child_overlap=cfg.child_overlap,
    )
    embedder = Embedder(cfg)
    vecs = embedder.embed_texts([c.text for c in children])
    store = SQLiteKnowledgeStore(":memory:")
    store.upsert_all(parents, children, vecs)
    p_map, c_list, v_list = store.load_all()
    retriever = HybridRetriever(cfg, p_map, c_list, v_list, embedder=embedder, reranker=Reranker(cfg))
    return RAGGenerator(cfg, retriever), store


def test_markdown_table_stays_atomic_in_single_child_chunk() -> None:
    sample = """# 规则总览
## 表格测试
前置说明文字。

| 列A | 列B | 列C |
| :--- | :---: | :---: |
| 行1数据 | 150% | 不可调休 |
| 行2数据 | 200% | 可补休 |
| 行3数据 | 300% | 绝对不能调休 |

后置说明文字。
"""
    parents, children = chunk_markdown_document("demo.md", sample, child_chunk_size=60, child_overlap=10)
    table_children = [c for c in children if c.is_table]
    assert len(table_children) == 1
    assert "行1数据" in table_children[0].text
    assert "行3数据" in table_children[0].text
    assert any(p.has_table for p in parents)
    assert all(c.parent_id in {p.parent_id for p in parents} for c in children)


def test_sqlite_roundtrip_and_public_corpus_stats() -> None:
    gen, store = _build_offline_generator()
    stats = store.stats()
    assert stats["parents"] >= 15
    assert stats["children"] >= stats["parents"]
    assert stats["table_children"] >= 5
    store.close()


def test_in_domain_query_returns_grounded_citations() -> None:
    gen, store = _build_offline_generator()
    resp = gen.answer("签2年劳动合同，试用期最长不能超过几个月？", mode="hybrid_rerank")
    assert resp.refused is False
    assert len(resp.citations) >= 1
    assert any("01_劳动合同订立与试用期.md#" in c for c in resp.citations)
    assert "2 个月" in resp.retrieved[0].parent_text or "2 个月" in resp.answer
    store.close()


def test_out_of_domain_query_triggers_deterministic_refusal() -> None:
    gen, store = _build_offline_generator()
    resp = gen.answer("正宗上海红烧肉的炒糖色火候和放冰糖步骤是什么？", mode="hybrid_rerank")
    assert resp.refused is True
    assert resp.citations == []
    assert "拒答" in resp.answer
    store.close()


def test_verify_citations_strips_fabricated_sources() -> None:
    gen, store = _build_offline_generator()
    items = gen.retriever.retrieve("法定节假日加班倍率", mode="hybrid_rerank", top_k=3)
    valid_cite = items[0].citation
    fake_answer = f"结论一 [{valid_cite}]；编造来源 [不存在的文档.md#假章节]。"
    verified = verify_citations(fake_answer, items)
    assert verified == [valid_cite]
    store.close()


def test_fastapi_endpoints_work_end_to_end() -> None:
    import api as rag_api

    client = TestClient(rag_api.app)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["index"]["children"] > 0

    q_ok = client.post("/query", json={"query": "法定月计薪天数是多少天？", "mode": "hybrid_rerank"})
    assert q_ok.status_code == 200
    body_ok = q_ok.json()
    assert body_ok["refused"] is False
    assert len(body_ok["citations"]) >= 1

    q_refuse = client.post("/query", json={"query": "明天北京朝阳区降雨概率多少？", "mode": "hybrid_rerank"})
    assert q_refuse.status_code == 200
    assert q_refuse.json()["refused"] is True


def test_learn_studio_compare_and_code_endpoints() -> None:
    import api as rag_api

    client = TestClient(rag_api.app)
    page = client.get("/learn")
    assert page.status_code == 200
    assert "跟着代码学 AI 名词与对外讲解手册" in page.text

    cmp_resp = client.post("/compare", json={"query": "21.75 天月计薪天数怎么来的？", "top_k": 3})
    assert cmp_resp.status_code == 200
    cmp_body = cmp_resp.json()
    assert set(cmp_body["results"].keys()) == {"vector", "hybrid", "hybrid_rerank"}
    assert cmp_body["results"]["hybrid_rerank"]["refused"] is False

    code_ok = client.get("/code", params={"file": "retriever.py", "start": 100, "end": 120})
    assert code_ok.status_code == 200
    assert len(code_ok.json()["lines"]) == 21

    code_bad = client.get("/code", params={"file": "../.env", "start": 1, "end": 10})
    assert code_bad.status_code == 400
