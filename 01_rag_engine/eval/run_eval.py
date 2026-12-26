from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ENGINE_DIR = EVAL_DIR.parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from config import RAGConfig
from generator import RAGGenerator
from ingest import SQLiteKnowledgeStore, load_directory
from retriever import Embedder, HybridRetriever, Reranker, RetrievalMode


def load_dataset(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def _hit_rank(expected_doc: str, expected_keywords: list[str], retrieved: list) -> int | None:
    """Return 1-based rank of first retrieved item matching expected_doc and >=1 keyword."""
    for rank, item in enumerate(retrieved, start=1):
        if item.child.doc_id != expected_doc:
            continue
        combined = f"{item.child.text}\n{item.parent_text}"
        if not expected_keywords or any(kw.lower() in combined.lower() for kw in expected_keywords):
            return rank
    return None


def evaluate_mode(
    mode: RetrievalMode,
    dataset: list[dict],
    generator: RAGGenerator,
    top_k: int = 5,
    workers: int = 1,
) -> dict:
    answerable = [d for d in dataset if not d["should_refuse"]]
    unanswerable = [d for d in dataset if d["should_refuse"]]

    hits_at_k = 0
    mrr_sum = 0.0
    answered_ok = 0
    cited_ok = 0
    answer_kw_ok = 0
    false_refusals = 0
    true_refusals = 0
    latencies: list[float] = []
    total_cost = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    failures: list[dict] = []
    samples: list[dict] = []

    def _run_one(row: dict):
        return row, generator.answer(query=row["query"], mode=mode, top_k=top_k)

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pairs = list(ex.map(_run_one, dataset))
    else:
        pairs = [_run_one(row) for row in dataset]

    for row, resp in pairs:
        latencies.append(resp.latency_ms)
        total_cost += resp.estimated_cost_cny
        total_prompt_tokens += resp.prompt_tokens
        total_completion_tokens += resp.completion_tokens

        if row["should_refuse"]:
            if resp.refused:
                true_refusals += 1
            else:
                failures.append(
                    {
                        "id": row["id"],
                        "type": "missed_refusal",
                        "query": row["query"],
                        "top_score": round(resp.top_score, 3),
                        "top_doc": resp.retrieved[0].child.doc_id if resp.retrieved else "",
                    }
                )
            if len([s for s in samples if s["kind"] == "refusal"]) < 1:
                samples.append({"kind": "refusal", "id": row["id"], "query": row["query"], "refused": resp.refused, "top_score": round(resp.top_score, 3), "latency_ms": resp.latency_ms, "answer": resp.answer, "citations": resp.citations})
        else:
            rank = _hit_rank(row["expected_doc"], row["expected_keywords"], resp.retrieved)
            if rank is not None:
                hits_at_k += 1
                mrr_sum += 1.0 / rank
            else:
                failures.append(
                    {
                        "id": row["id"],
                        "type": "retrieval_miss",
                        "query": row["query"],
                        "expected_doc": row["expected_doc"],
                        "top_doc": resp.retrieved[0].child.doc_id if resp.retrieved else "",
                        "top_score": round(resp.top_score, 3),
                    }
                )
            if resp.refused:
                false_refusals += 1
                failures.append(
                    {
                        "id": row["id"],
                        "type": "false_refusal",
                        "query": row["query"],
                        "top_score": round(resp.top_score, 3),
                    }
                )
            else:
                answered_ok += 1
                if resp.citations:
                    cited_ok += 1
                kws = row.get("expected_keywords") or []
                if not kws or any(kw.lower() in resp.answer.lower() for kw in kws):
                    answer_kw_ok += 1
                if len([s for s in samples if s["kind"] == "answer"]) < 2 and row["id"] in {"Q01", "Q15", "Q16", "Q05"}:
                    samples.append({"kind": "answer", "id": row["id"], "query": row["query"], "refused": resp.refused, "top_score": round(resp.top_score, 3), "latency_ms": resp.latency_ms, "answer": resp.answer, "citations": resp.citations})

    n_ans = max(1, len(answerable))
    n_unans = max(1, len(unanswerable))
    avg_latency = sum(latencies) / max(1, len(latencies))

    return {
        "mode": mode,
        "recall_at_5": hits_at_k / n_ans,
        "mrr_at_5": mrr_sum / n_ans,
        "citation_rate": (cited_ok / answered_ok) if answered_ok else 0.0,
        "answer_kw_rate": (answer_kw_ok / answered_ok) if answered_ok else 0.0,
        "refusal_acc": true_refusals / n_unans,
        "false_refusal_rate": false_refusals / n_ans,
        "avg_latency_ms": avg_latency,
        "total_cost_cny": total_cost,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "hits_at_5": hits_at_k,
        "n_answerable": len(answerable),
        "true_refusals": true_refusals,
        "n_unanswerable": len(unanswerable),
        "failures": failures,
        "samples": samples,
    }


def render_report(results: list[dict], config: RAGConfig, index_stats: dict[str, int]) -> str:
    if config.offline_mode:
        mode_label = "离线确定性基线（本地特征哈希向量 + BM25 + 本地词法交叉精排 + 抽取摘要）"
    else:
        emb_lbl = config.embedding_model if config.embedding_api_key else "本地特征哈希向量"
        rr_lbl = config.rerank_model if config.rerank_api_key else "本地词法交叉精排"
        llm_lbl = config.llm_model if config.llm_api_key else "离线抽取摘要"
        mode_label = f"线上真大模型实测（检索：{emb_lbl} + BM25 + {rr_lbl} ｜ 生成：{llm_lbl}）"
    lines = [
        "# 01_rag_engine 50 题黄金评测消融报告",
        "",
        f"- **评测时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **运行模式**：{mode_label}",
        f"- **知识库索引规模**：Parent 块 `{index_stats['parents']}` 个 / Child 块 `{index_stats['children']}` 个（其中完整保留 Markdown 表格块 `{index_stats['table_children']}` 个）",
        f"- **评测样本**：共 50 题（42 题库内事实/表格/场景题 + 8 题库外必拒答题），拒答阈值 `min_retrieval_score = {config.min_retrieval_score}`",
        "",
        "## 一、三组检索架构同口径对比",
        "",
        "| 检索模式 | Recall@5（42题） | MRR@5 | 回答要点命中率 | 引文溯源率 | 库外拒答准确率（8题） | 误拒率（越低越好） | 平均耗时 (ms) | 总估算成本 (¥) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['mode']}` | **{r['recall_at_5']*100:.1f}%** ({r['hits_at_5']}/{r['n_answerable']}) "
            f"| {r['mrr_at_5']:.3f} "
            f"| {r['answer_kw_rate']*100:.1f}% "
            f"| {r['citation_rate']*100:.1f}% "
            f"| **{r['refusal_acc']*100:.1f}%** ({r['true_refusals']}/{r['n_unanswerable']}) "
            f"| {r['false_refusal_rate']*100:.1f}% "
            f"| {r['avg_latency_ms']:.1f} "
            f"| ¥{r['total_cost_cny']:.4f} |"
        )

    best = results[-1] if results else None
    if best and best.get("samples"):
        lines.extend(["", f"## 二、代表性真实问答抽样（模式：`{best['mode']}`）", ""])
        for sp in best["samples"]:
            tag = "库外拒答拦截" if sp["refused"] else "库内溯源作答"
            lines.append(f"### `{sp['id']}`（{tag} · `top_score={sp['top_score']}` · `{sp['latency_ms']:.1f}ms`）")
            lines.append(f"- **提问**：{sp['query']}")
            lines.append(f"- **回答**：\n\n> " + sp["answer"].replace("\n", "\n> "))
            if sp["citations"]:
                lines.append(f"- **核验通过引文**：" + " / ".join(f"`[{c}]`" for c in sp["citations"]))
            lines.append("")

    lines.extend(["", "## 三、错误与边界 Case 诊断", ""])
    for r in results:
        lines.append(f"### 模式 `{r['mode']}`（异常项：{len(r['failures'])} 条）")
        if not r["failures"]:
            lines.append("- 无失败用例。")
        else:
            for f in r["failures"][:10]:
                lines.append(f"- `{f['id']}` [{f['type']}] {f['query']} (top_score={f.get('top_score')}, top_doc={f.get('top_doc', '')})")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 50-question ablation benchmark for 01_rag_engine.")
    parser.add_argument("--offline", action="store_true", help="Force deterministic offline mode without API calls.")
    parser.add_argument("--online", action="store_true", help="Force online LLM mode using configured API keys.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent workers in online mode.")
    parser.add_argument("--output", type=str, default=str(EVAL_DIR / "eval_report.md"), help="Output Markdown report path.")
    args = parser.parse_args()

    force_off = True if args.offline else (False if args.online else None)
    config = RAGConfig.from_env(force_offline=force_off)
    docs_dir = ENGINE_DIR / "data" / "public_docs"
    dataset_path = EVAL_DIR / "dataset_50.jsonl"

    parents, children = load_directory(
        docs_dir,
        parent_chunk_size=config.parent_chunk_size,
        child_chunk_size=config.child_chunk_size,
        child_overlap=config.child_overlap,
    )
    embedder = Embedder(config)
    vectors = embedder.embed_texts([c.text for c in children])

    store = SQLiteKnowledgeStore(":memory:")
    store.upsert_all(parents, children, vectors)
    parents_map, children_list, vectors_list = store.load_all()
    stats = store.stats()

    retriever = HybridRetriever(
        config=config,
        parents=parents_map,
        children=children_list,
        embeddings=vectors_list,
        embedder=embedder,
        reranker=Reranker(config),
    )
    generator = RAGGenerator(config, retriever)
    dataset = load_dataset(dataset_path)

    modes: list[RetrievalMode] = ["vector", "hybrid", "hybrid_rerank"]
    workers = 1 if config.offline_mode else max(1, min(6, args.workers))
    results = [evaluate_mode(m, dataset, generator, top_k=config.top_k, workers=workers) for m in modes]

    report_md = render_report(results, config, stats)
    out_path = Path(args.output)
    out_path.write_text(report_md, encoding="utf-8")

    print(report_md)
    print(f"[OK] Report saved to: {out_path}")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
