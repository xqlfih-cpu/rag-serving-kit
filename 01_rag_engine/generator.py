from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import httpx

from config import RAGConfig
from retriever import HybridRetriever, RetrievalMode, RetrievedItem, content_bigrams


CITATION_RE = re.compile(r"\[([^\[\]]+#[^\[\]]+)\]")

SYSTEM_PROMPT = """你是一位严谨的企业知识库问答助手。请严格遵循以下规则：
1. 只能依据【参考资料】中的事实作答，严禁编造资料中未提及的条款、数字或结论。
2. 每一条关键结论末尾必须用方括号标注精确来源，格式为：[文档名#章节名]（直接复制参考资料标头里的来源标识）。
3. 如果参考资料不足以回答用户问题，必须明确回复「现有知识库中未检索到足够依据，无法确认」，不要猜测。
4. 回答简洁、结构化，优先列核心结论与关键数字。"""


@dataclass
class RAGResponse:
    query: str
    answer: str
    refused: bool
    refusal_reason: str
    mode: RetrievalMode
    top_score: float
    citations: list[str] = field(default_factory=list)
    retrieved: list[RetrievedItem] = field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_cny: float = 0.0


def verify_citations(answer: str, retrieved: list[RetrievedItem]) -> list[str]:
    """Deterministic guard: keep only citations actually present in retrieved context."""
    allowed = {item.citation for item in retrieved}
    found = CITATION_RE.findall(answer)
    valid: list[str] = []
    for c in found:
        if c in allowed and c not in valid:
            valid.append(c)
    return valid


class RAGGenerator:
    """Grounded generator with deterministic refusal gate, citation verification & cost tracking."""

    def __init__(self, config: RAGConfig, retriever: HybridRetriever) -> None:
        self.config = config
        self.retriever = retriever

    def _build_context(self, items: list[RetrievedItem], max_parents: int = 3) -> str:
        seen_parents: set[str] = set()
        parts: list[str] = []
        for item in items:
            pid = item.child.parent_id
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            parts.append(f"--- 来源标识: [{item.citation}] ---\n{item.parent_text}")
            if len(seen_parents) >= max_parents:
                break
        return "\n\n".join(parts)

    def _offline_synthesize(self, query: str, items: list[RetrievedItem]) -> str:
        """Deterministic grounded extractive summary for zero-API CI / offline verification."""
        q_units = content_bigrams(query)
        bullets: list[str] = []
        used_citations: set[str] = set()

        for item in items[:3]:
            if item.score < self.config.min_retrieval_score * 0.7:
                continue
            lines = [ln.strip() for ln in item.child.text.splitlines() if ln.strip() and not ln.startswith("【")]
            scored_lines: list[tuple[int, str]] = []
            for ln in lines:
                overlap = len(q_units & content_bigrams(ln))
                scored_lines.append((overlap, ln))
            scored_lines.sort(key=lambda x: x[0], reverse=True)
            snippet = " ".join(ln for _, ln in scored_lines[:2])
            if len(snippet) > 180:
                snippet = snippet[:180] + "..."
            bullets.append(f"- {snippet} [{item.citation}]")
            used_citations.add(item.citation)

        if not bullets:
            top = items[0]
            first_line = top.child.text.splitlines()[-1][:160]
            bullets.append(f"- {first_line} [{top.citation}]")

        return "依据知识库检索到的公开规则，核心要点如下：\n" + "\n".join(bullets)

    def _call_llm(self, query: str, context: str) -> tuple[str, int, int]:
        headers = {
            "Authorization": f"Bearer {self.config.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.llm_model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"【参考资料】\n{context}\n\n【用户问题】\n{query}",
                },
            ],
        }
        with httpx.Client(timeout=self.config.http_timeout) as client:
            resp = client.post(
                f"{self.config.llm_base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        return (
            content,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )

    def answer(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> RAGResponse:
        t0 = time.perf_counter()
        threshold = self.config.min_retrieval_score if min_score is None else min_score
        items = self.retriever.retrieve(query=query, mode=mode, top_k=top_k)
        top_score = items[0].score if items else 0.0

        # Deterministic refusal gate: refuse BEFORE LLM call to eliminate hallucination & cost
        if not items or top_score < threshold:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RAGResponse(
                query=query,
                answer=(
                    "现有知识库中未检索到足够相关的权威依据，为避免编造已自动拒答。"
                    "请确认该问题属于当前知识库覆盖范围，或补充更多关键词。"
                ),
                refused=True,
                refusal_reason=f"top_score={top_score:.3f} < threshold={threshold:.3f}",
                mode=mode,
                top_score=top_score,
                citations=[],
                retrieved=items,
                latency_ms=round(elapsed, 2),
            )

        context = self._build_context(items)
        prompt_tokens = 0
        completion_tokens = 0
        est_cost = 0.0

        if self.config.offline_mode or not self.config.llm_api_key:
            text = self._offline_synthesize(query, items)
        else:
            text, prompt_tokens, completion_tokens = self._call_llm(query, context)
            # DeepSeek standard approx pricing: ~¥2/1M input, ~¥8/1M output
            est_cost = (prompt_tokens * 2.0 + completion_tokens * 8.0) / 1_000_000.0

        verified = verify_citations(text, items)
        # If online LLM forgot citation brackets, deterministically append verified source list
        if not verified and items:
            fallback_cites = list(dict.fromkeys(it.citation for it in items[:2]))
            text = text + "\n\n参考来源：" + " ".join(f"[{c}]" for c in fallback_cites)
            verified = verify_citations(text, items)

        elapsed = (time.perf_counter() - t0) * 1000.0
        return RAGResponse(
            query=query,
            answer=text,
            refused=False,
            refusal_reason="",
            mode=mode,
            top_score=top_score,
            citations=verified,
            retrieved=items,
            latency_ms=round(elapsed, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_cny=round(est_cost, 6),
        )
