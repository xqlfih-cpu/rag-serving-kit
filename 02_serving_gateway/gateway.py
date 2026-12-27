from __future__ import annotations

import asyncio
import json
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Literal
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

GATEWAY_DIR = Path(__file__).resolve().parent
REPO_ROOT = GATEWAY_DIR.parent
RAG_DIR = REPO_ROOT / "01_rag_engine"
if str(GATEWAY_DIR) not in sys.path:
    sys.path.insert(0, str(GATEWAY_DIR))

from gateway_config import GatewayConfig
from middleware import CircuitBreaker, GatewayMetrics, SQLiteTTLCache, TokenBucketLimiter


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=12000)


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=32)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    stream: bool = False
    bypass_cache: bool = False
    thinking: dict[str, Any] | None = Field(
        default=None,
        description="Optional reasoning/thinking control forwarded to OpenAI-compatible reasoning models (e.g. {'type': 'disabled'}).",
    )
    include_reasoning: bool = Field(
        default=False,
        description="When True, forward delta.reasoning_content chunks in SSE stream alongside delta.content.",
    )
    simulate_primary_failure: bool = Field(
        default=False,
        description="Deterministic chaos-testing switch (mock_mode only) to verify automatic fallback.",
    )


class RAGStreamRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: Literal["vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    stream: bool = True


@dataclass
class UpstreamReply:
    text: str
    model: str
    route: str
    ttft_ms: float
    prompt_tokens: int
    completion_tokens: int


class ServingGatewayService:
    """Async OpenAI-compatible serving gateway with rate-limit, TTL cache, circuit breaker & fallback."""

    def __init__(self, config: GatewayConfig | None = None) -> None:
        self.config = config or GatewayConfig.from_env()
        self.limiter = TokenBucketLimiter(
            rps=self.config.rate_limit_rps,
            burst=self.config.rate_limit_burst,
        )
        self.cache = SQLiteTTLCache(
            db_path=self.config.cache_db_path,
            ttl_sec=self.config.cache_ttl_sec,
            max_entries=self.config.cache_max_entries,
        )
        self.primary_cb = CircuitBreaker(
            name="primary",
            fail_threshold=self.config.circuit_fail_threshold,
            cooldown_sec=self.config.circuit_cooldown_sec,
        )
        self.fallback_cb = CircuitBreaker(
            name="fallback",
            fail_threshold=self.config.circuit_fail_threshold,
            cooldown_sec=self.config.circuit_cooldown_sec,
        )
        self.metrics = GatewayMetrics()
        self._rag_service = None

    def _estimate_tokens(self, text: str) -> int:
        return max(1, int(len(text) * 0.6))

    def _estimate_cost(self, total_tokens: int) -> float:
        return round((total_tokens / 1000.0) * self.config.est_cost_per_1k_tokens_cny, 6)

    def _get_rag_service(self):
        if self._rag_service is None:
            if str(RAG_DIR) not in sys.path:
                sys.path.insert(0, str(RAG_DIR))
            from api import RAGEngineService  # type: ignore

            self._rag_service = RAGEngineService(force_offline=True)
        return self._rag_service

    async def _stream_openai_upstream(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        thinking: dict[str, Any] | None = None,
        include_reasoning: bool = False,
    ) -> AsyncIterator[tuple[str, str]]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if thinking is not None:
            payload["thinking"] = thinking
        timeout = httpx.Timeout(
            connect=min(5.0, self.config.upstream_timeout_sec),
            read=self.config.upstream_timeout_sec,
            write=10.0,
            pool=5.0,
        )
        saw_content = False
        saw_reasoning = False
        last_finish_reason: str | None = None
        host = (urlparse(base_url).hostname or "").lower()
        use_env_proxy = host not in ("127.0.0.1", "localhost", "::1")
        async with httpx.AsyncClient(timeout=timeout, trust_env=use_env_proxy) as client:
            async with client.stream("POST", f"{base_url}/chat/completions", headers=headers, json=payload) as resp:
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"upstream HTTP {resp.status_code}")
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    s = line.strip()
                    if not s or not s.startswith("data:"):
                        continue
                    body = s[5:].strip()
                    if body == "[DONE]":
                        break
                    chunk = json.loads(body)
                    choice = (chunk.get("choices") or [{}])[0]
                    if choice.get("finish_reason"):
                        last_finish_reason = str(choice.get("finish_reason"))
                    delta_obj = choice.get("delta") or {}
                    r_tok = delta_obj.get("reasoning_content")
                    if r_tok:
                        saw_reasoning = True
                        if include_reasoning:
                            yield ("reasoning_content", str(r_tok))
                    c_tok = delta_obj.get("content")
                    if c_tok:
                        saw_content = True
                        yield ("content", str(c_tok))
        if not saw_content:
            if saw_reasoning:
                raise RuntimeError(
                    f"upstream_reasoning_exhausted_max_tokens (finish_reason={last_finish_reason}, "
                    f"max_tokens={max_tokens}): increase max_tokens or pass thinking={{'type': 'disabled'}}"
                )
            raise RuntimeError(f"upstream_empty_stream (finish_reason={last_finish_reason})")

    async def _stream_mock_tokens(self, text: str, *, route: str) -> AsyncIterator[tuple[str, str]]:
        if self.config.mock_ttft_ms > 0:
            await asyncio.sleep(self.config.mock_ttft_ms / 1000.0)
        chunk_size = 10
        for idx in range(0, len(text), chunk_size):
            yield ("content", text[idx : idx + chunk_size])
            if self.config.mock_token_delay_ms > 0:
                await asyncio.sleep(self.config.mock_token_delay_ms / 1000.0)

    def _mock_answer_text(self, messages: list[dict[str, str]], route: str) -> str:
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        short_q = last_user.strip().replace("\n", " ")[:80]
        if route == "fallback":
            return f"[fallback-route] 已自动从主模型降级至备用上游完成响应：{short_q}。系统保持低延迟与流式可用。"
        return f"[primary-vllm] 已接收请求「{short_q}」，通过异步流式 SSE 网关完成生成，支持限流、缓存与熔断降级。"

    async def stream_completion(
        self,
        req: ChatCompletionRequest,
        *,
        client_id: str,
    ) -> tuple[str, str, AsyncIterator[tuple[str, str]], dict[str, str]]:
        """
        Resolve route (cache -> primary -> fallback -> degraded) and return:
        (route, model_used, async_(kind, token)_iterator, response_headers)
        """
        t0 = time.perf_counter()
        rl = self.limiter.allow(client_id)
        if not rl.allowed:
            self.metrics.record(route="rate_limited", latency_ms=(time.perf_counter() - t0) * 1000.0)
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded for client '{client_id}'. Retry after {rl.retry_after_sec}s.",
                headers={
                    "Retry-After": str(max(1, int(round(rl.retry_after_sec)))),
                    "X-RateLimit-Remaining": str(rl.remaining),
                },
            )

        if self.metrics.estimated_cost_cny >= self.config.daily_budget_cny_cap:
            self.metrics.record(route="budget_blocked", latency_ms=(time.perf_counter() - t0) * 1000.0)
            raise HTTPException(
                status_code=429,
                detail="Daily gateway budget hard cap reached; upstream calls suspended.",
            )

        model_req = req.model or self.config.primary_model
        msg_dicts = [{"role": m.role, "content": m.content} for m in req.messages]
        prompt_tokens = sum(self._estimate_tokens(m["content"]) for m in msg_dicts)
        cacheable = (
            self.config.cache_enabled
            and (not req.bypass_cache)
            and (not req.include_reasoning)
            and req.temperature <= 0.2
        )
        cache_extra = {"thinking": req.thinking} if req.thinking is not None else None
        cache_key = SQLiteTTLCache.make_key(model_req, msg_dicts, req.temperature, req.max_tokens, extra=cache_extra)

        if cacheable:
            cached = self.cache.get(cache_key)
            if cached is not None:
                cached_text = str(cached.get("text") or "")
                cached_model = str(cached.get("model") or model_req)

                async def _cached_iter() -> AsyncIterator[tuple[str, str]]:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                    for i in range(0, len(cached_text), 24):
                        yield ("content", cached_text[i : i + 24])
                    self.metrics.record(
                        route="cache",
                        ttft_ms=ttft_ms,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        tokens=0,
                        cost_cny=0.0,
                    )

                return (
                    "cache",
                    cached_model,
                    _cached_iter(),
                    {
                        "X-Cache": "HIT",
                        "X-Upstream-Route": "cache",
                        "X-RateLimit-Remaining": str(rl.remaining),
                    },
                )

        # Decide upstream route with circuit breaker + automatic fallback
        chosen_route = "primary"
        chosen_model = model_req
        first_chunk: tuple[str, str] | None = None
        upstream_gen: AsyncIterator[tuple[str, str]] | None = None
        fallback_reason: str | None = None

        async def _try_primary() -> AsyncIterator[tuple[str, str]]:
            if not self.primary_cb.allow_request():
                raise RuntimeError("primary circuit breaker OPEN")
            if self.config.mock_mode:
                if req.simulate_primary_failure:
                    raise TimeoutError("simulated primary upstream timeout")
                return self._stream_mock_tokens(self._mock_answer_text(msg_dicts, "primary"), route="primary")
            if not self.config.primary_base_url:
                raise RuntimeError("primary_base_url not configured")
            return self._stream_openai_upstream(
                base_url=self.config.primary_base_url,
                api_key=self.config.primary_api_key,
                model=model_req,
                messages=msg_dicts,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                thinking=req.thinking,
                include_reasoning=req.include_reasoning,
            )

        async def _try_fallback() -> AsyncIterator[tuple[str, str]]:
            if not self.fallback_cb.allow_request():
                raise RuntimeError("fallback circuit breaker OPEN")
            if self.config.mock_mode:
                return self._stream_mock_tokens(self._mock_answer_text(msg_dicts, "fallback"), route="fallback")
            if not self.config.fallback_base_url:
                raise RuntimeError("fallback_base_url not configured")
            return self._stream_openai_upstream(
                base_url=self.config.fallback_base_url,
                api_key=self.config.fallback_api_key,
                model=self.config.fallback_model,
                messages=msg_dicts,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                thinking=req.thinking,
                include_reasoning=req.include_reasoning,
            )

        # Prime first token BEFORE returning HTTP 200 so upstream failures cleanly trigger fallback!
        try:
            gen = await _try_primary()
            first_chunk = await gen.__anext__()
            upstream_gen = gen
            self.primary_cb.record_success()
            chosen_route = "primary"
            chosen_model = model_req
        except Exception as primary_exc:
            fallback_reason = self.metrics.record_upstream_error("primary", primary_exc)
            self.primary_cb.record_failure()
            try:
                gen_fb = await _try_fallback()
                first_chunk = await gen_fb.__anext__()
                upstream_gen = gen_fb
                self.fallback_cb.record_success()
                chosen_route = "fallback"
                chosen_model = self.config.fallback_model
            except Exception as fallback_exc:
                fb_err = self.metrics.record_upstream_error("fallback", fallback_exc)
                fallback_reason = f"primary={fallback_reason}; fallback={fb_err}"
                self.fallback_cb.record_failure()
                chosen_route = "degraded"
                chosen_model = "deterministic-fallback"
                first_chunk = ("content", "当前主/备模型均触发限流或超时，网关已安全熔断降级，请稍后重试。")
                upstream_gen = None

        ttft_ms = (time.perf_counter() - t0) * 1000.0

        async def _wrapped_stream() -> AsyncIterator[tuple[str, str]]:
            content_chunks: list[str] = []
            reasoning_chunks: list[str] = []
            had_error = False
            try:
                if first_chunk is not None:
                    if first_chunk[0] == "content":
                        content_chunks.append(first_chunk[1])
                    else:
                        reasoning_chunks.append(first_chunk[1])
                    yield first_chunk
                if upstream_gen is not None:
                    async for kind, tok in upstream_gen:
                        if kind == "content":
                            content_chunks.append(tok)
                        else:
                            reasoning_chunks.append(tok)
                        yield (kind, tok)
            except Exception as stream_exc:
                had_error = True
                if chosen_route == "primary":
                    self.metrics.record_upstream_error("primary", stream_exc)
                    self.primary_cb.record_failure()
                elif chosen_route == "fallback":
                    self.metrics.record_upstream_error("fallback", stream_exc)
                    self.fallback_cb.record_failure()
                tail = "\n[网关提示：上游流式中断，已安全截断]"
                content_chunks.append(tail)
                yield ("content", tail)
            finally:
                full_content = "".join(content_chunks)
                full_all = full_content + "".join(reasoning_chunks)
                comp_tokens = self._estimate_tokens(full_all) if full_all else 1
                total_tok = prompt_tokens + comp_tokens
                cost = 0.0 if chosen_route == "degraded" else self._estimate_cost(total_tok)
                if cacheable and (not had_error) and chosen_route in ("primary", "fallback") and full_content:
                    self.cache.set(cache_key, {"text": full_content, "model": chosen_model})
                self.metrics.record(
                    route=chosen_route,
                    ttft_ms=ttft_ms,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    tokens=total_tok,
                    cost_cny=cost,
                    error=had_error,
                )

        resp_headers = {
            "X-Cache": "MISS",
            "X-Upstream-Route": chosen_route,
            "X-Model-Used": chosen_model,
            "X-RateLimit-Remaining": str(rl.remaining),
        }
        if fallback_reason and chosen_route in ("fallback", "degraded"):
            resp_headers["X-Gateway-Fallback-Reason"] = fallback_reason[:160]

        return (
            chosen_route,
            chosen_model,
            _wrapped_stream(),
            resp_headers,
        )


def create_app(config: GatewayConfig | None = None) -> FastAPI:
    svc = ServingGatewayService(config=config)
    app = FastAPI(title="rag-serving-kit | 02_serving_gateway", version="1.0.0")
    app.state.gateway = svc

    def _client_id(request: Request) -> str:
        return (
            request.headers.get("X-Client-ID")
            or request.headers.get("Authorization", "")[-16:]
            or (request.client.host if request.client else "anonymous")
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "02_serving_gateway",
            "version": "1.0.0",
            "mock_mode": svc.config.mock_mode,
            "cache_entries": svc.cache.size(),
            "circuits": {
                "primary": svc.primary_cb.snapshot(),
                "fallback": svc.fallback_cb.snapshot(),
            },
        }

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        snap = svc.metrics.snapshot()
        snap["cache_entries"] = svc.cache.size()
        snap["circuits"] = {
            "primary": svc.primary_cb.snapshot(),
            "fallback": svc.fallback_cb.snapshot(),
        }
        return snap

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request):
        cid = _client_id(request)
        route, model_used, tok_iter, headers = await svc.stream_completion(req, client_id=cid)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            async def sse_gen() -> AsyncIterator[str]:
                async for kind, tok in tok_iter:
                    delta_payload = {"reasoning_content": tok} if kind == "reasoning_content" else {"content": tok}
                    frame = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_used,
                        "gateway_route": route,
                        "choices": [{"index": 0, "delta": delta_payload, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
                end_frame = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_used,
                    "gateway_route": route,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_frame, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_gen(), media_type="text/event-stream", headers=headers)

        parts: list[str] = []
        reasoning_parts: list[str] = []
        async for kind, tok in tok_iter:
            if kind == "reasoning_content":
                reasoning_parts.append(tok)
            else:
                parts.append(tok)
        full_text = "".join(parts)
        prompt_tok = sum(svc._estimate_tokens(m.content) for m in req.messages)
        comp_tok = svc._estimate_tokens(full_text + "".join(reasoning_parts))
        msg_obj: dict[str, Any] = {"role": "assistant", "content": full_text}
        if reasoning_parts:
            msg_obj["reasoning_content"] = "".join(reasoning_parts)
        body = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_used,
            "gateway_route": route,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": prompt_tok + comp_tok,
            },
        }
        return JSONResponse(content=body, headers=headers)

    @app.post("/v1/rag/stream")
    async def rag_stream(req: RAGStreamRequest, request: Request):
        """Bridge 01_rag_engine deterministic retrieval/refusal gate with async SSE streaming."""
        cid = _client_id(request)
        rl = svc.limiter.allow(cid)
        if not rl.allowed:
            svc.metrics.record(route="rate_limited")
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        rag = svc._get_rag_service()
        res = rag.generator.answer(
            query=req.query,
            mode=req.mode,
            top_k=req.top_k,
            min_score=req.min_score,
        )
        headers = {
            "X-RAG-Refused": "true" if res.refused else "false",
            "X-RAG-TopScore": f"{res.top_score:.4f}",
            "X-RateLimit-Remaining": str(rl.remaining),
        }
        if not req.stream:
            return JSONResponse(
                content={
                    "query": res.query,
                    "answer": res.answer,
                    "refused": res.refused,
                    "top_score": round(res.top_score, 4),
                    "citations": res.citations,
                },
                headers=headers,
            )

        async def _rag_sse() -> AsyncIterator[str]:
            meta_evt = {
                "type": "meta",
                "refused": res.refused,
                "top_score": round(res.top_score, 4),
                "citations": res.citations,
            }
            yield f"data: {json.dumps(meta_evt, ensure_ascii=False)}\n\n"
            text = res.answer or ""
            for i in range(0, len(text), 16):
                yield f"data: {json.dumps({'type': 'delta', 'content': text[i:i+16]}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.002)
            yield "data: [DONE]\n\n"

        return StreamingResponse(_rag_sse(), media_type="text/event-stream", headers=headers)

    return app


app = create_app()
