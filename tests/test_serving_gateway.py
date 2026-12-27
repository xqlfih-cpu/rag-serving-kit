from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
GATEWAY_DIR = REPO_ROOT / "02_serving_gateway"
if str(GATEWAY_DIR) not in sys.path:
    sys.path.insert(0, str(GATEWAY_DIR))

from gateway_config import GatewayConfig
from gateway import create_app
from middleware import CircuitBreaker, SQLiteTTLCache, TokenBucketLimiter


def _make_client(td: str, **overrides) -> TestClient:
    defaults = dict(
        mock_mode=True,
        mock_ttft_ms=1.0,
        mock_token_delay_ms=0.0,
        rate_limit_rps=50.0,
        rate_limit_burst=50,
        cache_enabled=True,
        cache_ttl_sec=60,
        cache_db_path=Path(td) / "gw_test.sqlite3",
        circuit_fail_threshold=2,
        circuit_cooldown_sec=10.0,
        daily_budget_cny_cap=10.0,
    )
    defaults.update(overrides)
    app = create_app(GatewayConfig(**defaults))
    return TestClient(app)


def test_token_bucket_rate_limiter_burst_and_refill() -> None:
    limiter = TokenBucketLimiter(rps=2.0, burst=3)
    assert limiter.allow("u1", now=10.0).allowed is True
    assert limiter.allow("u1", now=10.0).allowed is True
    assert limiter.allow("u1", now=10.0).allowed is True
    denied = limiter.allow("u1", now=10.0)
    assert denied.allowed is False
    assert denied.retry_after_sec >= 0.45
    # After 0.6s at 2 rps -> +1.2 tokens refilled
    assert limiter.allow("u1", now=10.6).allowed is True


def test_sqlite_ttl_cache_hit_expiry_and_eviction() -> None:
    with tempfile.TemporaryDirectory() as td:
        cache = SQLiteTTLCache(Path(td) / "c.sqlite3", ttl_sec=5, max_entries=10)
        try:
            k = cache.make_key("m", [{"role": "user", "content": "hi"}], 0.0, 128)
            assert cache.get(k, now=100.0) is None
            cache.set(k, {"text": "hello"}, ttl_sec=5, now=100.0)
            assert cache.get(k, now=104.0) == {"text": "hello"}
            assert cache.get(k, now=106.0) is None
        finally:
            cache.close()


def test_circuit_breaker_open_half_open_and_recover() -> None:
    cb = CircuitBreaker("primary", fail_threshold=2, cooldown_sec=5.0)
    assert cb.allow_request(now=1.0) is True
    cb.record_failure(now=1.0)
    assert cb.get_state(now=1.5) == "CLOSED"
    cb.record_failure(now=2.0)
    assert cb.get_state(now=2.1) == "OPEN"
    assert cb.allow_request(now=4.0) is False
    assert cb.allow_request(now=8.0) is True
    assert cb.get_state(now=8.0) == "HALF_OPEN"
    cb.record_success()
    assert cb.get_state(now=8.1) == "CLOSED"


def test_chat_completions_sse_stream_and_cache_replay() -> None:
    with tempfile.TemporaryDirectory() as td:
        client = _make_client(td)
        payload = {
            "messages": [{"role": "user", "content": "试用期最长几个月？"}],
            "temperature": 0.0,
            "max_tokens": 128,
            "stream": True,
        }
        r1 = client.post("/v1/chat/completions", json=payload, headers={"X-Client-ID": "c1"})
        assert r1.status_code == 200
        assert r1.headers["X-Cache"] == "MISS"
        assert r1.headers["X-Upstream-Route"] == "primary"
        lines1 = [ln for ln in r1.text.splitlines() if ln.startswith("data:")]
        assert lines1[-1] == "data: [DONE]"
        assert len(lines1) >= 3

        # Second identical call hits SQLite TTL cache and still replays valid SSE frames
        r2 = client.post("/v1/chat/completions", json=payload, headers={"X-Client-ID": "c1"})
        assert r2.status_code == 200
        assert r2.headers["X-Cache"] == "HIT"
        assert r2.headers["X-Upstream-Route"] == "cache"
        assert "data: [DONE]" in r2.text
        client.app.state.gateway.cache.close()


def test_primary_failure_triggers_fallback_and_opens_circuit() -> None:
    with tempfile.TemporaryDirectory() as td:
        client = _make_client(td, circuit_fail_threshold=2)
        for i in range(2):
            r = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": f"fault query {i}"}],
                    "stream": False,
                    "simulate_primary_failure": True,
                },
                headers={"X-Client-ID": "fault-tester"},
            )
            assert r.status_code == 200
            assert r.headers["X-Upstream-Route"] == "fallback"
            data = r.json()
            assert data["gateway_route"] == "fallback"
            assert "[fallback-route]" in data["choices"][0]["message"]["content"]

        h = client.get("/health").json()
        assert h["circuits"]["primary"]["state"] == "OPEN"
        m = client.get("/metrics").json()
        assert m["fallback_triggered"] == 2
        client.app.state.gateway.cache.close()


def test_http_rate_limit_and_budget_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        client = _make_client(td, rate_limit_rps=0.5, rate_limit_burst=2)
        for i in range(2):
            ok = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": f"q{i}"}]},
                headers={"X-Client-ID": "tight-user"},
            )
            assert ok.status_code == 200
        blocked = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "q3"}]},
            headers={"X-Client-ID": "tight-user"},
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers

        # Budget guard check
        client.app.state.gateway.metrics.estimated_cost_cny = 999.0
        budget_block = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "q4"}]},
            headers={"X-Client-ID": "other-user"},
        )
        assert budget_block.status_code == 429
        assert "budget" in budget_block.json()["detail"].lower()
        client.app.state.gateway.cache.close()


def test_rag_stream_bridge_grounded_and_refusal() -> None:
    with tempfile.TemporaryDirectory() as td:
        client = _make_client(td)
        # 1) Out-of-domain query -> deterministic refusal
        r_out = client.post(
            "/v1/rag/stream",
            json={"query": "正宗上海红烧肉的炒糖色步骤是什么？", "stream": True},
            headers={"X-Client-ID": "rag-u1"},
        )
        assert r_out.status_code == 200
        assert r_out.headers["X-RAG-Refused"] == "true"
        assert "data: [DONE]" in r_out.text

        # 2) In-domain query -> grounded SSE stream with citations
        r_in = client.post(
            "/v1/rag/stream",
            json={"query": "签两年劳动合同试用期最长几个月？", "stream": True},
            headers={"X-Client-ID": "rag-u1"},
        )
        assert r_in.status_code == 200
        assert r_in.headers["X-RAG-Refused"] == "false"
        first_data = next(ln for ln in r_in.text.splitlines() if ln.startswith("data:"))
        meta = json.loads(first_data[5:].strip())
        assert meta["type"] == "meta"
        assert len(meta["citations"]) >= 1
        client.app.state.gateway.cache.close()


def test_upstream_error_sanitization_and_fallback_header() -> None:
    with tempfile.TemporaryDirectory() as td:
        client = _make_client(td, circuit_fail_threshold=2)
        svc = client.app.state.gateway
        fake_tok = "sk-" + "dummyTestToken"
        scrubbed = svc.metrics.record_upstream_error(
            "primary",
            RuntimeError(f"auth failed for Bearer {fake_tok}"),
        )
        assert "dummyTestToken" not in scrubbed
        assert "***" in scrubbed

        r = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "check fallback reason header"}],
                "stream": False,
                "simulate_primary_failure": True,
            },
            headers={"X-Client-ID": "diag-u1"},
        )
        assert r.status_code == 200
        assert r.headers["X-Upstream-Route"] == "fallback"
        assert "TimeoutError" in r.headers.get("X-Gateway-Fallback-Reason", "")
        m = client.get("/metrics").json()
        assert "TimeoutError" in (m.get("last_primary_error") or "")
        client.app.state.gateway.cache.close()


def test_thinking_param_separates_cache_keys() -> None:
    k_default = SQLiteTTLCache.make_key("deepseek-flash", [{"role": "user", "content": "hi"}], 0.0, 128)
    k_no_think = SQLiteTTLCache.make_key(
        "deepseek-flash",
        [{"role": "user", "content": "hi"}],
        0.0,
        128,
        extra={"thinking": {"type": "disabled"}},
    )
    assert k_default != k_no_think
