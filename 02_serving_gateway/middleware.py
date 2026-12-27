from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RateLimitResult:
    allowed: bool
    remaining: float
    retry_after_sec: float


class TokenBucketLimiter:
    """Thread-safe per-client Token Bucket rate limiter using monotonic clock."""

    def __init__(self, rps: float, burst: int) -> None:
        self.rps = max(0.1, float(rps))
        self.burst = max(1, int(burst))
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, client_id: str, cost: float = 1.0, now: float | None = None) -> RateLimitResult:
        t = time.monotonic() if now is None else now
        key = client_id or "anonymous"
        with self._lock:
            tokens, last_t = self._buckets.get(key, (float(self.burst), t))
            elapsed = max(0.0, t - last_t)
            tokens = min(float(self.burst), tokens + elapsed * self.rps)
            if tokens >= cost:
                tokens -= cost
                self._buckets[key] = (tokens, t)
                return RateLimitResult(allowed=True, remaining=round(tokens, 2), retry_after_sec=0.0)
            needed = cost - tokens
            retry_after = needed / self.rps
            self._buckets[key] = (tokens, t)
            return RateLimitResult(allowed=False, remaining=round(tokens, 2), retry_after_sec=round(retry_after, 3))

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


class CircuitBreaker:
    """3-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN) for upstream LLM resilience."""

    def __init__(self, name: str, fail_threshold: int = 3, cooldown_sec: float = 20.0) -> None:
        self.name = name
        self.fail_threshold = max(1, int(fail_threshold))
        self.cooldown_sec = max(0.5, float(cooldown_sec))
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._total_trips = 0

    @property
    def state(self) -> str:
        return self.get_state()

    def get_state(self, now: float | None = None) -> str:
        t = time.monotonic() if now is None else now
        with self._lock:
            self._refresh_locked(t)
            return self._state

    def _refresh_locked(self, now: float) -> None:
        if self._state == "OPEN" and (now - self._opened_at) >= self.cooldown_sec:
            self._state = "HALF_OPEN"

    def allow_request(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        with self._lock:
            self._refresh_locked(t)
            return self._state in ("CLOSED", "HALF_OPEN")

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._state = "CLOSED"

    def record_failure(self, now: float | None = None) -> str:
        t = time.monotonic() if now is None else now
        with self._lock:
            self._consecutive_failures += 1
            if self._state == "HALF_OPEN" or self._consecutive_failures >= self.fail_threshold:
                self._state = "OPEN"
                self._opened_at = t
                self._total_trips += 1
            return self._state

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_locked(time.monotonic())
            return {
                "name": self.name,
                "state": self._state,
                "consecutive_failures": self._consecutive_failures,
                "total_trips": self._total_trips,
                "fail_threshold": self.fail_threshold,
                "cooldown_sec": self.cooldown_sec,
            }


class SQLiteTTLCache:
    """Zero-dependency SQLite WAL TTL cache for deterministic LLM responses."""

    def __init__(self, db_path: Path, ttl_sec: int = 300, max_entries: int = 2000) -> None:
        self.db_path = Path(db_path)
        self.ttl_sec = max(1, int(ttl_sec))
        self.max_entries = max(10, int(max_entries))
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS response_cache (
                cache_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_expires ON response_cache(expires_at)")
        self._conn.commit()

    @staticmethod
    def make_key(
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        extra: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": round(float(temperature), 3),
            "max_tokens": int(max_tokens),
        }
        if extra:
            payload["extra"] = extra
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str, now: float | None = None) -> dict[str, Any] | None:
        t = time.time() if now is None else now
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, expires_at FROM response_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            payload_json, expires_at = row
            if float(expires_at) <= t:
                self._conn.execute("DELETE FROM response_cache WHERE cache_key = ?", (key,))
                self._conn.commit()
                return None
            return json.loads(payload_json)

    def set(self, key: str, payload: dict[str, Any], ttl_sec: int | None = None, now: float | None = None) -> None:
        t = time.time() if now is None else now
        ttl = self.ttl_sec if ttl_sec is None else max(1, int(ttl_sec))
        raw = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO response_cache(cache_key, payload_json, created_at, expires_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (key, raw, t, t + ttl),
            )
            cnt = self._conn.execute("SELECT COUNT(*) FROM response_cache").fetchone()[0]
            if cnt > self.max_entries:
                self._conn.execute(
                    "DELETE FROM response_cache WHERE expires_at <= ?",
                    (t,),
                )
                self._conn.execute(
                    """
                    DELETE FROM response_cache WHERE cache_key IN (
                        SELECT cache_key FROM response_cache ORDER BY created_at ASC LIMIT ?
                    )
                    """,
                    (max(1, cnt - self.max_entries),),
                )
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM response_cache")
            self._conn.commit()

    def size(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM response_cache").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


class GatewayMetrics:
    """In-memory rolling observability metrics for TTFT, latency, cache, fallback, and cost."""

    def __init__(self, window: int = 2000) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.total_requests = 0
        self.cache_hits = 0
        self.rate_limited = 0
        self.budget_blocked = 0
        self.primary_ok = 0
        self.fallback_triggered = 0
        self.degraded_responses = 0
        self.errors = 0
        self.total_tokens = 0
        self.estimated_cost_cny = 0.0
        self.last_primary_error: str | None = None
        self.last_fallback_error: str | None = None
        self._ttft_ms: deque[float] = deque(maxlen=window)
        self._latency_ms: deque[float] = deque(maxlen=window)

    @staticmethod
    def sanitize_error(err: BaseException | str) -> str:
        raw = f"{type(err).__name__}: {err}" if isinstance(err, BaseException) else str(err)
        cleaned = re.sub(r"(Bearer\s+|sk-)[A-Za-z0-9._-]{4,}", r"\1***", raw, flags=re.IGNORECASE)
        return cleaned.replace("\n", " ").strip()[:240]

    def record_upstream_error(self, route: str, err: BaseException | str) -> str:
        msg = self.sanitize_error(err)
        with self._lock:
            if route == "primary":
                self.last_primary_error = msg
            elif route == "fallback":
                self.last_fallback_error = msg
        return msg

    def record(
        self,
        *,
        route: str,
        ttft_ms: float | None = None,
        latency_ms: float | None = None,
        tokens: int = 0,
        cost_cny: float = 0.0,
        error: bool = False,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            if route == "cache":
                self.cache_hits += 1
            elif route == "rate_limited":
                self.rate_limited += 1
            elif route == "budget_blocked":
                self.budget_blocked += 1
            elif route == "primary":
                self.primary_ok += 1
            elif route == "fallback":
                self.fallback_triggered += 1
            elif route == "degraded":
                self.degraded_responses += 1
            if error:
                self.errors += 1
            self.total_tokens += max(0, int(tokens))
            self.estimated_cost_cny += max(0.0, float(cost_cny))
            if ttft_ms is not None:
                self._ttft_ms.append(float(ttft_ms))
            if latency_ms is not None:
                self._latency_ms.append(float(latency_ms))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            ttfts = list(self._ttft_ms)
            lats = list(self._latency_ms)
            eligible = max(1, self.total_requests - self.rate_limited - self.budget_blocked)
            return {
                "uptime_sec": round(time.time() - self.started_at, 1),
                "total_requests": self.total_requests,
                "cache_hits": self.cache_hits,
                "cache_hit_rate": round(self.cache_hits / eligible, 4),
                "rate_limited": self.rate_limited,
                "budget_blocked": self.budget_blocked,
                "primary_ok": self.primary_ok,
                "fallback_triggered": self.fallback_triggered,
                "degraded_responses": self.degraded_responses,
                "errors": self.errors,
                "total_tokens": self.total_tokens,
                "estimated_cost_cny": round(self.estimated_cost_cny, 6),
                "ttft_ms": {
                    "p50": _percentile(ttfts, 50),
                    "p95": _percentile(ttfts, 95),
                    "p99": _percentile(ttfts, 99),
                },
                "latency_ms": {
                    "p50": _percentile(lats, 50),
                    "p95": _percentile(lats, 95),
                    "p99": _percentile(lats, 99),
                },
                "last_primary_error": self.last_primary_error,
                "last_fallback_error": self.last_fallback_error,
            }
