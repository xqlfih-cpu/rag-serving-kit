from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

GATEWAY_DIR = Path(__file__).resolve().parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class GatewayConfig:
    primary_base_url: str = ""
    primary_api_key: str = ""
    primary_model: str = "qwen2.5-7b-awq"

    fallback_base_url: str = ""
    fallback_api_key: str = ""
    fallback_model: str = "deepseek-flash"

    mock_mode: bool = True
    mock_ttft_ms: float = 22.0
    mock_token_delay_ms: float = 4.0

    rate_limit_rps: float = 25.0
    rate_limit_burst: int = 50

    cache_enabled: bool = True
    cache_ttl_sec: int = 300
    cache_max_entries: int = 2000
    cache_db_path: Path = GATEWAY_DIR / "data" / "gateway_cache.sqlite3"

    upstream_timeout_sec: float = 15.0
    circuit_fail_threshold: int = 3
    circuit_cooldown_sec: float = 20.0

    daily_budget_cny_cap: float = 20.0
    est_cost_per_1k_tokens_cny: float = 0.002

    @classmethod
    def from_env(cls, *, force_mock: bool | None = None) -> "GatewayConfig":
        primary_url = os.getenv("GATEWAY_PRIMARY_BASE_URL", "").strip()
        primary_key = os.getenv("GATEWAY_PRIMARY_API_KEY", "").strip()
        fallback_url = os.getenv("GATEWAY_FALLBACK_BASE_URL", os.getenv("OPENAI_BASE_URL", "")).strip()
        fallback_key = os.getenv("GATEWAY_FALLBACK_API_KEY", os.getenv("OPENAI_API_KEY", "")).strip()

        if force_mock is not None:
            mock_mode = force_mock
        else:
            mock_mode = _env_bool("GATEWAY_MOCK_MODE", default=not bool(primary_url or fallback_url))

        return cls(
            primary_base_url=primary_url.rstrip("/"),
            primary_api_key=primary_key,
            primary_model=os.getenv("GATEWAY_PRIMARY_MODEL", "qwen2.5-7b-awq"),
            fallback_base_url=fallback_url.rstrip("/"),
            fallback_api_key=fallback_key,
            fallback_model=os.getenv("GATEWAY_FALLBACK_MODEL", os.getenv("LLM_MODEL", "deepseek-flash")),
            mock_mode=mock_mode,
            mock_ttft_ms=float(os.getenv("GATEWAY_MOCK_TTFT_MS", "22.0")),
            mock_token_delay_ms=float(os.getenv("GATEWAY_MOCK_TOKEN_DELAY_MS", "4.0")),
            rate_limit_rps=float(os.getenv("GATEWAY_RATE_LIMIT_RPS", "25.0")),
            rate_limit_burst=int(os.getenv("GATEWAY_RATE_LIMIT_BURST", "50")),
            cache_enabled=_env_bool("GATEWAY_CACHE_ENABLED", True),
            cache_ttl_sec=int(os.getenv("GATEWAY_CACHE_TTL_SEC", "300")),
            cache_max_entries=int(os.getenv("GATEWAY_CACHE_MAX_ENTRIES", "2000")),
            cache_db_path=Path(os.getenv("GATEWAY_CACHE_DB_PATH", str(GATEWAY_DIR / "data" / "gateway_cache.sqlite3"))),
            upstream_timeout_sec=float(os.getenv("GATEWAY_UPSTREAM_TIMEOUT_SEC", "15.0")),
            circuit_fail_threshold=int(os.getenv("GATEWAY_CIRCUIT_FAIL_THRESHOLD", "3")),
            circuit_cooldown_sec=float(os.getenv("GATEWAY_CIRCUIT_COOLDOWN_SEC", "20.0")),
            daily_budget_cny_cap=float(os.getenv("GATEWAY_DAILY_BUDGET_CNY_CAP", "20.0")),
            est_cost_per_1k_tokens_cny=float(os.getenv("GATEWAY_EST_COST_PER_1K_CNY", "0.002")),
        )
