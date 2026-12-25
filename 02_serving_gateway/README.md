# 02_serving_gateway（W2 待开发）

规划交付件：
- `gateway.py`：FastAPI 异步 SSE 代理 + Token 桶限流 + SQLite/Redis 缓存 + 上游超时/429 自动降级
- `docker-compose.vllm.yml`：单卡 RTX 4090 / A10 部署 `Qwen2.5-7B-Instruct-AWQ` / `Qwen3-8B`
- `loadtest/locustfile.py` 与 `loadtest/vllm_bench.sh`：1/8/32/64 并发压测与真实 TTFT/QPS 报告
