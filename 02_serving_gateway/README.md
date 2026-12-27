# 02_serving_gateway（W2 已封板）

面向生产与商业交付的轻量级 **FastAPI 异步流式 SSE 网关**，兼容 OpenAI `/v1/chat/completions` 协议并原生桥接 `01_rag_engine`（`/v1/rag/stream`），内置四重生产级稳定性保护：

1. **按租户 Token 桶限流**（`TokenBucketLimiter`）：支持突发流量（burst）与平滑补充（rps），超限返回标准 `429` + `Retry-After`；
2. **SQLite WAL TTL 响应缓存**（`SQLiteTTLCache`）：低温度（`temperature <= 0.2`）重复请求毫秒级直出并按 SSE 流式回放（`X-Cache: HIT`），零上游 Token 消耗；
3. **3 态熔断器 + 主备上游自动降级**（`CircuitBreaker`：`CLOSED → OPEN → HALF_OPEN`）：首字探活前置在 HTTP 200 之前，主模型（如本地 vLLM）超时 / 429 / 5xx 时**零失败无缝切换**至备用云端上游（如 DeepSeek）或确定性安全降级；
4. **日预算硬熔断 + 实时可观测指标**（`GET /metrics`）：实时统计 QPS、缓存命中率、降级次数、TTFT/E2E P50/P95/P99 与估算费用。

## 目录结构

- `gateway_config.py`：环境变量配置与 Mock/真实上游切换
- `middleware.py`：Token 桶限流、SQLite WAL TTL 缓存、3 态熔断器、滚动指标统计
- `gateway.py`：FastAPI 应用（`/v1/chat/completions`、`/v1/rag/stream`、`/health`、`/metrics`）
- `docker-compose.vllm.yml`：单卡 RTX 4090 / A10 部署 `vLLM` + `gateway` 一键编排
- `loadtest/run_benchmark.py`：真实本地 TCP `uvicorn` 1/8/32/64 并发 + 热点缓存 + 故障熔断压测脚本（自动输出 [`loadtest/gateway_benchmark.md`](loadtest/gateway_benchmark.md)）
- `loadtest/locustfile.py`：面向真实 GPU/vLLM 集群的 Locust 压测脚本

## 快速启动与验证

```powershell
# 1. 运行 W1 + W2 全量单测（14/14）
pytest tests/ -v

# 2. 运行 1/8/32/64 并发与容灾自动压测（生成 loadtest/gateway_benchmark.md）
python 02_serving_gateway/loadtest/run_benchmark.py

# 3. 本地启动异步流式网关（默认 mock 模式免 API Key；配 GATEWAY_PRIMARY_BASE_URL 即可直连 vLLM/DeepSeek）
uvicorn gateway:app --app-dir 02_serving_gateway --host 127.0.0.1 --port 8089

# 4. 单卡 4090 / A10 生产部署（vLLM + Gateway 联动）
docker compose -f 02_serving_gateway/docker-compose.vllm.yml up -d
```
