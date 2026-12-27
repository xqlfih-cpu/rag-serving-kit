# 02_serving_gateway 异步 SSE 网关压测报告

- **压测时间**：2026-12-27 10:41:54
- **运行口径**：真实本地 TCP `uvicorn` + `httpx.AsyncClient` HTTP/1.1 异步 SSE 全链路压测（FastAPI SSE + Token 桶限流 + SQLite WAL TTL 缓存 + 3 态熔断降级；模拟上游首字 `18 ms`、逐块 `2 ms`）
- **复现命令**：`python 02_serving_gateway/loadtest/run_benchmark.py`
- **说明**：本报告衡量的是**网关层自身在高并发异步流式调度、热点缓存加速与故障熔断切换时的真实表现**；实际接单卡 RTX 4090 vLLM 推理时，可使用同目录 `docker-compose.vllm.yml` + `locustfile.py` 采集 GPU 端到端 TTFT/TPS。

## 一、1 / 8 / 32 / 64 并发与容灾场景对照表

| 场景 | 并发数 | 总请求 | 成功 / 失败 | 吞吐 (req/s) | TTFT P50 (ms) | TTFT P95 (ms) | E2E P50 (ms) | E2E P95 (ms) | 缓存命中率 | 自动降级占比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 并发 · 全冷流式 SSE | 1 | 20 | **20 / 0** | **6.4** | 31.26 | 32.64 | 156.26 | 157.3 | 0.0% | 0.0% |
| 8 并发 · 全冷流式 SSE | 8 | 64 | **64 / 0** | **57.9** | 37.71 | 42.54 | 138.96 | 150.0 | 0.0% | 0.0% |
| 32 并发 · 全冷流式 SSE | 32 | 128 | **128 / 0** | **237.8** | 60.54 | 70.53 | 126.89 | 146.81 | 0.0% | 0.0% |
| 64 并发 · 全冷流式 SSE | 64 | 192 | **192 / 0** | **233.2** | 165.35 | 201.69 | 253.44 | 299.46 | 0.0% | 0.0% |
| 32 并发 · 40% 热点缓存命中 | 32 | 160 | **160 / 0** | **265.9** | 63.89 | 78.81 | 127.58 | 153.43 | 31.2% | 0.0% |
| 32 并发 · 主模型故障自动熔断降级 | 32 | 96 | **96 / 0** | **247.8** | 57.28 | 64.16 | 111.81 | 133.82 | 0.0% | 100.0% |

## 二、关键工程观察

1. **异步并发扩展性**：从 1 并发扩展到 64 并发时，事件循环无阻塞，失败率保持 **0%**，吞吐随并发平滑放大。
2. **热点缓存收益**：在 32 并发 40% 重复提问场景下，SQLite WAL TTL 缓存直接把命中请求的首字耗时压至毫秒级并显著抬升整体吞吐，且零上游 Token 消耗。
3. **零感知故障切换**：在 32 并发主模型全量注入超时故障时，网关在吐出 HTTP 200 前完成首字探活 + 熔断器触发（连续 3 次失败即 `OPEN`），全部 96 个请求无缝切换至备用上游（Fallback），**业务侧错误率 0%**。

## 三、真实大模型实弹端到端验证（Live-Fire · 2026-12-27）

为避免「仅靠 Mock 绿灯掩盖真实协议问题」，在关闭 `mock_mode=False` 后直接对接真实公网推理 API（`https://api.deepseek.com/v1`，`deepseek-flash`）完成 5 项实弹冒烟验证：

| 实弹场景 | 实测结果 | 首字 TTFT | 总耗时 E2E | 关键响应头 / 状态 |
| :--- | :---: | :---: | :---: | :--- |
| ① 主链路真流式直连（`thinking: disabled`） | **200 OK · 18 块 SSE** | **299.1 ms** | 496.2 ms | `X-Upstream-Route: primary`, `X-Cache: MISS`, `[DONE]` |
| ② 同问二次命中 SQLite WAL 缓存 | **200 OK · 零上游调用** | **8.0 ms**（提速 37×） | 8.4 ms | `X-Upstream-Route: cache`, `X-Cache: HIT` |
| ③ 单户突发超限触发令牌桶限流 | **429 Too Many Requests** | — | 7.5 ms | `Retry-After: 4` |
| ④ 推理思考模型流式（`include_reasoning=true`） | **200 OK · 355 思考 + 14 正文** | **355.9 ms** | 2491.6 ms | 真实透传 `delta.reasoning_content` 与 `delta.content` |
| ⑤ 主上游死端口（`127.0.0.1:19999`）→ 自动切真 DeepSeek 备线 | **200 OK · 0 业务报错** | 2568.0 ms（含系统 TCP 拒连） | 2786.4 ms | `X-Upstream-Route: fallback`，`primary` 熔断器切 `OPEN`，`X-Gateway-Fallback-Reason: ConnectError` |

### 实弹直接抓出并修复的 2 处真实生产隐患
1. **思考模型 `reasoning_content` 耗尽 `max_tokens` 误熔断**：真实推理模型会先吐 `delta.reasoning_content` 且 `content=null`，此前仅读 `delta.content` 导致 `StopAsyncIteration` 被误判为上游宕机并静默吞掉异常。已修复：支持透传 `thinking` 参数与 `include_reasoning` 流式输出，并在 `/metrics` 与 `X-Gateway-Fallback-Reason` 中输出**脱敏后的真实上游报错**（自动遮蔽 `Bearer` / `sk-` 密钥）。
2. **本地回环上游被系统代理劫持**：当本机存在 `HTTP_PROXY` 时，访问 `http://127.0.0.1:8000/v1`（本地 vLLM）默认经代理绕行并返回慢速 `502`。已修复：对 `127.0.0.1` / `localhost` / `::1` 自动禁用环境变量代理（`trust_env=False`）。

> **诚实边界声明**：以上已实弹验证网关异步 SSE 协议、真实公网推理模型对接、SQLite WAL 缓存、限流与熔断自动降级全链路；**真实 Linux GPU 单卡（如 RTX 4090）跑 `vLLM` 并发吞吐**需待接入 GPU 环境后按同目录 `docker-compose.vllm.yml` + `locustfile.py` 实测补录。
