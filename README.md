# rag-serving-kit

**单仓一体化的开源轻量级企业私有知识库 RAG + 高并发异步流式网关（FastAPI/vLLM）实战底座** —— 原生同时解决 **① 表格切碎（原子表格父子分块）+ ② 幻觉拒答（前置确定性门禁 + 后置引文白名单）+ ③ 固定 50 题量化消融评测（Recall@5 100%）+ ④ 高并发 FastAPI 异步 SSE 流式网关（265.9 RPS / 299ms 实弹 TTFT / 8ms 缓存命中 / 熔断降级）+ ⑤ 零重框架私有化部署**。

- **在线交互演示与定制主页**：https://fire-hogwarts.top/ （GitHub Pages 镜像：https://xqlfih-cpu.github.io/rag-serving-kit/）
- **在线可玩 StoryUI Agent Demo（8 节点 AST 局部无损 Patch）**：https://fire-hogwarts.top/demo/story-ui/
- **AI 技术选型尽调评分卡（公开咨询样板）**：https://fire-hogwarts.top/tech-due-diligence.html （GitHub Pages 镜像：https://xqlfih-cpu.github.io/rag-serving-kit/tech-due-diligence.html）
- **配套开源多 Agent 工程指挥台骨架**：https://github.com/xqlfih-cpu/agent-workbench-kit （手机遥控派活 + Worktree 隔离 + Diff 审批 + 急停与额度雷达）
- **深度技术实测复盘**：[腾讯云开发者社区（中文）](https://cloud.tencent.com/developer/article/2823857) ｜ [DEV Community（English）](https://dev.to/fire_hogwarts/why-i-ditched-heavy-rag-frameworks-atomic-tables-50-question-eval-100-recall5-and-a-265-rps-5co3)
- **零重框架黑盒**：不依赖 LangChain / LlamaIndex，核心检索、分块、融合、拒答、限流、校验全部确定性可测。
- **数据说话**：每个模块均附独立自动化评测/压测脚本、真实模型实弹基准与可复现对比报告。
- **合规声明**：内置演示语料全部为公开法律法规与通用职场常识，不含任何企业专有数据。

## 为什么不用 4 个重框架硬拼？（五合一工程清单）

| 企业 RAG 落地痛点 | 传统套壳方案常见翻车点 | `rag-serving-kit` 单仓原生解法 | 可复现实测结果 |
| :--- | :--- | :--- | :--- |
| **1. 表格被按字符切碎** | 固定字数切块破坏表头与行列关系 | `01_rag_engine/ingest.py` Markdown 标题树 + 原子表格保结构 + 父子分块（子块召回、父块生成） | 42 题 Recall@5 **100.0%** |
| **2. 精确条款搜不到** | 纯向量对精确编号/专有名词失灵 | `01_rag_engine/retriever.py` BM25 + 向量 RRF 融合 + 绝对饱和定标 + 交叉精排 | MRR@5 **0.976**，要点命中 **97.6%** |
| **3. 库外问题爱胡编** | 只靠 Prompt 叮嘱「不要编造」 | 前置 `min_retrieval_score=0.22` 确定性拒答（1.6ms / 0 Token）+ 后置引文白名单硬校验 | 库外拒答 **100.0% (8/8)**，引文溯源 **100.0%** |
| **4. 换策略全靠体感** | 没固定测试集、改完不知好坏 | `01_rag_engine/eval/run_eval.py` 50 题黄金集一键跑三组同口径消融（支持离线/在线双模式） | 50 题在线实测总费 **¥0.2218**（单次 **¥0.0044**） |
| **5. 高并发/慢响应/单点挂** | 同步阻塞、8–12s 无首字、上游超时即 500 | `02_serving_gateway/` FastAPI 异步 SSE 网关 + SQLite WAL TTL 缓存 + 令牌桶限流 + 3 态熔断自动切备线 | 32 并发 **265.9 RPS**；DeepSeek V4.1 实弹 **299.1ms TTFT** / **8.0ms 缓存命中** / 死主线 **100% 自动降级** |

## 50 题真大模型在线实测（2026-12-26 · `deepseek-flash`）

> 完整原始报告与真实问答抽样见 [`01_rag_engine/eval/eval_report_online.md`](01_rag_engine/eval/eval_report_online.md)（离线零费基线见 [`eval_report.md`](01_rag_engine/eval/eval_report.md)）。评测集：42 题库内事实/表格/场景题 + 8 题库外必拒答题，`min_retrieval_score = 0.22`。

| 检索模式 | Recall@5（42 题） | MRR@5 | 真模型要点命中率 | 引文溯源率 | 库外拒答（8 题） | 误拒率 | 端到端平均耗时 | 50 题总成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector` | 97.6% (41/42) | 0.925 | 96.6% | 100.0% | 100.0% (8/8) | 31.0% | 956.3 ms | ¥0.1368 |
| `hybrid` | 100.0% (42/42) | 0.970 | 95.1% | 100.0% | 100.0% (8/8) | 2.4% | 1485.6 ms | ¥0.2061 |
| **`hybrid_rerank`（推荐）** | **100.0% (42/42)** | **0.976** | **97.6%** | **100.0%** | **100.0% (8/8)** | **2.4%** | **1570.3 ms** | **¥0.2218（单次 ¥0.0044）** |

## 模块总览

| 模块 | 状态 | 核心能力 | 验收产物 |
| :--- | :--- | :--- | :--- |
| `01_rag_engine/` | **已完成 W1 封板** | Markdown 标题树 + 原子表格父子分块、BM25 + 向量 RRF 混合检索、绝对饱和定标、Rerank 精排、前置硬拒答 + 后置引文白名单、50 题在线/离线消融评测 | `eval_report_online.md`、`pytest` 全绿 |
| `02_serving_gateway/` | **已完成 W2 实弹封板** | FastAPI 异步 SSE 代理（OpenAI 兼容 + RAG 桥接 + 推理思考流 `reasoning_content` 支持）、回环免代理直连、按租户 Token 桶限流、SQLite WAL TTL 缓存、3 态熔断器 + 主备自动降级、日预算熔断、单卡 4090 vLLM Compose 编排 | [`gateway_benchmark.md`](02_serving_gateway/loadtest/gateway_benchmark.md)（32 并发 265.9 RPS + 5 枪 DeepSeek V4.1 实弹 299.1ms TTFT / 8.0ms 缓存命中）、`pytest` **16/16 全绿** |
| `03_lora_finetune/` | **已完成 W3 上卡实弹封板** | 脱敏条款合成与 Pydantic v2 跨字段强校验、零泄漏 800/100/100 切分、纯 PyTorch/PEFT BF16 LoRA 脚本（`train_eval_peft.py`）+ LLaMA-Factory 24G/8G 双配置、四维三方横评引擎 | [`finetune_roi_report.md`](03_lora_finetune/finetune_roi_report.md)（**Base 7B `89.0% / 60.3%`** → **DeepSeek `95.0% / 86.2%`** → **LoRA 7B `100.0% / 99.2%`**，4.6 分钟收敛）、`pytest` **20/20 全绿** |

## 快速启动（01_rag_engine）

```powershell
# 1. 运行全量单元测试（零外部 API 依赖）
pytest tests/ -v

# 2. 运行 50 题黄金评测集（离线确定性基线，约 2 秒出报告）
python 01_rag_engine/eval/run_eval.py --offline

# 3. 接入真实 Embedding / Rerank / DeepSeek API 运行实测评测
Copy-Item .env.example .env
# 编辑 .env 填入你的 API Key 后执行：
python 01_rag_engine/eval/run_eval.py

# 4. 启动本地 RAG 演示 API 服务（默认 http://127.0.0.1:8088）
uvicorn api:app --app-dir 01_rag_engine --host 127.0.0.1 --port 8088

# 5. 运行 W2 异步流式网关 1/8/32/64 并发与容灾压测（生成 gateway_benchmark.md）
python 02_serving_gateway/loadtest/run_benchmark.py

# 6. 启动 W2 高并发 SSE 网关（默认 http://127.0.0.1:8089）
uvicorn gateway:app --app-dir 02_serving_gateway --host 127.0.0.1 --port 8089

# 7. 运行 W3 脱敏条款微调数据合成、零泄漏切分与离线评测冒烟（0 费用）
python 03_lora_finetune/data_pipeline/synthesize.py --count 1000
python 03_lora_finetune/data_pipeline/split_data.py
python 03_lora_finetune/eval_compare.py --offline
```
