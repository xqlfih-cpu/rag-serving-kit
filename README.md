# rag-serving-kit

面向真实商业交付与工程评测的轻量级 **AI 知识库（RAG）+ 高并发流式网关（vLLM）+ 结构化微调（QLoRA）** 端到端实战底座。

- **在线交互演示与定制主页**：https://fire-hogwarts.top/ （GitHub Pages 镜像：https://xqlfih-cpu.github.io/rag-serving-kit/）
- **AI 技术选型尽调评分卡（公开咨询样板）**：https://fire-hogwarts.top/tech-due-diligence.html （GitHub Pages 镜像：https://xqlfih-cpu.github.io/rag-serving-kit/tech-due-diligence.html）
- **配套开源多 Agent 工程指挥台骨架**：https://github.com/xqlfih-cpu/agent-workbench-kit （手机遥控派活 + Worktree 隔离 + Diff 审批 + 急停与额度雷达）
- **零重框架黑盒**：不依赖 LangChain / LlamaIndex，核心检索、分块、融合、拒答、限流、校验全部确定性可测。
- **数据说话**：每个模块均附独立自动化评测/压测脚本与可复现对比报告。
- **合规声明**：内置演示语料全部为公开法律法规与通用职场常识，不含任何企业专有数据。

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
| `01_rag_engine/` | **已完成 W1 封板** | Markdown 标题树 + 原子表格父子分块、BM25 + 向量 RRF 混合检索、绝对饱和定标、Rerank 精排、前置硬拒答 + 后置引文白名单、50 题在线/离线消融评测 | `eval_report_online.md`、`pytest` 7/7 全绿 |
| `02_serving_gateway/` | 待开工（W2） | FastAPI 异步 SSE 网关、Token 桶限流、缓存、超时降级、vLLM 单卡 4090 部署与并发压测 | `vllm_benchmark.md`、`locustfile.py` |
| `03_lora_finetune/` | 待开工（W3） | 脱敏结构化条款抽取数据管线、LLaMA-Factory QLoRA 微调、Base 7B vs QLoRA 7B vs 云端 API 三方横评 | `finetune_roi_report.md` |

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

# 4. 启动本地演示 API 服务（默认 http://127.0.0.1:8088）
uvicorn api:app --app-dir 01_rag_engine --host 127.0.0.1 --port 8088
```
