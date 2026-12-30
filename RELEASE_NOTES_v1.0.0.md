# rag-serving-kit v1.0.0

**Single-repo, zero-heavy-framework Python RAG + High-Concurrency Async SSE Gateway + Structured LoRA Finetune Evaluation Kit** — verified with **20/20 `pytest` passing** and real live-fire API benchmarks (zero proprietary data).

## Highlights

### 1. `01_rag_engine/` — Atomic Tables, Hybrid Search & Deterministic Refusal
- Markdown heading-tree parser + **atomic table preservation** + **parent-child chunking** (`ingest.py`)
- **BM25 + Dense Vector RRF hybrid retrieval** + absolute score calibration + cross-encoder reranking (`retriever.py`)
- **Pre-LLM deterministic refusal gate** (`1.6 ms`, `0` tokens when `top_score < 0.22`) + **post-generation citation whitelist validator** (`generator.py`)
- **50-Question Online Benchmark (`deepseek-flash`)**:
  - `hybrid_rerank`: **100.0% Recall@5 (42/42)** | **0.976 MRR@5** | **97.6% key-point hit** | **100.0% out-of-domain refusal (8/8)** | **2.4% false refusal (1/42 borderline Q03)** | **¥0.2218 / 50 queries**

### 2. `02_serving_gateway/` — FastAPI Async SSE Gateway & Failover
- OpenAI-compatible async SSE proxy with reasoning-stream (`delta.reasoning_content`) passthrough and loopback proxy bypass (`trust_env=False`)
- Per-tenant token-bucket rate limiter, SQLite WAL TTL cache (cache keys separated by thinking mode), 3-state circuit breaker with primary/backup failover, daily budget guard, and single-4090 vLLM Compose template
- **Live-Fire & Load Benchmark**: **265.9 RPS** @ 32 concurrency | **299.1 ms** live DeepSeek TTFT | **8.0 ms** SQLite WAL cache hit | **100% failover** on dead primary

### 3. `03_lora_finetune/` — Zero-Leakage Data Pipeline, QLoRA Configs & 4D Evaluator
- Strict Pydantic v2 `ClauseExtraction` schema with cross-field state consistency validator (`is_compliant == True <-> risk_level == "COMPLIANT"`)
- Deterministic 1,000-sample public-law clause synthesizer + stratified **800 / 100 / 100** splitter with verified **`0 / 0 / 0` cross-split hash overlap** and ready-to-mount LLaMA-Factory `dataset_info.json`
- Dual QLoRA configs (`configs/qwen_qlora.yaml` for RTX 4090 24GB + `configs/qwen_3b_qlora_8gb.yaml` for 8GB VRAM) and one-click `configs/run_autodl_4090.sh`
- **100-Sample Live Cloud Baseline (`deepseek-chat`)**: **95.0%** strict JSON + consistency validity (5 real `consistency_error` cases caught!) | **86.2%** Macro field score | **2001 ms** P95 latency | **¥13.67 / 10k calls**

## Honest Scope & Known Boundaries
- Atomic table preservation targets clean Markdown tables; multi-page merged PDF tables and multi-sheet Excel files require domain-specific preprocessors.
- Refusal threshold (`0.22`) is calibrated for the included corpus/embedding model and should be recalibrated on your own 50-question eval set.
- `03_lora_finetune/finetune_roi_report.md` currently records measured live `deepseek-chat` numbers and explicitly marks `Base Qwen2.5-7B` & `QLoRA Qwen2.5-7B` as pending GPU run (`bash 03_lora_finetune/configs/run_autodl_4090.sh`).

## Quickstart
```bash
git clone https://github.com/xqlfih-cpu/rag-serving-kit.git
cd rag-serving-kit
pip install -r requirements.txt
pytest tests/ -v
python 01_rag_engine/eval/run_eval.py --offline
```
