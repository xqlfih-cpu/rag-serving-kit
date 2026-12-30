# rag-serving-kit v1.1.0 — Full W1 + W2 + W3 Live GPU Benchmark Release

All three pillars of `rag-serving-kit` are now **100% live-benchmarked** (`20/20 pytest` green, zero proprietary data):
- **W1 (`01_rag_engine/`)**: Atomic table preservation, hybrid BM25 + vector RRF + rerank, deterministic refusal & citation whitelist (**100.0% Recall@5**, **0.976 MRR@5**, **100.0% out-of-domain refusal**).
- **W2 (`02_serving_gateway/`)**: FastAPI async SSE gateway, SQLite WAL TTL cache, token-bucket rate limit, 3-state circuit-breaker failover (**265.9 RPS @ 32 concurrency**, **299.1 ms live TTFT**, **8.0 ms cache hit**).
- **W3 (`03_lora_finetune/`) — NEW in v1.1.0**: Completed real GPU BF16 LoRA training & 100-sample 3-way head-to-head benchmark!

## W3 Live GPU Benchmark Results (2026-12-30 · Zero-Leakage 800/100/100 Split)

Task: Structured Chinese labor-contract compliance extraction (8 categories, compliance flag, risk level, statutory numeric limit, legal basis + strict Pydantic v2 cross-field consistency `is_compliant == True <-> risk_level == "COMPLIANT"`).

| Model | Live Test Set | Strict JSON + Consistency Valid | Macro Field Score | Category / Compliance / Risk Acc | Statutory Numeric Hit | Consistency Errors | Est. Cost / 10k Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `Qwen2.5-7B-Instruct`** | 100 samples (RTX PRO 6000 BF16) | `89.0%` | `60.3%` | 87.0% / 74.0% / 46.0% | `23.5%` | 11 | ¥5.44 |
| **DeepSeek API (`deepseek-chat`)** | 100 samples (Live API, ¥0.1367 total) | `95.0%` | `86.2%` | 92.0% / 83.0% / 80.0% | `84.2%` | 5 | ¥13.67 |
| **BF16 LoRA `Qwen2.5-7B`** (`r=16, alpha=32`, 0.53% params, 4.6 min) | 100 samples (RTX PRO 6000 BF16) | **`100.0%`** | **`99.2%`** (**+38.9%**) | **100.0% / 98.0% / 98.0%** | **`100.0%`** (**+76.5%**) | **`0`** | ¥8.74 |

### Training Convergence (`03_lora_finetune/train_eval_peft.py`)
- Trainable parameters: `40,370,176 / 7,655,986,688` (**0.5273%**)
- Wall-clock time: **275.7 s (4.6 min)** across 3 epochs / 150 steps on 1x NVIDIA RTX PRO 6000 Blackwell (PyTorch 2.8.0+cu128)
- Validation loss: Epoch 1 `0.0159` -> Epoch 2 `0.0023` -> Epoch 3 `0.0010`

### New Additions & Honest Engineering Notes
- Added **`03_lora_finetune/train_eval_peft.py`**: Lightweight pure PyTorch + PEFT BF16 LoRA training & batched 100-sample evaluation script (`use_kernels=False`, `local_files_only=True`, zero heavy framework dependencies).
- Hardened **`03_lora_finetune/configs/run_autodl_4090.sh`** for China ModelScope mirrors and `/root/autodl-tmp` data disks.
- **Latency note**: Unmerged PEFT LoRA batch-16 inference P95 (`5353 ms`) is higher than Base (`3592 ms`) due to unmerged adapter matmul overhead; merging via `merge_and_unload()` restores Base 7B latency (and higher throughput under vLLM).
- **Distribution note**: Although train/val/test have strictly `0 / 0 / 0` normalized hash overlap, all three splits come from the same public-law synthetic template distribution; real customer deployments should add 200–500 anonymized real-world contracts for domain calibration.

Full benchmark details: [`03_lora_finetune/finetune_roi_report.md`](03_lora_finetune/finetune_roi_report.md)
