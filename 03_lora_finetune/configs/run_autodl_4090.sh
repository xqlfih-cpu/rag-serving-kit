#!/usr/bin/env bash
# One-click AutoDL RTX 4090 (24GB) workflow:
# 1) Generate & verify 800/100/100 zero-leakage splits
# 2) Run LLaMA-Factory QLoRA training (~18 min)
# 3) Merge LoRA adapter -> BF16 weights
# 4) Serve Base 7B & QLoRA 7B via vLLM and run 3-way head-to-head eval_compare.py
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/5] Preparing zero-leakage 800/100/100 dataset ==="
python3 03_lora_finetune/data_pipeline/synthesize.py --count 1000
python3 03_lora_finetune/data_pipeline/split_data.py

echo "=== [2/5] Running LLaMA-Factory QLoRA SFT (Qwen2.5-7B-Instruct) ==="
# Tip: On AutoDL China mirror, set HF_ENDPOINT=https://hf-mirror.com or USE_MODELSCOPE_HUB=1
export USE_MODELSCOPE_HUB="${USE_MODELSCOPE_HUB:-1}"
llamafactory-cli train 03_lora_finetune/configs/qwen_qlora.yaml

echo "=== [3/5] Merging QLoRA adapter into BF16 export ==="
llamafactory-cli export 03_lora_finetune/configs/merge_lora.yaml

echo "=== [4/5] Evaluating Base 7B vs QLoRA 7B via local vLLM OpenAI API ==="
# Run Base 7B first (port 8001), evaluate, shut down, then QLoRA 7B (port 8002) to stay inside 1x 4090 24GB VRAM.
python3 -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct \
  --port 8001 --gpu-memory-utilization 0.88 --max-model-len 2048 > /tmp/vllm_base.log 2>&1 &
BASE_PID=$!
trap 'kill $BASE_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8001/v1/models >/dev/null && break
  sleep 2
done
python3 03_lora_finetune/eval_compare.py \
  --endpoint-name "Base Qwen2.5-7B" \
  --base-url "http://127.0.0.1:8001/v1" \
  --model "Qwen/Qwen2.5-7B-Instruct" \
  --gpu-hourly-rmb 2.5 \
  --save-json 03_lora_finetune/eval_results/base_7b.json
kill "$BASE_PID" && wait "$BASE_PID" 2>/dev/null || true

python3 -m vllm.entrypoints.openai.api_server \
  --model 03_lora_finetune/exports/qwen25-7b-labor-merged \
  --port 8002 --gpu-memory-utilization 0.88 --max-model-len 2048 > /tmp/vllm_qlora.log 2>&1 &
QLORA_PID=$!
trap 'kill $QLORA_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8002/v1/models >/dev/null && break
  sleep 2
done
python3 03_lora_finetune/eval_compare.py \
  --endpoint-name "QLoRA Qwen2.5-7B" \
  --base-url "http://127.0.0.1:8002/v1" \
  --model "03_lora_finetune/exports/qwen25-7b-labor-merged" \
  --gpu-hourly-rmb 2.5 \
  --save-json 03_lora_finetune/eval_results/qlora_7b.json
kill "$QLORA_PID" && wait "$QLORA_PID" 2>/dev/null || true

echo "=== [5/5] Merging all saved JSON benchmarks -> finetune_roi_report.md ==="
python3 03_lora_finetune/eval_compare.py --render-report
echo "[DONE] Inspect 03_lora_finetune/finetune_roi_report.md"
