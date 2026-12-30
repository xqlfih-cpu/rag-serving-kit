#!/usr/bin/env bash
# One-click AutoDL RTX 4090 (24GB) workflow (hardened for AutoDL China mirror & /root/autodl-tmp disk):
# 1) Verify/download Qwen2.5-7B-Instruct ONCE to $WORK_DIR/models/ (avoids filling 30GB root disk & HF timeout)
# 2) Generate & verify 800/100/100 zero-leakage splits
# 3) Run LLaMA-Factory QLoRA training (~15–20 min)
# 4) Merge LoRA adapter -> BF16 weights on $WORK_DIR/exports/
# 5) Serve Base 7B & QLoRA 7B sequentially via vLLM, run 100-sample eval_compare.py, render finetune_roi_report.md
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

# Auto-use AutoDL's large data disk (/root/autodl-tmp) if present so 30GB system disk never fills up
if [ -d "/root/autodl-tmp" ]; then
  WORK_DIR="${WORK_DIR:-/root/autodl-tmp/rag_w3}"
else
  WORK_DIR="${WORK_DIR:-$REPO_ROOT/03_lora_finetune/outputs}"
fi
mkdir -p "$WORK_DIR/models" "$WORK_DIR/saves" "$WORK_DIR/exports"

BASE_MODEL_DIR="${BASE_MODEL_DIR:-$WORK_DIR/models/Qwen2.5-7B-Instruct}"
LORA_SAVE_DIR="$WORK_DIR/saves/qwen25-7b-labor-qlora"
MERGED_DIR="$WORK_DIR/exports/qwen25-7b-labor-merged"
GPU_HOURLY_RMB="${GPU_HOURLY_RMB:-2.5}"

echo "=== [0/5] Pre-flight check & single ModelScope download -> $BASE_MODEL_DIR ==="
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export USE_MODELSCOPE_HUB="${USE_MODELSCOPE_HUB:-1}"
export VLLM_USE_MODELSCOPE="${VLLM_USE_MODELSCOPE:-True}"

command -v llamafactory-cli >/dev/null || { echo "[ERR] Missing llamafactory-cli. Run: pip install llamafactory bitsandbytes"; exit 1; }
python3 -c "import vllm" 2>/dev/null || { echo "[ERR] Missing vllm. Run: pip install vllm"; exit 1; }

if [ ! -f "$BASE_MODEL_DIR/config.json" ]; then
  python3 -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct', local_dir='$BASE_MODEL_DIR')" \
    || huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir "$BASE_MODEL_DIR"
fi

echo "=== [1/5] Preparing zero-leakage 800/100/100 dataset ==="
python3 03_lora_finetune/data_pipeline/synthesize.py --count 1000
python3 03_lora_finetune/data_pipeline/split_data.py

echo "=== [2/5] Running LLaMA-Factory QLoRA SFT (Qwen2.5-7B-Instruct) ==="
llamafactory-cli train 03_lora_finetune/configs/qwen_qlora.yaml \
  model_name_or_path="$BASE_MODEL_DIR" \
  output_dir="$LORA_SAVE_DIR"

echo "=== [3/5] Merging QLoRA adapter into BF16 export -> $MERGED_DIR ==="
llamafactory-cli export 03_lora_finetune/configs/merge_lora.yaml \
  model_name_or_path="$BASE_MODEL_DIR" \
  adapter_name_or_path="$LORA_SAVE_DIR" \
  export_dir="$MERGED_DIR"

wait_vllm() {
  local port="$1"
  local logf="$2"
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null; then
      return 0
    fi
    sleep 2
  done
  echo "[ERR] vLLM failed to start on port ${port}. Tail of ${logf}:"
  tail -n 40 "$logf" || true
  return 1
}

echo "=== [4a/5] Evaluating Base Qwen2.5-7B via local vLLM (port 8001) ==="
python3 -m vllm.entrypoints.openai.api_server \
  --model "$BASE_MODEL_DIR" \
  --served-model-name "Qwen2.5-7B-Instruct" \
  --trust-remote-code \
  --port 8001 --gpu-memory-utilization 0.88 --max-model-len 2048 > /tmp/vllm_base.log 2>&1 &
BASE_PID=$!
trap 'kill $BASE_PID 2>/dev/null || true' EXIT
wait_vllm 8001 /tmp/vllm_base.log

python3 03_lora_finetune/eval_compare.py \
  --endpoint-name "Base Qwen2.5-7B" \
  --base-url "http://127.0.0.1:8001/v1" \
  --model "Qwen2.5-7B-Instruct" \
  --no-json-mode \
  --concurrency 4 \
  --gpu-hourly-rmb "$GPU_HOURLY_RMB" \
  --save-json 03_lora_finetune/eval_results/base_7b.json
kill "$BASE_PID" && wait "$BASE_PID" 2>/dev/null || true
sleep 5

echo "=== [4b/5] Evaluating QLoRA Qwen2.5-7B via local vLLM (port 8002) ==="
python3 -m vllm.entrypoints.openai.api_server \
  --model "$MERGED_DIR" \
  --served-model-name "Qwen2.5-7B-Labor-QLoRA" \
  --trust-remote-code \
  --port 8002 --gpu-memory-utilization 0.88 --max-model-len 2048 > /tmp/vllm_qlora.log 2>&1 &
QLORA_PID=$!
trap 'kill $QLORA_PID 2>/dev/null || true' EXIT
wait_vllm 8002 /tmp/vllm_qlora.log

python3 03_lora_finetune/eval_compare.py \
  --endpoint-name "QLoRA Qwen2.5-7B" \
  --base-url "http://127.0.0.1:8002/v1" \
  --model "Qwen2.5-7B-Labor-QLoRA" \
  --no-json-mode \
  --concurrency 4 \
  --gpu-hourly-rmb "$GPU_HOURLY_RMB" \
  --save-json 03_lora_finetune/eval_results/qlora_7b.json
kill "$QLORA_PID" && wait "$QLORA_PID" 2>/dev/null || true

echo "=== [5/5] Merging all saved JSON benchmarks -> finetune_roi_report.md ==="
python3 03_lora_finetune/eval_compare.py --render-report
echo "[DONE] Download these 3 small files back to local repo before shutting down AutoDL:"
echo "  1) 03_lora_finetune/eval_results/base_7b.json"
echo "  2) 03_lora_finetune/eval_results/qlora_7b.json"
echo "  3) 03_lora_finetune/finetune_roi_report.md"
