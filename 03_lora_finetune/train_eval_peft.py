#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_lora_finetune/train_eval_peft.py — 轻量纯 PyTorch + PEFT BF16 LoRA 训练与双 100 题横评脚本

适用场景：
  - 拥有 >=24GB 显存单卡（RTX 4090 / 5090 / PRO 6000 / A100）且不想装重型 LLaMA-Factory / bitsandbytes 依赖；
  - 自动在本地权重上依次跑完：Base 7B 100 题基线 -> BF16 LoRA 训练（r=16, alpha=32, 3 epoch）-> LoRA 7B 100 题对比 -> 渲染 finetune_roi_report.md。
  - 默认传 use_kernels=False 与 local_files_only=True，彻底避免 transformers 新版联网拉远程算子报错。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_compare as ec  # noqa: E402


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure PyTorch + PEFT BF16 LoRA trainer & 100-sample evaluator")
    ap.add_argument("--model-dir", required=True, help="Local HuggingFace/ModelScope model directory (e.g. Qwen2.5-7B-Instruct)")
    ap.add_argument("--save-dir", default=str(HERE / "saves" / "qwen25-7b-labor-lora"), help="LoRA adapter output dir")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gpu-hourly-rmb", type=float, default=2.5)
    ap.add_argument("--merge-export-dir", default="", help="Optional: merge_and_unload() BF16 export dir for vLLM")
    args = ap.parse_args()

    train_rows = load_jsonl(HERE / "data" / "train.jsonl")
    val_rows = load_jsonl(HERE / "data" / "val.jsonl")
    test_rows = load_jsonl(HERE / "data" / "test.jsonl")

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        use_kernels=False,
        local_files_only=True,
    )

    def build_prompt_text(row: dict) -> str:
        msgs = [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": f"请审查以下劳动合同或 HR 制度条款，输出结构化合规风控 JSON：\n{row['input']}"},
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def evaluate_model(mdl, rows: list[dict], endpoint_name: str, model_name: str, save_path: Path) -> dict:
        mdl.eval()
        tok.padding_side = "left"
        results = []
        t_all = time.perf_counter()
        bs = max(1, args.eval_batch_size)
        for i in range(0, len(rows), bs):
            batch = rows[i : i + bs]
            prompts = [build_prompt_text(r) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
            t0 = time.perf_counter()
            out = mdl.generate(
                **enc,
                max_new_tokens=360,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            in_len = enc["input_ids"].shape[1]
            for j, r in enumerate(batch):
                gen_ids = out[j][in_len:]
                raw = tok.decode(gen_ids, skip_special_tokens=True).strip()
                sc = ec.score_single_prediction(r["target"], raw)
                sc.update({
                    "id": r["id"],
                    "category_gold": r["category"],
                    "latency_ms": round(dt_ms, 1),
                    "prompt_tokens": int(enc["attention_mask"][j].sum().item()),
                    "completion_tokens": int((gen_ids != tok.pad_token_id).sum().item()),
                })
                results.append(sc)
            print(f"  [{endpoint_name}] {min(i + bs, len(rows))}/{len(rows)} ({time.perf_counter() - t_all:.1f}s)", flush=True)
        summary = ec.aggregate_metrics(
            endpoint_name=endpoint_name,
            model=model_name,
            mode="live",
            sample_results=results,
            gpu_hourly_rmb=args.gpu_hourly_rmb,
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps({"summary": summary, "samples": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] {endpoint_name}: valid={summary['json_valid_rate']*100:.1f}%, macro={summary['macro_field_score']*100:.1f}%")
        return summary

    print("=== [1/3] Evaluating Base Model ===")
    evaluate_model(model, test_rows, "Base Qwen2.5-7B", "Qwen2.5-7B-Instruct", HERE / "eval_results" / "base_7b.json")

    print("=== [2/3] Training BF16 LoRA ===")
    tok.padding_side = "right"
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    class SFTDataset(Dataset):
        def __init__(self, rows: list[dict]):
            self.items = []
            for r in rows:
                prompt = build_prompt_text(r)
                full = prompt + r["output"] + tok.eos_token
                p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
                f_ids = tok(full, add_special_tokens=False, truncation=True, max_length=1024)["input_ids"]
                cut = min(len(p_ids), len(f_ids))
                labels = [-100] * cut + f_ids[cut:]
                self.items.append((f_ids, labels))

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            return self.items[idx]

    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        ids, attn, labs = [], [], []
        for f_ids, lab in batch:
            pad = max_l - len(f_ids)
            ids.append(f_ids + [tok.pad_token_id] * pad)
            attn.append([1] * len(f_ids) + [0] * pad)
            labs.append(lab + [-100] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labs, dtype=torch.long),
        }

    dl_train = DataLoader(SFTDataset(train_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dl_val = DataLoader(SFTDataset(val_rows), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    total_steps = math.ceil(len(dl_train) / args.grad_accum) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(5, int(total_steps * 0.1)), num_training_steps=total_steps)

    t_tr = time.perf_counter()
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        running = 0.0
        for bi, batch in enumerate(dl_train, 1):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running += loss.item()
            if bi % args.grad_accum == 0 or bi == len(dl_train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 15 == 0 or step == total_steps:
                    print(f"  ep={ep}/{args.epochs} step={step}/{total_steps} loss={running:.4f} ({time.perf_counter() - t_tr:.1f}s)", flush=True)
                running = 0.0
        model.eval()
        vloss = 0.0
        with torch.inference_mode():
            for vb in dl_val:
                vb = {k: v.to("cuda") for k, v in vb.items()}
                vloss += model(**vb).loss.item()
        print(f"  [Epoch {ep}] val_loss={vloss / len(dl_val):.4f}", flush=True)

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.save_dir)
    tok.save_pretrained(args.save_dir)

    if args.merge_export_dir:
        merged = model.merge_and_unload()
        Path(args.merge_export_dir).mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(args.merge_export_dir)
        tok.save_pretrained(args.merge_export_dir)
        model = merged

    print("=== [3/3] Evaluating LoRA Model ===")
    evaluate_model(model, test_rows, "BF16 LoRA Qwen2.5-7B", "Qwen2.5-7B-Instruct+LoRA", HERE / "eval_results" / "qlora_7b.json")
    ec.render_roi_report(HERE / "eval_results", HERE / "finetune_roi_report.md")
    print(f"[DONE] Report rendered -> {HERE / 'finetune_roi_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
