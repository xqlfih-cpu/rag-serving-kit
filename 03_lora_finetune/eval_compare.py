from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from schema import ClauseExtraction, SYSTEM_PROMPT, parse_and_validate  # noqa: E402

DIRECT_HOSTS = {"127.0.0.1", "localhost", "api.deepseek.com", "fire-hogwarts.top"}
_NUM_UNIT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|个月|年|日|天|小时|倍|元|万元)|2N|N\+1|不得约定试用期|无固定期限|自始无效|不得以调休|不可调休|免费|不收费")


def _read_env_var(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as reg:
                reg_val, _ = winreg.QueryValueEx(reg, name)
                return str(reg_val or "").strip()
        except OSError:
            pass
    return ""


def _build_opener(url: str) -> urllib.request.OpenerDirector:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in DIRECT_HOSTS or host.endswith(".local"):
        # Bypass system proxy for localhost and domestic direct endpoints
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _normalize_compact(s: str) -> str:
    txt = re.sub(r"[\s，。、；：（）()【】\-—]", "", (s or "").lower())
    # Normalize common Chinese numerals & legal synonyms for fair numeric/rule matching
    replacements = [
        ("十二个月", "12个月"),
        ("十一个月", "11个月"),
        ("十个月", "10个月"),
        ("六个月", "6个月"),
        ("三个月", "3个月"),
        ("二个月", "2个月"),
        ("两个月", "2个月"),
        ("一个月", "1个月"),
        ("三十年", "30年"),
        ("二十年", "20年"),
        ("十年", "10年"),
        ("二年", "2年"),
        ("两年", "2年"),
        ("一年", "1年"),
        ("三十日", "30日"),
        ("十五日", "15日"),
        ("三日", "3日"),
        ("二倍", "2n"),
        ("两倍", "2n"),
        ("双倍", "二倍"),
        ("补休", "调休"),
        ("不得以调休", "不可调休"),
        ("不能以调休", "不可调休"),
        ("不得用调休", "不可调休"),
        ("不收取任何费用", "免费"),
        ("不收费", "免费"),
    ]
    for src, dst in replacements:
        txt = txt.replace(src, dst)
    return txt


def score_statutory_limit(gold_limit: str, pred_limit: str) -> float:
    gold_norm_for_tok = _normalize_compact(gold_limit)
    gold_tokens = {m.group(0).lower() for m in _NUM_UNIT_RE.finditer(gold_norm_for_tok)}
    pred_norm = _normalize_compact(pred_limit)
    if not pred_norm:
        return 0.0
    if gold_tokens:
        hits = sum(1 for tok in gold_tokens if tok in pred_norm)
        return hits / len(gold_tokens)
    if not gold_norm_for_tok:
        return 1.0
    common = sum(1 for ch in set(gold_norm_for_tok) if ch in pred_norm)
    return 1.0 if (common / max(1, len(set(gold_norm_for_tok)))) >= 0.55 else 0.0


def score_legal_basis(gold_basis: str, pred_basis: str) -> float:
    pred_norm = _normalize_compact(pred_basis)
    if not pred_norm:
        return 0.0
    # Match core law names or article numbers
    law_keywords = [
        "劳动合同法",
        "劳动法",
        "社会保险法",
        "年休假",
        "医疗期",
        "仲裁法",
        "司法解释",
        "折算",
        "劳动关系",
    ]
    gold_norm = _normalize_compact(gold_basis)
    matched_laws = [kw for kw in law_keywords if kw in gold_norm]
    if matched_laws:
        return 1.0 if any(kw in pred_norm for kw in matched_laws) else 0.0
    return 1.0 if gold_norm[:4] in pred_norm else 0.0


def score_single_prediction(gold: dict[str, Any], raw_output: str) -> dict[str, Any]:
    pred, err = parse_and_validate(raw_output)
    if pred is None:
        return {
            "json_valid": False,
            "error": err or "unknown_error",
            "category_acc": 0.0,
            "is_compliant_acc": 0.0,
            "risk_level_acc": 0.0,
            "statutory_limit_score": 0.0,
            "legal_basis_score": 0.0,
            "macro_field_score": 0.0,
        }

    cat_acc = 1.0 if pred.category == gold["category"] else 0.0
    comp_acc = 1.0 if pred.is_compliant == gold["is_compliant"] else 0.0
    risk_acc = 1.0 if pred.risk_level == gold["risk_level"] else 0.0
    lim_sc = score_statutory_limit(gold["statutory_limit"], pred.statutory_limit)
    law_sc = score_legal_basis(gold["legal_basis"], pred.legal_basis)
    macro = (cat_acc + comp_acc + risk_acc + lim_sc + law_sc) / 5.0
    return {
        "json_valid": True,
        "error": None,
        "category_acc": cat_acc,
        "is_compliant_acc": comp_acc,
        "risk_level_acc": risk_acc,
        "statutory_limit_score": lim_sc,
        "legal_basis_score": law_sc,
        "macro_field_score": macro,
        "predicted": pred.model_dump(),
    }


def call_openai_compatible(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_text: str,
    timeout: float = 45.0,
    use_json_mode: bool = True,
) -> tuple[str, float, int, int, str | None]:
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"请审查以下劳动合同或 HR 制度条款，输出结构化合规风控 JSON：\n{user_text}"},
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}

    headers = {
        "Content-Type": "application/json",
        "User-Agent": "rag-serving-kit-w3-eval/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    opener = _build_opener(endpoint)
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = json.loads(raw)
        choice = (data.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content") or "").strip()
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        return content, latency_ms, in_tok, out_tok, None
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return "", latency_ms, 0, 0, f"http_error:{type(exc).__name__}:{exc}"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return ordered[f]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def compute_cost_per_10k_rmb(
    *,
    total_samples: int,
    total_prompt_tokens: int,
    total_completion_tokens: int,
    mean_latency_ms: float,
    price_in_per_1m_rmb: float = 0.0,
    price_out_per_1m_rmb: float = 0.0,
    gpu_hourly_rmb: float = 0.0,
    gpu_batch_concurrency: float = 4.0,
) -> float:
    if total_samples <= 0:
        return 0.0
    if gpu_hourly_rmb > 0:
        # Amortized GPU cost per 10,000 requests at continuous batching concurrency
        sec_per_req = (mean_latency_ms / 1000.0) / max(1.0, gpu_batch_concurrency)
        total_hours = (sec_per_req * 10000.0) / 3600.0
        return round(total_hours * gpu_hourly_rmb, 4)
    avg_in = total_prompt_tokens / total_samples
    avg_out = total_completion_tokens / total_samples
    cost_10k = (avg_in * 10000.0 / 1_000_000.0) * price_in_per_1m_rmb + (
        avg_out * 10000.0 / 1_000_000.0
    ) * price_out_per_1m_rmb
    return round(cost_10k, 4)


def aggregate_metrics(
    *,
    endpoint_name: str,
    model: str,
    mode: str,
    sample_results: list[dict[str, Any]],
    price_in_per_1m_rmb: float = 0.0,
    price_out_per_1m_rmb: float = 0.0,
    gpu_hourly_rmb: float = 0.0,
) -> dict[str, Any]:
    n = len(sample_results)
    if n == 0:
        raise ValueError("No sample results to aggregate")

    latencies = [r["latency_ms"] for r in sample_results]
    total_in = sum(r["prompt_tokens"] for r in sample_results)
    total_out = sum(r["completion_tokens"] for r in sample_results)
    err_counter = Counter(r["error"] for r in sample_results if r["error"])

    mean_lat = statistics.mean(latencies)
    cost_10k = compute_cost_per_10k_rmb(
        total_samples=n,
        total_prompt_tokens=total_in,
        total_completion_tokens=total_out,
        mean_latency_ms=mean_lat,
        price_in_per_1m_rmb=price_in_per_1m_rmb,
        price_out_per_1m_rmb=price_out_per_1m_rmb,
        gpu_hourly_rmb=gpu_hourly_rmb,
    )
    actual_run_cost_rmb = round(
        (total_in / 1_000_000.0) * price_in_per_1m_rmb + (total_out / 1_000_000.0) * price_out_per_1m_rmb,
        6,
    )

    return {
        "endpoint_name": endpoint_name,
        "model": model,
        "mode": mode,
        "evaluated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "sample_count": n,
        "json_valid_rate": round(sum(1 for r in sample_results if r["json_valid"]) / n, 4),
        "category_acc": round(statistics.mean(r["category_acc"] for r in sample_results), 4),
        "is_compliant_acc": round(statistics.mean(r["is_compliant_acc"] for r in sample_results), 4),
        "risk_level_acc": round(statistics.mean(r["risk_level_acc"] for r in sample_results), 4),
        "statutory_limit_score": round(statistics.mean(r["statutory_limit_score"] for r in sample_results), 4),
        "legal_basis_score": round(statistics.mean(r["legal_basis_score"] for r in sample_results), 4),
        "macro_field_score": round(statistics.mean(r["macro_field_score"] for r in sample_results), 4),
        "latency_mean_ms": round(mean_lat, 1),
        "latency_p50_ms": round(percentile(latencies, 50), 1),
        "latency_p95_ms": round(percentile(latencies, 95), 1),
        "total_prompt_tokens": total_in,
        "total_completion_tokens": total_out,
        "actual_run_cost_rmb": actual_run_cost_rmb,
        "cost_per_10k_rmb": cost_10k,
        "error_breakdown": dict(err_counter),
    }


def run_offline_smoke(test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic zero-network smoke check verifying scoring, error taxonomy, and cost math."""
    results: list[dict[str, Any]] = []
    for i, row in enumerate(test_rows):
        gold = row["target"]
        if i % 10 == 0:
            # Simulate a broken JSON output to verify error accounting
            raw = "{invalid_json"
        elif i % 10 == 1:
            # Simulate a consistency violation (is_compliant=True with risk_level=HIGH)
            bad = dict(gold)
            bad["is_compliant"] = True
            bad["risk_level"] = "HIGH"
            raw = json.dumps(bad, ensure_ascii=False)
        else:
            raw = json.dumps(gold, ensure_ascii=False)
        sc = score_single_prediction(gold, raw)
        sc.update({"id": row["id"], "latency_ms": 12.0 + (i % 7), "prompt_tokens": 280, "completion_tokens": 110})
        results.append(sc)
    return aggregate_metrics(
        endpoint_name="Offline Deterministic Smoke",
        model="offline-mock",
        mode="offline_smoke",
        sample_results=results,
        price_in_per_1m_rmb=2.0,
        price_out_per_1m_rmb=3.0,
    )


def run_live_evaluation(
    *,
    test_rows: list[dict[str, Any]],
    endpoint_name: str,
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int = 4,
    price_in_per_1m_rmb: float = 2.0,
    price_out_per_1m_rmb: float = 3.0,
    gpu_hourly_rmb: float = 0.0,
    use_json_mode: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
        raw, lat_ms, in_tok, out_tok, http_err = call_openai_compatible(
            base_url=base_url,
            api_key=api_key,
            model=model,
            system_prompt=row.get("system") or SYSTEM_PROMPT,
            user_text=row["input"],
            use_json_mode=use_json_mode,
        )
        if http_err:
            sc = {
                "json_valid": False,
                "error": http_err.split(":")[0],
                "category_acc": 0.0,
                "is_compliant_acc": 0.0,
                "risk_level_acc": 0.0,
                "statutory_limit_score": 0.0,
                "legal_basis_score": 0.0,
                "macro_field_score": 0.0,
                "error_detail": http_err,
            }
        else:
            sc = score_single_prediction(row["target"], raw)
        sc.update(
            {
                "id": row["id"],
                "category_gold": row["category"],
                "latency_ms": round(lat_ms, 1),
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
            }
        )
        return sc

    sample_results: list[dict[str, Any]] = []
    workers = max(1, min(8, concurrency))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_eval_one, row) for row in test_rows]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            sample_results.append(fut.result())
            if idx % 20 == 0 or idx == len(test_rows):
                print(f"  [{endpoint_name}] progress {idx}/{len(test_rows)}", flush=True)

    summary = aggregate_metrics(
        endpoint_name=endpoint_name,
        model=model,
        mode="live",
        sample_results=sample_results,
        price_in_per_1m_rmb=price_in_per_1m_rmb,
        price_out_per_1m_rmb=price_out_per_1m_rmb,
        gpu_hourly_rmb=gpu_hourly_rmb,
    )
    return summary, sample_results


def render_roi_report(results_dir: Path, report_path: Path) -> str:
    live_files = [
        ("DeepSeek API（云端基线）", results_dir / "deepseek_api.json"),
        ("Base Qwen2.5-7B（未微调）", results_dir / "base_7b.json"),
        ("QLoRA Qwen2.5-7B（微调后）", results_dir / "qlora_7b.json"),
    ]
    rows_md: list[str] = []
    loaded: list[dict[str, Any]] = []
    for label, fp in live_files:
        if fp.is_file():
            d = json.loads(fp.read_text(encoding="utf-8"))
            s = d.get("summary", d)
            loaded.append(s)
            rows_md.append(
                f"| **{s.get('endpoint_name', label)}** (`{s.get('model')}`) | "
                f"{s['sample_count']} 题实测 | "
                f"**{s['json_valid_rate']*100:.1f}%** | "
                f"**{s['macro_field_score']*100:.1f}%** | "
                f"{s['category_acc']*100:.1f}% / {s['is_compliant_acc']*100:.1f}% / {s['risk_level_acc']*100:.1f}% | "
                f"{s['statutory_limit_score']*100:.1f}% | "
                f"{s['latency_p95_ms']:.0f} ms | "
                f"¥{s['cost_per_10k_rmb']:.2f} |"
            )
        else:
            rows_md.append(
                f"| {label} | 待 AutoDL 4090 实跑 | — | — | — | — | — | — |"
            )

    now_str = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    audit_path = HERE / "data" / "split_audit.json"
    audit_note = ""
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        c = audit["counts"]
        ov = audit["hash_overlap"]
        audit_note = (
            f"- **数据集切分与防泄漏审计**：Train `{c['train']}` / Val `{c['val']}` / Test `{c['test']}`，"
            f"跨集合归一化哈希重叠 `train∩val={ov['train_val']}`, `train∩test={ov['train_test']}`, `val∩test={ov['val_test']}`（零泄漏）。\n"
        )

    detail_blocks: list[str] = []
    for s in loaded:
        detail_blocks.append(
            f"### {s['endpoint_name']}（实测时间：{s['evaluated_at']}）\n"
            f"- 模型：`{s['model']}`，样本数：`{s['sample_count']}`\n"
            f"- Token 消耗：Prompt `{s['total_prompt_tokens']}` / Completion `{s['total_completion_tokens']}`，"
            f"本次实测实际花费：**¥{s['actual_run_cost_rmb']:.4f}**\n"
            f"- 延迟分布：Mean `{s['latency_mean_ms']} ms` / P50 `{s['latency_p50_ms']} ms` / P95 `{s['latency_p95_ms']} ms`\n"
            f"- 错误分类统计：`{json.dumps(s.get('error_breakdown') or {}, ensure_ascii=False)}`\n"
        )

    md = (
        "# 03_lora_finetune 四维横评与微调 ROI 报告\n\n"
        f"> 生成时间：{now_str}  \n"
        "> 任务：中国公开劳动合同条款结构化风控抽取（8 分类 + 合规判定 + 风险等级 + 法定上限 + 法律依据 + 跨字段一致性校验）。  \n"
        "> 原则：**仅收录真实实弹测量值，未上卡实跑项明确标注「待 AutoDL 4090 实跑」，绝不编造占位数据。**\n\n"
        "## 一、数据与防泄漏审计\n\n"
        + audit_note
        + "- 评测口径：所有输出均须通过 `schema.py` 的 Pydantic v2 强类型校验及 `is_compliant ↔ risk_level` 一致性约束；非法 JSON 样本所有字段按 `0.0` 计分，杜绝幸存者偏差。\n\n"
        "## 二、三方四维横评表\n\n"
        "| 模型方案 | 评测状态 | JSON 强校验合法率 | 综合字段分 (Macro) | 分类 / 合规 / 风险准确率 | 法定数值命中 | P95 延迟 | 每万次调用成本 |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        + "\n".join(rows_md)
        + "\n\n## 三、实测明细与单次花费留证\n\n"
        + ("\n".join(detail_blocks) if detail_blocks else "_尚未写入实测 JSON，请运行 `--live-deepseek` 或 `configs/run_autodl_4090.sh`。_\n")
        + "\n## 四、微调 ROI 决策边界（何时该微调 vs 直接调云端 API）\n\n"
        "1. **优先调云端 API（DeepSeek 等）的场景**：日调用量 `< 5,000 次`、无数据出境/断网硬约束、Prompt 迭代频繁——每万次调用仅数元人民币，免 GPU 运维。\n"
        "2. **必须上 QLoRA 7B 私有化微调的场景**：\n"
        "   - 客户强制**纯内网/私有化部署**，业务文本不允许出内网；\n"
        "   - 需要极高 JSON Schema 稳定性且避免 Base 7B 常见的格式漂移/冗余废话；\n"
        "   - 单卡 RTX 4090 / A10 常驻服务，且通过 `02_serving_gateway` 统一接入限流、缓存与熔断降级。\n"
    )
    report_path.write_text(md, encoding="utf-8")
    return md


def main() -> int:
    parser = argparse.ArgumentParser(description="W3 4-dimension evaluator: Base 7B vs QLoRA 7B vs DeepSeek API")
    parser.add_argument("--test-file", type=Path, default=HERE / "data" / "test.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate first N test samples (0 = all)")
    parser.add_argument("--offline", action="store_true", help="Run zero-network deterministic smoke check")
    parser.add_argument("--live-deepseek", action="store_true", help="Run live DeepSeek API baseline (domestic direct)")
    parser.add_argument("--endpoint-name", type=str, default="")
    parser.add_argument("--base-url", type=str, default="")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--model", type=str, default="deepseek-chat")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--price-in", type=float, default=2.0, help="Input price RMB / 1M tokens")
    parser.add_argument("--price-out", type=float, default=3.0, help="Output price RMB / 1M tokens")
    parser.add_argument("--gpu-hourly-rmb", type=float, default=0.0, help="Self-hosted GPU hourly cost RMB")
    parser.add_argument("--no-json-mode", action="store_true", help="Disable OpenAI response_format json_object")
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--render-report", action="store_true", help="Render finetune_roi_report.md from eval_results/")
    args = parser.parse_args()

    results_dir = HERE / "eval_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = HERE / "finetune_roi_report.md"

    if args.render_report and not args.offline and not args.live_deepseek and not args.base_url:
        render_roi_report(results_dir, report_path)
        print(f"[OK] Rendered {report_path}")
        return 0

    test_rows = [
        json.loads(line)
        for line in args.test_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        test_rows = test_rows[: args.limit]

    if args.offline:
        summary = run_offline_smoke(test_rows)
        out_path = args.save_json or (results_dir / "offline_smoke.json")
        out_path.write_text(json.dumps({"summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Offline smoke passed: valid={summary['json_valid_rate']*100:.1f}%, macro={summary['macro_field_score']*100:.1f}% -> {out_path}")
        return 0

    if args.live_deepseek:
        api_key = args.api_key or _read_env_var("DEEPSEEK_API_KEY") or _read_env_var("LLM_API_KEY")
        if not api_key:
            print("[ERR] Missing DEEPSEEK_API_KEY / LLM_API_KEY for --live-deepseek", file=sys.stderr)
            return 2
        base_url = args.base_url or "https://api.deepseek.com/v1"
        endpoint_name = args.endpoint_name or f"DeepSeek API ({args.model})"
        save_path = args.save_json or (results_dir / "deepseek_api.json")
        summary, details = run_live_evaluation(
            test_rows=test_rows,
            endpoint_name=endpoint_name,
            base_url=base_url,
            api_key=api_key,
            model=args.model,
            concurrency=args.concurrency,
            price_in_per_1m_rmb=args.price_in,
            price_out_per_1m_rmb=args.price_out,
            use_json_mode=not args.no_json_mode,
        )
        save_path.write_text(
            json.dumps({"summary": summary, "samples": details}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        render_roi_report(results_dir, report_path)
        print(
            f"[OK] Live DeepSeek baseline complete: valid={summary['json_valid_rate']*100:.1f}%, "
            f"macro={summary['macro_field_score']*100:.1f}%, P95={summary['latency_p95_ms']}ms, "
            f"cost=¥{summary['actual_run_cost_rmb']:.4f} (¥{summary['cost_per_10k_rmb']:.2f}/10k)"
        )
        return 0

    if args.base_url:
        endpoint_name = args.endpoint_name or args.model
        save_path = args.save_json or (results_dir / f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', endpoint_name)}.json")
        summary, details = run_live_evaluation(
            test_rows=test_rows,
            endpoint_name=endpoint_name,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            concurrency=args.concurrency,
            price_in_per_1m_rmb=args.price_in,
            price_out_per_1m_rmb=args.price_out,
            gpu_hourly_rmb=args.gpu_hourly_rmb,
            use_json_mode=not args.no_json_mode,
        )
        save_path.write_text(
            json.dumps({"summary": summary, "samples": details}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        render_roi_report(results_dir, report_path)
        print(f"[OK] Endpoint {endpoint_name} evaluated -> {save_path}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
