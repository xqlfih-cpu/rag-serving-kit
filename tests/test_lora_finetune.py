from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
W3_DIR = REPO_ROOT / "03_lora_finetune"
if str(W3_DIR) not in sys.path:
    sys.path.insert(0, str(W3_DIR))

from data_pipeline.split_data import split_anti_leakage, write_splits  # noqa: E402
from data_pipeline.synthesize import build_validated_dataset  # noqa: E402
from eval_compare import (  # noqa: E402
    compute_cost_per_10k_rmb,
    render_roi_report,
    run_offline_smoke,
    score_legal_basis,
    score_single_prediction,
    score_statutory_limit,
)
from schema import ClauseExtraction, VALID_CATEGORIES, extract_json_text, parse_and_validate  # noqa: E402


def _valid_payload() -> dict:
    return {
        "category": "试用期",
        "risk_level": "HIGH",
        "is_compliant": False,
        "statutory_limit": "1年以上不满3年不得超过2个月",
        "contract_value": "2年合同约定4个月试用期",
        "legal_basis": "劳动合同法第十九条",
        "remediation_action": "将试用期缩短至2个月以内",
        "confidence": 0.96,
    }


def test_schema_valid_and_fence_extraction() -> None:
    payload = _valid_payload()
    fenced = f"这是审查结果：\n```json\n{json.dumps(payload, ensure_ascii=False)}\n```\n完毕。"
    assert extract_json_text(fenced).startswith("{")
    model, err = parse_and_validate(fenced)
    assert err is None
    assert isinstance(model, ClauseExtraction)
    assert model.category == "试用期"


def test_schema_rejects_inconsistent_compliance_and_bad_json() -> None:
    # 1. Invalid JSON
    model, err = parse_and_validate("{broken json")
    assert model is None and err == "json_syntax_error"

    # 2. Empty output
    model, err = parse_and_validate("   ")
    assert model is None and err == "empty_output"

    # 3. Cross-field inconsistency: is_compliant=True with risk_level=HIGH
    bad = _valid_payload()
    bad["is_compliant"] = True
    bad["risk_level"] = "HIGH"
    model, err = parse_and_validate(json.dumps(bad, ensure_ascii=False))
    assert model is None and err == "consistency_error"

    # 4. Out-of-enum category
    bad_cat = _valid_payload()
    bad_cat["category"] = "未知分类"
    model, err = parse_and_validate(json.dumps(bad_cat, ensure_ascii=False))
    assert model is None and err == "schema_validation_error"


def test_synthesize_and_zero_leakage_split(tmp_path: Path) -> None:
    records, stats = build_validated_dataset(seed=20261229, target_count=1000)
    assert len(records) == 1000
    assert stats["rejected_validation"] == 0
    assert set(stats["category_counts"].keys()) == set(VALID_CATEGORIES)
    assert stats["compliant_count"] > 100
    assert stats["non_compliant_count"] > 400

    train, val, test, audit = split_anti_leakage(records, 800, 100, 100, seed=20261229)
    assert len(train) == 800
    assert len(val) == 100
    assert len(test) == 100
    assert audit["hash_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert set(audit["category_distribution"]["test"].keys()) == set(VALID_CATEGORIES)

    write_splits(tmp_path, train, val, test, audit)
    info = json.loads((tmp_path / "dataset_info.json").read_text(encoding="utf-8"))
    assert "labor_clause_train" in info and "labor_clause_val" in info
    alpaca_train = json.loads((tmp_path / "labor_clause_train.json").read_text(encoding="utf-8"))
    assert len(alpaca_train) == 800
    assert {"instruction", "input", "output", "system"} <= set(alpaca_train[0].keys())


def test_scoring_cost_and_offline_smoke(tmp_path: Path) -> None:
    gold = _valid_payload()
    perfect = score_single_prediction(gold, json.dumps(gold, ensure_ascii=False))
    assert perfect["json_valid"] is True
    assert perfect["macro_field_score"] == 1.0

    broken = score_single_prediction(gold, "not json at all")
    assert broken["json_valid"] is False
    assert broken["macro_field_score"] == 0.0

    assert score_statutory_limit("法定节假日加班支付300%工资且不可调休", "按300%发加班费，不可调休替代") == 1.0
    assert score_legal_basis("劳动合同法第十九条", "依据《中华人民共和国劳动合同法》第19条") == 1.0

    api_cost = compute_cost_per_10k_rmb(
        total_samples=100,
        total_prompt_tokens=30000,
        total_completion_tokens=15000,
        mean_latency_ms=800.0,
        price_in_per_1m_rmb=2.0,
        price_out_per_1m_rmb=3.0,
    )
    assert api_cost == pytest.approx(10.5, rel=1e-3)

    gpu_cost = compute_cost_per_10k_rmb(
        total_samples=100,
        total_prompt_tokens=0,
        total_completion_tokens=0,
        mean_latency_ms=400.0,
        gpu_hourly_rmb=2.5,
        gpu_batch_concurrency=4.0,
    )
    assert gpu_cost > 0

    records, _ = build_validated_dataset(seed=7, target_count=50)
    smoke = run_offline_smoke(records[:20])
    assert smoke["sample_count"] == 20
    assert smoke["json_valid_rate"] == pytest.approx(0.8, rel=1e-3)
    assert smoke["error_breakdown"]["json_syntax_error"] == 2
    assert smoke["error_breakdown"]["consistency_error"] == 2

    # Verify report rendering handles partial results honestly
    (tmp_path / "deepseek_api.json").write_text(json.dumps({"summary": smoke}, ensure_ascii=False), encoding="utf-8")
    md = render_roi_report(tmp_path, tmp_path / "report.md")
    assert "待 AutoDL 4090 实跑" in md
    assert "Offline Deterministic Smoke" in md
