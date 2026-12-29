from __future__ import annotations

import json
import re
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError, model_validator

ClauseCategory = Literal[
    "试用期",
    "书面合同与双倍工资",
    "解除与经济补偿",
    "工时与加班费",
    "年休假与医疗期",
    "社保与入职合规",
    "竞业限制与服务期",
    "劳动争议与仲裁",
]

RiskLevel = Literal["HIGH", "MEDIUM", "LOW", "COMPLIANT"]

VALID_CATEGORIES: tuple[str, ...] = (
    "试用期",
    "书面合同与双倍工资",
    "解除与经济补偿",
    "工时与加班费",
    "年休假与医疗期",
    "社保与入职合规",
    "竞业限制与服务期",
    "劳动争议与仲裁",
)

SYSTEM_PROMPT = (
    "你是严谨的中国劳动法合规审查助手。请阅读给定的劳动合同条款或 HR 约定文本，"
    "严格按以下 JSON Schema 输出唯一一个合法 JSON 对象，禁止输出任何 Markdown 代码块以外的解释文字：\n"
    "{\n"
    '  "category": "八选一：试用期 | 书面合同与双倍工资 | 解除与经济补偿 | 工时与加班费 | 年休假与医疗期 | 社保与入职合规 | 竞业限制与服务期 | 劳动争议与仲裁",\n'
    '  "risk_level": "四选一：HIGH | MEDIUM | LOW | COMPLIANT",\n'
    '  "is_compliant": true 或 false,\n'
    '  "statutory_limit": "法定上限或底线标准（含核心数字/比例，如 不得超过2个月 / 300%工资且不可调休 / 80%且不低于最低工资）",\n'
    '  "contract_value": "条款中实际约定的数值或做法",\n'
    '  "legal_basis": "对应公开法律依据名称或条款（如 劳动合同法第十九条 / 劳动法第四十四条）",\n'
    '  "remediation_action": "具体整改建议；若合规填 无需整改",\n'
    '  "confidence": 0.0 到 1.0 之间的浮点数\n'
    "}\n"
    "一致性约束：当 is_compliant 为 true 时，risk_level 必须为 COMPLIANT；当 is_compliant 为 false 时，risk_level 不可为 COMPLIANT。"
)


class ClauseExtraction(BaseModel):
    category: ClauseCategory
    risk_level: RiskLevel
    is_compliant: bool
    statutory_limit: str = Field(..., min_length=1, max_length=240)
    contract_value: str = Field(..., min_length=1, max_length=240)
    legal_basis: str = Field(..., min_length=2, max_length=240)
    remediation_action: str = Field(..., min_length=2, max_length=360)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_compliance_consistency(self) -> "ClauseExtraction":
        if self.is_compliant and self.risk_level != "COMPLIANT":
            raise ValueError("is_compliant=True 时 risk_level 必须为 COMPLIANT")
        if not self.is_compliant and self.risk_level == "COMPLIANT":
            raise ValueError("is_compliant=False 时 risk_level 不能为 COMPLIANT")
        return self


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_text(raw_text: str) -> str:
    """Strip markdown fences or surrounding prose to locate the outermost JSON object."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text


def parse_and_validate(raw_text: str) -> Tuple[Optional[ClauseExtraction], Optional[str]]:
    """
    Parse raw LLM text and validate against ClauseExtraction.
    Returns (parsed_model, error_code) where error_code is None on success,
    or one of: 'empty_output', 'json_syntax_error', 'consistency_error', 'schema_validation_error'.
    """
    cleaned = extract_json_text(raw_text)
    if not cleaned:
        return None, "empty_output"
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return None, "json_syntax_error"
    if not isinstance(obj, dict):
        return None, "schema_validation_error"
    try:
        model = ClauseExtraction.model_validate(obj)
        return model, None
    except ValidationError as exc:
        msg = str(exc)
        if "is_compliant=" in msg:
            return None, "consistency_error"
        return None, "schema_validation_error"
