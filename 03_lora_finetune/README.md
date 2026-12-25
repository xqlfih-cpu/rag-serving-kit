# 03_lora_finetune（W3 待开发）

规划交付件：
- `data_pipeline/`：公开脱敏结构化抽取样本合成 + Pydantic 强校验去重 + 严防泄漏切分（800/100/100）
- `configs/qwen_qlora.yaml`：LLaMA-Factory 标准 QLoRA 配置与合并导出脚本
- `eval_compare.py`：`Base 7B` vs `QLoRA 7B` vs `DeepSeek API` 四维横评（JSON 合法率、字段 F1、P95 延迟、每万次调用成本）
