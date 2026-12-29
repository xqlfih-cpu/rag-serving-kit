# 03_lora_finetune（W3 领域微调与三方 ROI 评测底座）

面向**私有化部署与高稳定结构化抽取**场景（中国公开劳动合同条款风控审查，零企业专有数据），提供从**数据合成 → Pydantic 强校验去重 → 零泄漏 800/100/100 切分 → LLaMA-Factory QLoRA 训练导出 → Base 7B / QLoRA 7B / DeepSeek API 四维横评**的完整工程闭环。

## 目录结构

```text
03_lora_finetune/
├── schema.py                      # Pydantic v2 强类型 Schema + 跨字段一致性校验 + JSON 围栏提取器
├── data_pipeline/
│   ├── synthesize.py              # 8 大公开劳动法场景合成器（>=1000 唯一强校验样本，含合规/违规边界）
│   └── split_data.py              # 分层防泄漏 800/100/100 切分器 + LLaMA-Factory dataset_info.json 导出
├── configs/
│   ├── qwen_qlora.yaml            # AutoDL 单卡 RTX 4090 (24GB) Qwen2.5-7B-Instruct NF4 QLoRA 配置
│   ├── qwen_3b_qlora_8gb.yaml     # 本机 8GB 显存（RTX 5070/4060）Qwen2.5-3B-Instruct 轻量验证配置
│   ├── merge_lora.yaml            # LoRA 权重合并导出 BF16 配置（供 vLLM 推理）
│   └── run_autodl_4090.sh         # AutoDL 4090 一键执行：切分 → 训练 → 合并 → vLLM 评测 → 出报告
├── eval_compare.py                # 四维横评引擎（JSON 合法率 / 综合字段分 / P95 延迟 / 每万次成本）
└── finetune_roi_report.md         # 实测横评与微调 ROI 边界报告（仅写实弹数据，绝不造假）
```

## 快速启动（无 GPU 本地即可跑通全部管线 + 云端基线）

```powershell
# 1. 合成 1,000 条唯一且通过 Pydantic 强校验的公开条款抽取样本
python 03_lora_finetune/data_pipeline/synthesize.py --count 1000

# 2. 零泄漏分层切分（800 train / 100 val / 100 test）并生成 LLaMA-Factory dataset_info.json
python 03_lora_finetune/data_pipeline/split_data.py

# 3. 离线确定性冒烟测试（0 费用，用于 CI/CD）
python 03_lora_finetune/eval_compare.py --offline

# 4. 在 100 题测试集上实弹运行 DeepSeek API 旗舰基线（国内直连，总费约 ¥0.05–¥0.12）
python 03_lora_finetune/eval_compare.py --live-deepseek --model deepseek-chat

# 5. 运行全量单元测试（覆盖 Schema、防泄漏切分、指标计算与报告渲染）
pytest tests/test_lora_finetune.py -v
```

## AutoDL 单卡 RTX 4090 一键实跑（约 20 分钟 / ~¥5–10 GPU 成本）

在租好的 RTX 4090 实例（预装 `llamafactory` + `vllm`）中拉取本仓库后，执行一条命令即可完成训练、权重合并、`Base 7B` vs `QLoRA 7B` 对比评测并自动更新 `finetune_roi_report.md`：

```bash
bash 03_lora_finetune/configs/run_autodl_4090.sh
```
