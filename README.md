# FoolModel_DPO

一个最小化、可读性强的完整 LLM 训练流水线，基于 PyTorch + HuggingFace Transformers 实现：

```
预训练 (Pretrain) → 监督微调 (SFT) → 偏好对齐 (DPO)
```

支持从零预训练或续训、SFT / DPO 全参数微调，以及 SFT / DPO 的 LoRA 微调。

## 项目结构

```
src/
  data/
    collate.py           # 通用 padding collate
    pretrain_dataset.py  # 原始文本 -> 定长 block（预训练）
    sft_dataset.py       # prompt/response，prompt 部分 label 置 -100（SFT）
    dataset.py           # prompt/chosen/rejected 偏好对（DPO）
  losses/
    dpo.py               # sequence log-prob 与 DPO loss
  trainer/
    loop.py              # 通用训练循环（梯度累积、AMP、评估、保存、日志）
    lm_trainer.py        # 因果 LM 交叉熵训练器（预训练 & SFT 共用）
    dpo_trainer.py       # DPO 训练器（参考模型 / LoRA、DPO loss）
  scripts/
    common.py            # 公共参数、tokenizer、LoRA 等工具
    pretrain.py          # 阶段 1：预训练 / 续训
    sft.py               # 阶段 2：监督微调
    dpo.py               # 阶段 3：DPO 对齐
    generate.py          # 推理入口
data/
  sample_pretrain.txt    # 预训练示例语料（纯文本）
  sample_sft.jsonl       # SFT 示例数据
  sample_dpo.jsonl       # DPO 示例偏好数据
requirements.txt
```

## 安装

```bash
pip install -r requirements.txt
```

## 三个阶段与数据格式

### 1. 预训练（Pretrain）

从零预训练需要提供模型结构与 tokenizer；续训则提供已有 checkpoint。数据为纯文本（`.txt` 每行一段，或 `.jsonl` 每行 `{"text": "..."}`）。

```bash
# 从零初始化（结构来自 config，权重随机初始化）
python -m src.scripts.pretrain \
  --config_name Qwen/Qwen2.5-0.5B \
  --tokenizer_name_or_path Qwen/Qwen2.5-0.5B \
  --train_file data/sample_pretrain.txt \
  --block_size 128 \
  --output_dir outputs/pretrain \
  --learning_rate 3e-4 \
  --bf16

# 续训（在已有 checkpoint 上继续预训练）
python -m src.scripts.pretrain \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --train_file data/sample_pretrain.txt \
  --output_dir outputs/pretrain-continued \
  --learning_rate 1e-5 \
  --bf16
```

### 2. 监督微调（SFT）

数据为每行 `{"prompt": "...", "response": "..."}`，loss 只在 response 上计算。对 Instruct 模型建议加 `--use_chat_template`。

```bash
python -m src.scripts.sft \
  --model_name_or_path outputs/pretrain \
  --train_file data/sample_sft.jsonl \
  --output_dir outputs/sft \
  --learning_rate 1e-5 \
  --gradient_accumulation_steps 4 \
  --bf16

# 若想在已有 Instruct 基座上做 LoRA SFT：
python -m src.scripts.sft \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --use_chat_template --use_lora \
  --learning_rate 5e-5
```

### 3. DPO 对齐

数据为每行 `{"prompt": "...", "chosen": "...", "rejected": "..."}`，必须从 SFT 后的模型出发。loss 只在回答 token 上计算。

```bash
# LoRA 微调（推荐，参考模型由冻结的基座权重 + 禁用 adapter 提供）
python -m src.scripts.dpo \
  --model_name_or_path outputs/sft \
  --train_file data/sample_dpo.jsonl \
  --output_dir outputs/dpo-lora \
  --use_lora \
  --learning_rate 5e-5 \
  --gradient_accumulation_steps 4 \
  --bf16

# 全参数 DPO（策略模型与参考模型各一份，显存需求较高）
python -m src.scripts.dpo \
  --model_name_or_path outputs/sft \
  --train_file data/sample_dpo.jsonl \
  --output_dir outputs/dpo-full \
  --learning_rate 5e-7 \
  --gradient_accumulation_steps 8 \
  --gradient_checkpointing \
  --bf16
```

## 通用参数

| 参数 | 说明 |
| --- | --- |
| `--gradient_accumulation_steps` | 梯度累积步数 |
| `--num_train_epochs` | 训练轮数（可为小数） |
| `--warmup_ratio` | 学习率 warmup 比例 |
| `--logging_steps` / `--eval_steps` / `--save_steps` | 日志 / 评估 / 保存间隔，0 表示关闭或仅结束时保存 |
| `--eval_file` | 验证集文件，配合 `--eval_steps` 使用 |
| `--bf16` / `--fp16` | 混合精度 |
| `--gradient_checkpointing` | 梯度检查点（省显存） |
| `--use_lora` | 启用 LoRA（SFT / DPO，需要 peft） |
| `--device` | 运行设备 |

训练日志以 JSONL 形式写入 `<output_dir>/train_log.jsonl`，参数保存到 `<output_dir>/training_args.json`。

## 推理

```bash
python -m src.scripts.generate \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --adapter_path outputs/dpo-lora \
  --prompt "解释一下什么是过拟合"
```

（如果是全参数训练后的模型，省略 `--adapter_path`，直接把 `--model_name_or_path` 指向输出目录即可。）
