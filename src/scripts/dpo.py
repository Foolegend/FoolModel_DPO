"""Stage 3: direct preference optimization (DPO) on preference pairs.

Usage:
    python -m src.scripts.dpo --model_name_or_path outputs/sft \
        --train_file data/sample_dpo.jsonl \
        --output_dir outputs/dpo --use_lora
"""

import argparse

from transformers import AutoModelForCausalLM

from src.data.dataset import DPODataset
from src.scripts.common import (
    add_lora_args,
    add_training_args,
    apply_lora,
    get_torch_dtype,
    load_tokenizer,
    save_training_args,
    set_seed,
)
from src.trainer.dpo_trainer import DPOTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a language model with DPO.")
    p.add_argument("--model_name_or_path", required=True, help="HF model id or local path")
    p.add_argument("--train_file", default="data/sample_dpo.jsonl")
    p.add_argument("--eval_file", default=None)
    p.add_argument("--beta", type=float, default=0.1, help="DPO temperature / KL strength")
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--max_prompt_length", type=int, default=512)
    add_training_args(p, default_lr=5e-7)
    add_lora_args(p)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    save_training_args(args)

    tokenizer = load_tokenizer(args.model_name_or_path, args.trust_remote_code)
    dtype = get_torch_dtype(args)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    )
    model.to(args.device)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model = apply_lora(model, args)

    train_dataset = DPODataset(
        args.train_file, tokenizer, args.max_length, args.max_prompt_length
    )
    eval_dataset = None
    if args.eval_file:
        eval_dataset = DPODataset(
            args.eval_file, tokenizer, args.max_length, args.max_prompt_length
        )

    trainer = DPOTrainer(model, tokenizer, args, train_dataset, eval_dataset)
    trainer.train()


if __name__ == "__main__":
    main()
