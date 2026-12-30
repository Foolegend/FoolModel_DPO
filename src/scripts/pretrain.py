"""Stage 1: pretraining (from scratch or continued pretraining) on raw text.

Two modes:
  - From scratch: pass ``--config_name`` (architecture, e.g. Qwen/Qwen2.5-0.5B)
    and ``--tokenizer_name_or_path``.
  - Continued pretraining: pass ``--model_name_or_path`` with an existing checkpoint.

Usage:
    python -m src.scripts.pretrain --config_name Qwen/Qwen2.5-0.5B \
        --tokenizer_name_or_path Qwen/Qwen2.5-0.5B \
        --train_file data/sample_pretrain.txt \
        --block_size 128 --output_dir outputs/pretrain --bf16
"""

import argparse

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from src.data.pretrain_dataset import PretrainDataset
from src.scripts.common import (
    add_training_args,
    get_torch_dtype,
    load_tokenizer,
    save_training_args,
    set_seed,
)
from src.trainer.lm_trainer import LMTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pretrain / continued-pretrain a causal LM.")
    p.add_argument("--model_name_or_path", default=None, help="existing checkpoint for continued pretraining")
    p.add_argument("--config_name", default=None, help="HF config for training from scratch")
    p.add_argument("--tokenizer_name_or_path", default=None)
    p.add_argument("--train_file", default="data/sample_pretrain.txt")
    p.add_argument("--eval_file", default=None)
    p.add_argument("--block_size", type=int, default=1024)
    p.add_argument("--drop_last", action="store_true", help="drop the last partial block")
    add_training_args(p, default_lr=3e-4)
    args = p.parse_args()

    if args.model_name_or_path is None and args.config_name is None:
        p.error("either --model_name_or_path or --config_name is required")
    if args.model_name_or_path is None and args.tokenizer_name_or_path is None:
        p.error("--tokenizer_name_or_path is required when training from scratch")
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    save_training_args(args)

    tokenizer_name = args.tokenizer_name_or_path or args.model_name_or_path
    tokenizer = load_tokenizer(tokenizer_name, args.trust_remote_code)
    dtype = get_torch_dtype(args)

    if args.model_name_or_path:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=args.trust_remote_code,
        )
    else:
        config = AutoConfig.from_pretrained(
            args.config_name, trust_remote_code=args.trust_remote_code
        )
        # Keep the embedding size aligned with the tokenizer.
        if config.vocab_size != len(tokenizer):
            config.vocab_size = len(tokenizer)
        model = AutoModelForCausalLM.from_config(config)

    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    model.to(device=args.device, dtype=dtype)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    train_dataset = PretrainDataset(
        args.train_file, tokenizer, block_size=args.block_size, drop_last=args.drop_last
    )
    eval_dataset = None
    if args.eval_file:
        eval_dataset = PretrainDataset(
            args.eval_file, tokenizer, block_size=args.block_size, drop_last=args.drop_last
        )

    trainer = LMTrainer(model, tokenizer, args, train_dataset, eval_dataset)
    trainer.train()


if __name__ == "__main__":
    main()
