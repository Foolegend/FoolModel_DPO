"""Stage 2: supervised fine-tuning (SFT) on prompt/response pairs.

Usage:
    python -m src.scripts.sft --model_name_or_path outputs/pretrain \
        --train_file data/sample_sft.jsonl \
        --output_dir outputs/sft --learning_rate 1e-5 --bf16
"""

import argparse

from transformers import AutoModelForCausalLM

from src.data.sft_dataset import SFTDataset
from src.scripts.common import (
    add_lora_args,
    add_training_args,
    apply_lora,
    get_torch_dtype,
    load_tokenizer,
    save_training_args,
    set_seed,
)
from src.trainer.lm_trainer import LMTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Supervised fine-tune a causal LM.")
    p.add_argument("--model_name_or_path", required=True)
    p.add_argument("--train_file", default="data/sample_sft.jsonl")
    p.add_argument("--eval_file", default=None)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--max_prompt_length", type=int, default=512)
    p.add_argument(
        "--use_chat_template",
        action="store_true",
        help="format prompts with the tokenizer's chat template (for instruct models)",
    )
    add_training_args(p, default_lr=1e-5)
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

    train_dataset = SFTDataset(
        args.train_file,
        tokenizer,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        use_chat_template=args.use_chat_template,
    )
    eval_dataset = None
    if args.eval_file:
        eval_dataset = SFTDataset(
            args.eval_file,
            tokenizer,
            max_length=args.max_length,
            max_prompt_length=args.max_prompt_length,
            use_chat_template=args.use_chat_template,
        )

    trainer = LMTrainer(model, tokenizer, args, train_dataset, eval_dataset)
    trainer.train()


if __name__ == "__main__":
    main()
