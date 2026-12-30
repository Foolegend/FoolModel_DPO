"""Shared training loop used by the pretrain/SFT trainer and the DPO trainer."""

import json
import math

import torch
from transformers import get_cosine_schedule_with_warmup


def run_train_loop(model, args, train_loader, compute_loss, evaluate=None, save=None):
    """Run a standard gradient-accumulation training loop.

    Args:
        model: model whose trainable parameters are optimized.
        args: namespace with the training hyperparameters (see ``scripts/common.py``).
        train_loader: DataLoader yielding batches accepted by ``compute_loss``.
        compute_loss: callable(batch) -> (loss tensor, stats dict).
        evaluate: optional callable() -> metrics dict.
        save: callable(output_dir) used for checkpoints and the final model.
    """
    device = next(model.parameters()).device
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    )

    grad_accum = args.gradient_accumulation_steps
    total_steps = max(
        1, math.ceil(len(train_loader) * args.num_train_epochs / grad_accum)
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler(
        device.type, enabled=args.fp16 and device.type == "cuda"
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    step = 0
    pending = 0
    running = {}
    running_count = 0
    log_path = f"{args.output_dir}/train_log.jsonl"

    def optimizer_step() -> bool:
        """Apply accumulated gradients. Returns True when training is done."""
        nonlocal step, running, running_count
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        step += 1
        if step % max(1, args.logging_steps) == 0:
            avg = {k: v / max(1, running_count) for k, v in running.items()}
            lr = scheduler.get_last_lr()[0]
            print(
                f"[step {step}/{total_steps}] "
                + " ".join(f"{k}={v:.4f}" for k, v in avg.items())
                + f" lr={lr:.2e}",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "lr": lr, **avg}) + "\n")
            running = {k: 0.0 for k in running}
            running_count = 0

        if evaluate is not None and args.eval_steps > 0 and step % args.eval_steps == 0:
            metrics = evaluate()
            print(
                f"[eval step {step}] "
                + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()),
                flush=True,
            )

        if save is not None and args.save_steps > 0 and step % args.save_steps == 0:
            ckpt_dir = f"{args.output_dir}/checkpoint-{step}"
            save(ckpt_dir)
            print(f"saved checkpoint to {ckpt_dir}", flush=True)

        return step >= total_steps

    def finish() -> None:
        if save is not None:
            save(args.output_dir)
        print(f"training finished, saved to {args.output_dir}", flush=True)

    for _ in range(math.ceil(args.num_train_epochs)):
        for batch in train_loader:
            loss, stats = compute_loss(batch)
            scaler.scale(loss / grad_accum).backward()
            pending += 1

            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
            running_count += 1

            if pending >= grad_accum:
                pending = 0
                if optimizer_step():
                    finish()
                    return

        # Flush gradients left over at the end of an epoch.
        if pending > 0:
            pending = 0
            if optimizer_step():
                finish()
                return

    finish()
