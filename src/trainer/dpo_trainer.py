"""Minimal DPO trainer built on plain PyTorch (supports LoRA models via peft)."""

import copy
from typing import Dict

import torch
from torch.utils.data import DataLoader

from src.data.dataset import collate_fn
from src.losses.dpo import dpo_loss, sequence_logps
from src.trainer.loop import run_train_loop


class DPOTrainer:
    def __init__(self, model, tokenizer, args, train_dataset, eval_dataset=None):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args
        self.use_lora = args.use_lora
        self.device = next(model.parameters()).device

        if self.use_lora:
            # With LoRA the frozen base weights act as the reference model;
            # reference log-probs are computed with the adapter disabled.
            self.ref_model = None
        else:
            self.ref_model = copy.deepcopy(model)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        pad_id = tokenizer.pad_token_id
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=args.per_device_train_batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_fn(b, pad_id),
        )
        self.eval_loader = None
        if eval_dataset is not None:
            self.eval_loader = DataLoader(
                eval_dataset,
                batch_size=args.per_device_eval_batch_size,
                shuffle=False,
                collate_fn=lambda b: collate_fn(b, pad_id),
            )

        self.amp_enabled = args.bf16 or args.fp16
        self.amp_dtype = torch.bfloat16 if args.bf16 else torch.float16

    # ------------------------------------------------------------------ #
    # Forward helpers
    # ------------------------------------------------------------------ #
    def _logps(self, batch: Dict[str, torch.Tensor], reference: bool = False) -> torch.Tensor:
        if reference:
            if self.use_lora:
                was_training = self.model.training
                self.model.eval()
                with torch.no_grad(), self.model.disable_adapter():
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        use_cache=False,
                    )
                if was_training:
                    self.model.train()
            else:
                with torch.no_grad():
                    outputs = self.ref_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        use_cache=False,
                    )
        else:
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            )
        return sequence_logps(outputs.logits, batch["labels"])

    def _compute_batch_loss(self, batch: Dict[str, torch.Tensor]):
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            policy_logps = self._logps(batch, reference=False)
            ref_logps = self._logps(batch, reference=True)

            losses, chosen_rewards, rejected_rewards = dpo_loss(
                policy_logps[0::2],
                policy_logps[1::2],
                ref_logps[0::2],
                ref_logps[1::2],
                beta=self.args.beta,
            )
            loss = losses.mean()

        stats = {
            "loss": loss.detach().item(),
            "reward_margin": (chosen_rewards - rejected_rewards).mean().item(),
            "accuracy": (chosen_rewards > rejected_rewards).float().mean().item(),
        }
        return loss, stats

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        totals = {"loss": 0.0, "reward_margin": 0.0, "accuracy": 0.0}
        n_batches = 0
        for batch in self.eval_loader:
            _, stats = self._compute_batch_loss(batch)
            for k in totals:
                totals[k] += stats[k]
            n_batches += 1
        self.model.train()
        n_batches = max(1, n_batches)
        return {k: v / n_batches for k, v in totals.items()}

    # ------------------------------------------------------------------ #
    # Checkpointing
    # ------------------------------------------------------------------ #
    def _save(self, output_dir: str) -> None:
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    def train(self) -> None:
        run_train_loop(
            self.model,
            self.args,
            self.train_loader,
            compute_loss=self._compute_batch_loss,
            evaluate=self.evaluate if self.eval_loader is not None else None,
            save=self._save,
        )
