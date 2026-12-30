"""Causal LM trainer shared by the pretraining and SFT stages."""

from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from src.data.collate import pad_collate_fn
from src.trainer.loop import run_train_loop


class LMTrainer:
    """Standard next-token cross-entropy trainer.

    Both ``PretrainDataset`` (labels == input_ids) and ``SFTDataset``
    (prompt tokens masked with -100) produce ``input_ids`` / ``labels`` items,
    so a single trainer covers the pretrain and SFT stages.
    """

    def __init__(self, model, tokenizer, args, train_dataset, eval_dataset=None):
        self.model = model
        self.tokenizer = tokenizer
        self.args = args
        self.device = next(model.parameters()).device

        pad_id = tokenizer.pad_token_id
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=args.per_device_train_batch_size,
            shuffle=True,
            collate_fn=lambda b: pad_collate_fn(b, pad_id),
        )
        self.eval_loader = None
        if eval_dataset is not None:
            self.eval_loader = DataLoader(
                eval_dataset,
                batch_size=args.per_device_eval_batch_size,
                shuffle=False,
                collate_fn=lambda b: pad_collate_fn(b, pad_id),
            )

        self.amp_enabled = args.bf16 or args.fp16
        self.amp_dtype = torch.bfloat16 if args.bf16 else torch.float16

    def _compute_batch_loss(self, batch):
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                use_cache=False,
            )
            loss = outputs.loss
        return loss, {"loss": loss.detach().item()}

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        total = 0.0
        n_batches = 0
        for batch in self.eval_loader:
            _, stats = self._compute_batch_loss(batch)
            total += stats["loss"]
            n_batches += 1
        self.model.train()
        return {"loss": total / max(1, n_batches)}

    def _save(self, output_dir: str) -> None:
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    def train(self) -> None:
        run_train_loop(
            self.model,
            self.args,
            self.train_loader,
            compute_loss=self._compute_batch_loss,
            evaluate=self.evaluate if self.eval_loader is not None else None,
            save=self._save,
        )
