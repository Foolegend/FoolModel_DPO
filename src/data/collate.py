"""Shared padding collator for causal LM datasets."""

from typing import Dict, List

import torch


def pad_collate_fn(
    batch: List[Dict[str, List[int]]], pad_token_id: int
) -> Dict[str, torch.Tensor]:
    """Pad ``input_ids`` / ``labels`` examples to the longest sequence in the batch.

    Positions not covered by an example get ``attention_mask=0`` and ``labels=-100``.
    """
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        input_ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(x["labels"], dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
