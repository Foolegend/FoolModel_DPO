"""Dataset and collator for DPO training."""

import json
from typing import Dict, List

import torch
from torch.utils.data import Dataset

from src.data.collate import pad_collate_fn


class DPODataset(Dataset):
    """Reads a JSONL file where each line contains ``prompt``, ``chosen``, ``rejected``."""

    def __init__(
        self,
        path: str,
        tokenizer,
        max_length: int = 1024,
        max_prompt_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.examples = self._load(path)

    @staticmethod
    def _load(path: str) -> List[Dict[str, str]]:
        examples = []
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                missing = {"prompt", "chosen", "rejected"} - item.keys()
                if missing:
                    raise ValueError(f"{path}:{lineno} missing keys: {sorted(missing)}")
                examples.append(item)
        if not examples:
            raise ValueError(f"no examples found in {path}")
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def _encode(self, prompt: str, response: str) -> Dict[str, List[int]]:
        prompt_ids = self.tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_prompt_length,
        )["input_ids"]
        response_ids = self.tokenizer(
            response, add_special_tokens=False
        )["input_ids"]
        if not response_ids or response_ids[-1] != self.tokenizer.eos_token_id:
            response_ids = response_ids + [self.tokenizer.eos_token_id]
        max_response = self.max_length - len(prompt_ids)
        response_ids = response_ids[:max_response]

        input_ids = prompt_ids + response_ids
        # Loss is computed only on response tokens.
        labels = [-100] * len(prompt_ids) + response_ids
        return {"input_ids": input_ids, "labels": labels}

    def __getitem__(self, idx: int) -> Dict[str, Dict[str, List[int]]]:
        ex = self.examples[idx]
        return {
            "chosen": self._encode(ex["prompt"], ex["chosen"]),
            "rejected": self._encode(ex["prompt"], ex["rejected"]),
        }


def collate_fn(batch, pad_token_id: int) -> Dict[str, torch.Tensor]:
    """Flatten pairs interleaved: [chosen_0, rejected_0, chosen_1, rejected_1, ...].

    The trainer relies on this layout (even indices = chosen, odd = rejected).
    """
    flat = []
    for item in batch:
        flat.append(item["chosen"])
        flat.append(item["rejected"])
    return pad_collate_fn(flat, pad_token_id)
