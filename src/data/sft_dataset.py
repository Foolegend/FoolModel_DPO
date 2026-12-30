"""Dataset for supervised fine-tuning (SFT): prompt -> response pairs."""

import json
from typing import Dict, List

from torch.utils.data import Dataset


class SFTDataset(Dataset):
    """Reads a JSONL file where each line contains ``prompt`` and ``response``.

    Loss is computed only on response tokens (prompt tokens are masked with -100).
    When ``use_chat_template`` is set and the tokenizer defines a chat template,
    the prompt is formatted as a user message with a generation prompt.
    """

    def __init__(
        self,
        path: str,
        tokenizer,
        max_length: int = 1024,
        max_prompt_length: int = 512,
        use_chat_template: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.use_chat_template = use_chat_template and bool(getattr(tokenizer, "chat_template", None))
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
                missing = {"prompt", "response"} - item.keys()
                if missing:
                    raise ValueError(f"{path}:{lineno} missing keys: {sorted(missing)}")
                examples.append(item)
        if not examples:
            raise ValueError(f"no examples found in {path}")
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        ex = self.examples[idx]

        if self.use_chat_template:
            prompt_text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": ex["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = ex["prompt"]

        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_prompt_length,
        )["input_ids"]
        response_ids = self.tokenizer(
            ex["response"], add_special_tokens=False
        )["input_ids"]
        if not response_ids or response_ids[-1] != self.tokenizer.eos_token_id:
            response_ids = response_ids + [self.tokenizer.eos_token_id]
        max_response = self.max_length - len(prompt_ids)
        response_ids = response_ids[:max_response]

        return {
            "input_ids": prompt_ids + response_ids,
            "labels": [-100] * len(prompt_ids) + response_ids,
        }
