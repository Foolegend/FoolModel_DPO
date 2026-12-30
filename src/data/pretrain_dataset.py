"""Dataset for (continued) pretraining: raw text -> causal LM blocks."""

import json
from typing import Dict, List

import torch
from torch.utils.data import Dataset


class PretrainDataset(Dataset):
    """Builds fixed-size ``block_size`` blocks from a plain-text corpus.

    Input files can be:
      - ``.jsonl``: each line ``{"text": "..."}``
      - ``.txt`` / anything else: each non-empty line is treated as one document

    Multiple files may be given comma-separated in ``path``.
    """

    def __init__(self, path: str, tokenizer, block_size: int = 1024, drop_last: bool = True):
        self.block_size = block_size
        self.examples = self._build(path, tokenizer, block_size, drop_last)

    @staticmethod
    def _read_documents(path: str) -> List[str]:
        docs = []
        for single_path in [p.strip() for p in path.split(",") if p.strip()]:
            with open(single_path, "r", encoding="utf-8") as f:
                if single_path.endswith(".jsonl"):
                    for lineno, line in enumerate(f, start=1):
                        line = line.strip()
                        if not line:
                            continue
                        item = json.loads(line)
                        if "text" not in item:
                            raise ValueError(f"{single_path}:{lineno} missing key 'text'")
                        docs.append(item["text"])
                else:
                    docs.extend(line.strip() for line in f if line.strip())
        if not docs:
            raise ValueError(f"no documents found in {path}")
        return docs

    @staticmethod
    def _build(path: str, tokenizer, block_size: int, drop_last: bool) -> List[Dict[str, List[int]]]:
        docs = PretrainDataset._read_documents(path)
        eos = tokenizer.eos_token_id
        token_ids: List[int] = []
        for doc in docs:
            token_ids.extend(tokenizer(doc, add_special_tokens=False)["input_ids"])
            if eos is not None:
                token_ids.append(eos)

        examples = []
        for start in range(0, len(token_ids), block_size):
            chunk = token_ids[start:start + block_size]
            if drop_last and len(chunk) < block_size:
                break
            examples.append({"input_ids": chunk, "labels": list(chunk)})
        if not examples:
            raise ValueError(
                f"corpus too small for block_size={block_size}; "
                "lower --block_size or pass drop_last=false"
            )
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.examples[idx]
