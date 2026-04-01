"""
PyTorch Dataset for floor plan training data.
Loads processed blueprint JSON files and returns padded token tensors.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from data.preprocessing.tokenizer import FloorPlanTokenizer, TOKEN_DIM


class BlueprintDataset(Dataset):
    """
    Loads pre-processed floor plan JSON files from a directory.

    Each JSON file should have the structure:
    {
        "rooms": [...],   # tokenizer-compatible room list
        "metadata": {
            "source": "...",
            "total_area_m2": 150.0,
            "country": "US",
            ...
        }
    }

    Returns:
        input_ids:  (seq_len, TOKEN_DIM) int64 tensor — context tokens
        target_ids: (seq_len, TOKEN_DIM) int64 tensor — shifted by 1 for next-token prediction
        mask:       (seq_len,) bool tensor — True for real tokens, False for padding
    """

    PAD_TOKEN = (0,) * TOKEN_DIM

    def __init__(
        self,
        data_dir: str | Path,
        max_seq_len: int = 512,
        split: str = "train",
        split_ratio: tuple[float, float, float] = (0.85, 0.10, 0.05),
    ) -> None:
        self.data_dir = Path(data_dir)
        self.max_seq_len = max_seq_len
        self.tokenizer = FloorPlanTokenizer()
        self._files = sorted(self.data_dir.glob("**/*.json"))

        # Deterministic split
        n = len(self._files)
        train_end = int(n * split_ratio[0])
        val_end = train_end + int(n * split_ratio[1])

        if split == "train":
            self._files = self._files[:train_end]
        elif split == "val":
            self._files = self._files[train_end:val_end]
        elif split == "test":
            self._files = self._files[val_end:]
        else:
            raise ValueError(f"Unknown split: {split!r}")

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        path = self._files[idx]
        with open(path) as f:
            plan = json.load(f)

        token_tuples = self.tokenizer.encode(plan)

        # Truncate or pad to max_seq_len
        token_tuples = token_tuples[: self.max_seq_len]
        real_len = len(token_tuples)
        pad_len = self.max_seq_len - real_len
        padded = token_tuples + [self.PAD_TOKEN] * pad_len

        arr = torch.tensor(padded, dtype=torch.long)   # (max_seq_len, TOKEN_DIM)
        mask = torch.zeros(self.max_seq_len, dtype=torch.bool)
        mask[:real_len] = True

        # Next-token prediction targets (shift by 1)
        input_ids = arr[:-1]    # (max_seq_len-1, TOKEN_DIM)
        target_ids = arr[1:]    # (max_seq_len-1, TOKEN_DIM)
        mask = mask[1:]

        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "mask": mask,
            "source": str(path),
        }
