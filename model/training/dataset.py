"""
HuggingFace Dataset builder for Qwen2.5 QLoRA fine-tuning.
Converts processed floor plan JSON files into tokenized training samples.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from datasets import Dataset
from transformers import PreTrainedTokenizer

from model.architecture.qwen_model import format_training_prompt


def _extract_requirements(plan: dict[str, Any]) -> dict[str, Any]:
    """
    Infer requirements from a floor plan's metadata and room list.
    Used when the original requirements weren't stored separately.
    """
    meta = plan.get("metadata", {})
    rooms = plan.get("rooms", [])

    labels = [r.get("label", "").lower() for r in rooms]
    num_bedrooms = sum(1 for l in labels if "bedroom" in l or "bed" in l)
    num_bathrooms = sum(1 for l in labels if "bath" in l or "toilet" in l or "wc" in l)
    has_garage = any("garage" in l for l in labels)
    has_balcony = any("balcony" in l or "terrace" in l for l in labels)

    return {
        "num_bedrooms": meta.get("num_bedrooms", max(num_bedrooms, 1)),
        "num_bathrooms": meta.get("num_bathrooms", max(num_bathrooms, 1)),
        "has_garage": meta.get("has_garage", has_garage),
        "has_balcony": meta.get("has_balcony", has_balcony),
        "total_area_m2": meta.get("total_area_m2", sum(r.get("area_m2", 0) for r in rooms)),
        "style": meta.get("style", random.choice(["modern", "traditional", "minimal"])),
        "floors": meta.get("floors", 1),
        "country": meta.get("country", "US"),
    }


def _is_valid_plan(plan: dict[str, Any]) -> bool:
    """Check that a plan has enough content to be a useful training example."""
    rooms = plan.get("rooms", [])
    return (
        isinstance(rooms, list)
        and len(rooms) >= 2
        and all(isinstance(r, dict) and "label" in r and "bbox" in r for r in rooms)
    )


def load_training_dataset(
    data_dir: str | Path,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 2048,
    split: str = "train",
    split_ratio: tuple[float, float, float] = (0.85, 0.10, 0.05),
    seed: int = 42,
) -> Dataset:
    """
    Load processed floor plan JSON files and return a HuggingFace Dataset
    ready for QLoRA fine-tuning with SFTTrainer.

    Args:
        data_dir:     Path to processed data directory (contains *.json files).
        tokenizer:    Qwen2.5 tokenizer (for chat template formatting).
        max_length:   Maximum token length — samples longer than this are dropped.
        split:        "train" | "val" | "test"
        split_ratio:  Fraction of data for train/val/test.
        seed:         Random seed for reproducible splits.

    Returns:
        HuggingFace Dataset with columns: input_ids, attention_mask, labels
    """
    data_dir = Path(data_dir)
    all_files = sorted(data_dir.rglob("*.json"))

    # Shuffle then split
    rng = random.Random(seed)
    rng.shuffle(all_files)
    n = len(all_files)
    train_end = int(n * split_ratio[0])
    val_end = train_end + int(n * split_ratio[1])

    if split == "train":
        files = all_files[:train_end]
    elif split == "val":
        files = all_files[train_end:val_end]
    elif split == "test":
        files = all_files[val_end:]
    else:
        raise ValueError(f"Unknown split: {split!r}")

    samples: list[dict[str, Any]] = []

    for path in files:
        try:
            with open(path) as f:
                plan = json.load(f)
        except Exception:
            continue

        if not _is_valid_plan(plan):
            continue

        requirements = _extract_requirements(plan)

        # Format as a full ChatML training string
        text = format_training_prompt(requirements, plan, tokenizer)

        # Tokenize
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors=None,
        )

        if len(encoded["input_ids"]) < 64:
            continue   # too short to be useful

        # For causal LM training, labels = input_ids (shift is handled internally)
        samples.append({
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": encoded["input_ids"].copy(),
        })

    if not samples:
        raise RuntimeError(
            f"No valid training samples found in {data_dir} for split={split!r}. "
            "Run scripts/prepare_data.py first."
        )

    return Dataset.from_list(samples)
