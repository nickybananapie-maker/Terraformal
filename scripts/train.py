#!/usr/bin/env python3
"""
QLoRA fine-tuning script for Terraformal (Qwen2.5-7B-Instruct).

Recommended AWS instance:  g4dn.xlarge  (T4 16GB, ~$0.16/hr spot)
Estimated training time:   10-20 hours for 35K HouseExpo samples
Estimated cost:            $1.60 - $3.20 on spot pricing

Usage:
    # Basic (downloads base model from HuggingFace, trains on your data)
    python scripts/train.py --data data/processed

    # With all options
    python scripts/train.py \
        --data data/processed \
        --base-model Qwen/Qwen2.5-7B-Instruct \
        --output checkpoints/qwen-lora \
        --epochs 3 \
        --batch-size 4 \
        --lora-r 16 \
        --run-name terraformal-v1

    # Resume from checkpoint
    python scripts/train.py --data data/processed --resume checkpoints/qwen-lora/checkpoint-500
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from transformers import TrainingArguments, DataCollatorForSeq2Seq
from trl import SFTTrainer
import wandb

from model.architecture.qwen_model import (
    BASE_MODEL_ID,
    load_for_training,
)
from model.training.dataset import load_training_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune Qwen2.5-7B for floor plan generation")
    p.add_argument("--data",        default="data/processed",              help="Processed data directory")
    p.add_argument("--base-model",  default=BASE_MODEL_ID,                 help="HuggingFace model ID")
    p.add_argument("--output",      default="checkpoints/qwen-lora",       help="Output checkpoint directory")
    p.add_argument("--resume",      default=None,                          help="Resume from checkpoint path")
    p.add_argument("--epochs",      type=int,   default=3,                 help="Training epochs")
    p.add_argument("--batch-size",  type=int,   default=4,                 help="Per-device batch size")
    p.add_argument("--grad-accum",  type=int,   default=4,                 help="Gradient accumulation steps")
    p.add_argument("--lr",          type=float, default=2e-4,              help="Learning rate")
    p.add_argument("--max-length",  type=int,   default=2048,              help="Max token sequence length")
    p.add_argument("--lora-r",      type=int,   default=16,                help="LoRA rank (8=fast, 32=best quality)")
    p.add_argument("--lora-alpha",  type=int,   default=32,                help="LoRA alpha (usually 2x rank)")
    p.add_argument("--run-name",    default="terraformal-qwen",            help="WandB run name")
    p.add_argument("--no-wandb",    action="store_true",                   help="Disable WandB logging")
    p.add_argument("--warmup-ratio",type=float, default=0.05,              help="Warmup ratio")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("Terraformal — Qwen2.5-7B QLoRA Fine-tuning")
    print("=" * 60)
    print(f"Base model : {args.base_model}")
    print(f"Data       : {args.data}")
    print(f"Output     : {args.output}")
    print(f"Epochs     : {args.epochs}")
    print(f"Batch size : {args.batch_size} × {args.grad_accum} grad accum = "
          f"{args.batch_size * args.grad_accum} effective")
    print(f"LoRA rank  : r={args.lora_r}, alpha={args.lora_alpha}")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device     : {gpu_name}")
    print("=" * 60)

    # ── WandB ────────────────────────────────────────────────────────────────
    if not args.no_wandb and os.getenv("WANDB_API_KEY"):
        wandb.init(
            project=os.getenv("WANDB_PROJECT", "terraformal"),
            name=args.run_name,
            config=vars(args),
        )

    # ── Load model + tokenizer ───────────────────────────────────────────────
    print("\nLoading model (downloading ~15GB on first run)...")
    model, tokenizer = load_for_training(
        model_id=args.base_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )

    # ── Load datasets ────────────────────────────────────────────────────────
    print("\nLoading training data...")
    train_ds = load_training_dataset(args.data, tokenizer, args.max_length, split="train")
    val_ds   = load_training_dataset(args.data, tokenizer, args.max_length, split="val")
    print(f"Train: {len(train_ds):,} samples | Val: {len(val_ds):,} samples")

    # ── Training arguments ───────────────────────────────────────────────────
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported() and torch.cuda.is_available(),
        logging_steps=25,
        eval_steps=200,
        save_steps=200,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=3,
        report_to="wandb" if (not args.no_wandb and os.getenv("WANDB_API_KEY")) else "none",
        run_name=args.run_name,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        gradient_checkpointing=True,      # saves ~40% VRAM
        optim="paged_adamw_8bit",         # 8-bit Adam, saves more VRAM
        max_grad_norm=1.0,
    )

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer,
            model=model,
            padding=True,
            pad_to_multiple_of=8,
        ),
        max_seq_length=args.max_length,
        dataset_text_field=None,   # we pre-tokenized
        packing=False,
    )

    # ── Train ────────────────────────────────────────────────────────────────
    print("\nStarting training...")
    trainer.train(resume_from_checkpoint=args.resume)

    # ── Save ─────────────────────────────────────────────────────────────────
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"\nTraining complete. Model saved to: {final_dir}")
    print("\nTo serve the model:")
    print(f"  MODEL_CHECKPOINT_PATH={final_dir} uvicorn api.main:app")

    if not args.no_wandb and os.getenv("WANDB_API_KEY"):
        wandb.finish()


if __name__ == "__main__":
    main()
