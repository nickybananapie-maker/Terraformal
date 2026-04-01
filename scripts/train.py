#!/usr/bin/env python3
"""
Training entry point.

Usage (local):
    python scripts/train.py --config config/model_config.yaml --data data/processed

Usage (cloud GPU, e.g. RunPod / AWS via torchrun):
    torchrun --nproc_per_node=4 scripts/train.py --config config/model_config.yaml \
             --data data/processed --devices 4 --strategy ddp
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
    RichProgressBar,
)
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
from torch.utils.data import DataLoader

from data.datasets.blueprint_dataset import BlueprintDataset
from model.training.trainer import LayoutTrainerModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Terraformal Layout Transformer")
    parser.add_argument("--config", default="config/model_config.yaml", help="Path to YAML config")
    parser.add_argument("--data", default="data/processed", help="Path to processed data directory")
    parser.add_argument("--checkpoint", default=None, help="Resume from checkpoint path")
    parser.add_argument("--devices", type=int, default=1, help="Number of GPUs")
    parser.add_argument("--strategy", default="auto", help="DDP strategy: auto | ddp | deepspeed")
    parser.add_argument("--precision", default="16-mixed", help="Precision: 32 | 16-mixed | bf16-mixed")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max training steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--run-name", default="terraformal-run", help="WandB/TB run name")
    parser.add_argument("--no-wandb", action="store_true", help="Disable WandB logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config) as f:
        config: dict = yaml.safe_load(f)

    t_cfg = config.setdefault("training", {})
    if args.max_steps:
        t_cfg["max_steps"] = args.max_steps
    if args.batch_size:
        t_cfg["batch_size"] = args.batch_size

    max_seq_len = config.get("model", {}).get("max_seq_len", 512)
    batch_size = t_cfg.get("batch_size", 32)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_ds = BlueprintDataset(args.data, max_seq_len=max_seq_len, split="train")
    val_ds   = BlueprintDataset(args.data, max_seq_len=max_seq_len, split="val")

    num_workers = min(8, os.cpu_count() or 4)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = LayoutTrainerModule(config)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    checkpoint_dir = t_cfg.get("checkpoint_dir", "checkpoints/")
    callbacks = [
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="{epoch}-{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(monitor="val/loss", patience=10, mode="min"),
        RichProgressBar(),
    ]

    # ── Loggers ───────────────────────────────────────────────────────────────
    loggers = [TensorBoardLogger(t_cfg.get("log_dir", "logs/"), name=args.run_name)]
    if not args.no_wandb and os.getenv("WANDB_API_KEY"):
        loggers.append(WandbLogger(
            project=os.getenv("WANDB_PROJECT", "terraformal"),
            name=args.run_name,
        ))

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = pl.Trainer(
        max_steps=t_cfg.get("max_steps", 100_000),
        devices=args.devices,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        strategy=args.strategy,
        precision=args.precision,
        gradient_clip_val=t_cfg.get("gradient_clip", 1.0),
        accumulate_grad_batches=t_cfg.get("gradient_accumulation_steps", 4),
        val_check_interval=t_cfg.get("eval_every_n_steps", 500),
        log_every_n_steps=50,
        callbacks=callbacks,
        logger=loggers,
    )

    trainer.fit(model, train_loader, val_loader, ckpt_path=args.checkpoint)
    print(f"Training complete. Best checkpoint: {callbacks[0].best_model_path}")


if __name__ == "__main__":
    main()
