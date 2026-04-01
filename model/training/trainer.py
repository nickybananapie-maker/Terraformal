"""
PyTorch Lightning training module for the LayoutTransformer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from model.architecture.layout_transformer import LayoutTransformer, build_model_from_config


class LayoutTrainerModule(pl.LightningModule):
    """
    Lightning wrapper around LayoutTransformer.
    Handles training, validation, optimiser, and LR scheduling.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.save_hyperparameters(config)
        self.model = build_model_from_config(config)
        self.cfg = config

    def forward(self, input_ids: torch.Tensor, padding_mask: torch.Tensor | None = None):
        return self.model(input_ids, padding_mask)

    def _step(self, batch: dict[str, torch.Tensor], stage: str) -> torch.Tensor:
        input_ids = batch["input_ids"]        # (B, seq-1, TOKEN_DIM)
        target_ids = batch["target_ids"]      # (B, seq-1, TOKEN_DIM)
        mask = batch["mask"]                  # (B, seq-1)

        # Build padding mask: True = PAD position (type == 0)
        padding_mask = ~mask   # True means "ignore this position"

        logits = self.model(input_ids, padding_mask)
        loss = self.model.compute_loss(logits, target_ids, mask)
        self.log(f"{stage}/loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self):
        t_cfg = self.cfg.get("training", {})
        lr = t_cfg.get("learning_rate", 3e-4)
        wd = t_cfg.get("weight_decay", 0.01)
        warmup = t_cfg.get("warmup_steps", 1000)
        max_steps = t_cfg.get("max_steps", 100_000)

        optimiser = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=wd,
            betas=(0.9, 0.95),
        )

        warmup_scheduler = LinearLR(optimiser, start_factor=0.01, end_factor=1.0, total_iters=warmup)
        cosine_scheduler = CosineAnnealingLR(optimiser, T_max=max_steps - warmup, eta_min=lr * 0.1)
        scheduler = SequentialLR(optimiser, [warmup_scheduler, cosine_scheduler], milestones=[warmup])

        return {
            "optimizer": optimiser,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
