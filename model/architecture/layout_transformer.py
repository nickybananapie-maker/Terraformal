"""
Terraformal Layout Transformer.

A decoder-only transformer that autoregressively generates floor plan token
sequences.  Each "token" is a fixed-width tuple of integers representing an
architectural element (room, wall, door, window, etc.) with quantised
bounding-box coordinates.

The model handles multi-field tokens by embedding each field separately and
summing the embeddings before the transformer blocks, analogous to how BERT
handles token + segment + positional embeddings.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.preprocessing.tokenizer import TOKEN_DIM, COORD_BINS, TokenType


# ──────────────────────────────────────────────────────────────────────────────
# Multi-field token embedding
# ──────────────────────────────────────────────────────────────────────────────

class TokenEmbedding(nn.Module):
    """
    Embeds a (batch, seq, TOKEN_DIM) integer tensor into
    (batch, seq, hidden_dim) floats.

    Fields:
      [0] type     → vocab = len(TokenType)  (~20)
      [1] x0       → vocab = COORD_BINS (256)
      [2] y0       → vocab = COORD_BINS
      [3] x1       → vocab = COORD_BINS
      [4] y1       → vocab = COORD_BINS
      [5] attr1    → vocab = 64
      [6] attr2    → vocab = 64
    """

    FIELD_VOCABS = [
        len(TokenType),   # type
        COORD_BINS,       # x0
        COORD_BINS,       # y0
        COORD_BINS,       # x1
        COORD_BINS,       # y1
        64,               # attr1
        64,               # attr2
    ]

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert len(self.FIELD_VOCABS) == TOKEN_DIM
        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab, hidden_dim) for vocab in self.FIELD_VOCABS
        ])
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, TOKEN_DIM) int64
        Returns:
            (batch, seq_len, hidden_dim) float
        """
        out = sum(self.embeddings[i](x[..., i]) for i in range(TOKEN_DIM))
        return self.dropout(self.norm(out))


# ──────────────────────────────────────────────────────────────────────────────
# Sinusoidal positional encoding
# ──────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, hidden_dim: int, max_len: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ──────────────────────────────────────────────────────────────────────────────
# Transformer decoder block
# ──────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-norm causal self-attention
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.attn(x, x, x, attn_mask=attn_mask,
                                key_padding_mask=key_padding_mask,
                                need_weights=False)
        x = residual + self.drop(attn_out)

        # Feed-forward
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


# ──────────────────────────────────────────────────────────────────────────────
# Output head — predicts each field independently
# ──────────────────────────────────────────────────────────────────────────────

class MultiFieldHead(nn.Module):
    """
    Projects hidden states to logits for each token field.
    Returns a list of (batch, seq, vocab_i) tensors.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim, vocab) for vocab in TokenEmbedding.FIELD_VOCABS
        ])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [head(x) for head in self.heads]


# ──────────────────────────────────────────────────────────────────────────────
# Main model
# ──────────────────────────────────────────────────────────────────────────────

class LayoutTransformer(nn.Module):
    """
    Decoder-only transformer for autoregressive floor plan generation.

    Input:  (batch, seq_len, TOKEN_DIM) int64 padded token sequences
    Output: list of TOKEN_DIM tensors, each (batch, seq_len, vocab_i) — logits

    Training objective: cross-entropy over every field of every next token.
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        ff_dim: int = 2048,
        max_seq_len: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len

        self.embedding = TokenEmbedding(hidden_dim, dropout)
        self.pos_enc = PositionalEncoding(hidden_dim, max_seq_len, dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = MultiFieldHead(hidden_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.trunc_normal_(module.weight, std=0.02)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular mask to prevent attending to future tokens."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        return mask  # True = masked (ignored)

    def forward(
        self,
        input_ids: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        """
        Args:
            input_ids:    (batch, seq_len, TOKEN_DIM) int64
            padding_mask: (batch, seq_len) bool — True = padding position

        Returns:
            List of TOKEN_DIM tensors, each (batch, seq_len, vocab_i)
        """
        batch, seq_len, _ = input_ids.shape
        x = self.embedding(input_ids)
        x = self.pos_enc(x)

        causal = self._causal_mask(seq_len, input_ids.device)

        for layer in self.layers:
            x = layer(x, attn_mask=causal, key_padding_mask=padding_mask)

        x = self.norm(x)
        return self.head(x)

    def compute_loss(
        self,
        logits: list[torch.Tensor],
        target_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Cross-entropy loss over all fields, averaged over non-padded positions.

        Args:
            logits:     list of (batch, seq_len, vocab_i) tensors
            target_ids: (batch, seq_len, TOKEN_DIM) int64
            mask:       (batch, seq_len) bool — True = real token

        Returns:
            Scalar loss tensor.
        """
        total_loss = torch.tensor(0.0, device=target_ids.device)
        for field_idx, field_logits in enumerate(logits):
            # field_logits: (batch, seq, vocab)  targets: (batch, seq)
            targets = target_ids[..., field_idx]
            loss = F.cross_entropy(
                field_logits.reshape(-1, field_logits.size(-1)),
                targets.reshape(-1),
                reduction="none",
            )
            # Apply mask
            loss = (loss * mask.reshape(-1).float()).sum() / (mask.float().sum() + 1e-8)
            total_loss = total_loss + loss

        return total_loss / len(logits)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 50,
    ) -> torch.Tensor:
        """
        Autoregressively generate floor plan tokens.

        Args:
            prompt_ids:     (1, prompt_len, TOKEN_DIM) int64 — seed tokens
            max_new_tokens: max tokens to generate
            temperature:    sampling temperature
            top_p:          nucleus sampling threshold
            top_k:          top-k sampling

        Returns:
            (1, total_len, TOKEN_DIM) int64
        """
        self.eval()
        device = prompt_ids.device
        generated = prompt_ids.clone()

        eos_type = int(TokenType.EOS)

        for _ in range(max_new_tokens):
            logits = self.forward(generated)
            # Sample each field independently
            next_token_fields = []
            for field_idx, field_logits in enumerate(logits):
                last_logits = field_logits[:, -1, :] / temperature  # (1, vocab)
                next_token_fields.append(
                    _sample_token(last_logits, top_k=top_k, top_p=top_p)
                )

            next_token = torch.stack(next_token_fields, dim=-1).unsqueeze(1)  # (1, 1, TOKEN_DIM)
            generated = torch.cat([generated, next_token], dim=1)

            if int(next_token[0, 0, 0].item()) == eos_type:
                break

        return generated


def _sample_token(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Top-k + nucleus sampling for a (batch, vocab) logits tensor."""
    if top_k > 0:
        values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        min_val = values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < min_val, float("-inf"))

    probs = F.softmax(logits, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        remove = cumsum - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        next_idx = torch.multinomial(sorted_probs, 1)
        return sorted_idx.gather(-1, next_idx).squeeze(-1)

    return torch.multinomial(probs, 1).squeeze(-1)


def build_model_from_config(cfg: dict) -> LayoutTransformer:
    """Instantiate LayoutTransformer from a config dict (e.g. parsed YAML)."""
    m = cfg.get("model", cfg)
    return LayoutTransformer(
        hidden_dim=m.get("hidden_dim", 512),
        num_layers=m.get("num_layers", 8),
        num_heads=m.get("num_heads", 8),
        ff_dim=m.get("ff_dim", 2048),
        max_seq_len=m.get("max_seq_len", 2048),
        dropout=m.get("dropout", 0.1),
    )
