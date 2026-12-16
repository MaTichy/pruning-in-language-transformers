"""Causal GELU transformer used in the Tiny Shakespeare comparison."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

DROP = 0.20


@dataclass(frozen=True)
class Shape:
    width: int = 512
    layers: int = 6
    heads: int = 8
    ff: int = 1024
    coord: int = 64
    scale_width: int = 64
    context: int = 128
    vocab: int = 65


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, n = cfg.width, cfg.heads * cfg.coord
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * n, bias=False)
        self.out = nn.Linear(n, d, bias=False)
        self.norm2 = nn.LayerNorm(d)
        self.up = nn.Linear(d, cfg.ff)
        self.down = nn.Linear(cfg.ff, d)


class GELUModel(nn.Module):
    def __init__(self, cfg: Shape | None = None):
        super().__init__()
        if cfg is None:
            cfg = Shape()
        if cfg.width % 2 or min(vars(cfg).values()) <= 0:
            raise ValueError("Use positive dimensions and an even residual width")
        self.cfg = cfg
        # The study replaced a rational activation after initialization.
        # Consume its two coefficient draws to preserve the seed-to-weight map.
        torch.randn(4)
        torch.randn(4)
        self.act = nn.GELU()
        self.drop = nn.Dropout(DROP)
        self.tokens = nn.Embedding(cfg.vocab, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab)
        angles = torch.outer(
            torch.arange(cfg.context).float(),
            10000.0 ** -torch.linspace(0, 1, cfg.width // 2),
        )
        self.register_buffer("position", torch.cat([angles.sin(), angles.cos()], -1))
        self.register_buffer(
            "future", torch.ones(cfg.context, cfg.context, dtype=torch.bool).triu(1)
        )

    def forward(self, ids):
        b, t = ids.shape
        cfg = self.cfg
        if not 0 < t <= cfg.context:
            raise ValueError("Invalid sequence length")
        x = self.drop(self.tokens(ids) + self.position[:t])
        scale = cfg.scale_width**-0.5
        for layer in self.blocks:
            parts = layer.qkv(layer.norm1(x)).reshape(b, t, 3, cfg.heads, cfg.coord)
            q, k, v = parts.permute(2, 0, 3, 1, 4).unbind()
            if self.training:
                z = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=DROP, is_causal=True, scale=scale
                )
            else:
                # Match the FP32 reference calculation even at compressed width.
                score = (q @ k.transpose(-2, -1)) * scale
                att = score.masked_fill(self.future[:t, :t], -torch.inf).softmax(-1)
                z = att @ v
            x = x + self.drop(layer.out(z.transpose(1, 2).reshape(b, t, -1)))
            y = self.act(layer.up(layer.norm2(x)))
            x = x + self.drop(layer.down(y))
        return self.head(self.norm(x))
