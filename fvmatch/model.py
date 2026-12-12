"""Two linear towers that map the concatenated frozen encoder embeddings of a face and of a voice into one shared
256-d space. Each tower: per-encoder-block centering (training mean) and L2 normalisation, input dropout, one linear
layer, L2 normalisation. The match score of a pair is the cosine of its two embeddings."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Center(nn.Module):
    """Per encoder block: undo the 1/sqrt(k) scale, subtract the training mean of the block, L2, rescale by 1/sqrt(k).
    blocks: list of (start, end) columns; means: one tensor per block (computed on training rows only)."""

    def __init__(self, blocks: list[tuple[int, int]], means: list[torch.Tensor]):
        super().__init__()
        self.blocks = blocks
        self.k = len(blocks)
        for i, m in enumerate(means):
            self.register_buffer(f"m{i}", m.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = math.sqrt(self.k)
        parts = [F.normalize(x[:, a:b] * r - getattr(self, f"m{i}"), dim=-1) / r
                 for i, (a, b) in enumerate(self.blocks)]
        return torch.cat(parts, dim=1)


class Tower(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, p_in: float, center: Center):
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(center, nn.Dropout(p_in), nn.Linear(in_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class Model(nn.Module):
    def __init__(self, face_dim: int, voice_dim: int, cfg: dict, centers: tuple[Center, Center]):
        super().__init__()
        d = cfg.get("dim", 256)
        self.face = Tower(face_dim, d, cfg.get("p_in", 0.5), centers[0])
        self.voice = Tower(voice_dim, d, cfg.get("p_in", 0.5), centers[1])


def blocks_of(dims: list[int]) -> list[tuple[int, int]]:
    st = np.concatenate([[0], np.cumsum(dims)])
    return [(int(st[i]), int(st[i + 1])) for i in range(len(dims))]


def empty_model(cfg: dict, face_dims: list[int], voice_dims: list[int]) -> Model:
    """Model with zero buffers, to load a checkpoint into."""
    cen = tuple(Center(blocks_of(d), [torch.zeros(b - a) for a, b in blocks_of(d)]) for d in (face_dims, voice_dims))
    return Model(sum(face_dims), sum(voice_dims), cfg["model"], cen)


def cosine_schedule(step: int, total: int, warmup: int) -> float:
    """Linear warm-up, then cosine decay over `total` steps."""
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * p))
