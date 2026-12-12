"""A small decoder-only transformer, written out by hand.

Sizes come from the Grokking paper (Appendix A.1.2): 2 layers, width 128, 4 heads.
Where the paper only says "standard transformer (Vaswani et al., 2017)", this follows
Vaswani: sinusoidal positions, ReLU feed-forward of width 4*d, LayerNorm after each
residual addition.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_positions(length, dim):
    """Fixed position signals: even columns are sines, odd columns are cosines."""
    position = torch.arange(length).unsqueeze(1)
    frequency = torch.exp(-math.log(10000.0) * torch.arange(0, dim, 2) / dim)
    table = torch.zeros(length, dim)
    table[:, 0::2] = torch.sin(position * frequency)
    table[:, 1::2] = torch.cos(position * frequency)
    return table


class CausalSelfAttention(nn.Module):
    def __init__(self, dim, heads, max_len):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.heads = heads
        self.head_dim = dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        # True above the diagonal marks "future" positions that must stay hidden.
        future = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("future", future, persistent=False)

    def forward(self, x):
        batch, length, dim = x.shape

        def split_heads(t):  # (batch, length, dim) -> (batch, heads, length, head_dim)
            return t.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.query(x))
        k = split_heads(self.key(x))
        v = split_heads(self.value(x))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.future[:length, :length], float("-inf"))
        mixed = F.softmax(scores, dim=-1) @ v
        return self.out(mixed.transpose(1, 2).reshape(batch, length, dim))


class Block(nn.Module):
    """Attention moves information between tokens; the MLP processes each token."""

    def __init__(self, dim, heads, max_len):
        super().__init__()
        self.attention = CausalSelfAttention(dim, heads, max_len)
        self.norm1 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.ReLU(), nn.Linear(4 * dim, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.norm1(x + self.attention(x))
        return self.norm2(x + self.mlp(x))


class Transformer(nn.Module):
    def __init__(self, vocab_size, dim=128, layers=2, heads=4, max_len=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.register_buffer("positions", sinusoidal_positions(max_len, dim), persistent=False)
        self.blocks = nn.ModuleList(Block(dim, heads, max_len) for _ in range(layers))
        self.unembedding = nn.Linear(dim, vocab_size, bias=False)
        # Scale 1/sqrt(dim) keeps token vectors at about unit length, so they neither
        # drown out nor get drowned out by the position signal.
        nn.init.normal_(self.embedding.weight, std=dim**-0.5)

    def forward(self, tokens):
        """tokens: (batch, length) ids -> (batch, length, vocab_size) logits."""
        x = self.embedding(tokens) + self.positions[: tokens.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.unembedding(x)

    def core_parameter_count(self):
        """Parameters outside the embedding tables, the quantity the paper reports."""
        return sum(p.numel() for p in self.blocks.parameters())
