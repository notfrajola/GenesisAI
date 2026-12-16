"""Randomly initialized, decoder-only Transformer over raw UTF-8 bytes."""
import torch
from torch import nn
from torch.nn import functional as F

from genesis.core.configuration import (
    BYTE_VOCAB_SIZE,
    GenesisConfig,
    load_model_config,
)


def encode_text(text: str) -> list[int]:
    """Map text to UTF-8 byte IDs without learned tokenization."""
    return list(text.encode('utf-8'))


class CausalAttention(nn.Module):
    def __init__(self, config: GenesisConfig) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.projection = nn.Linear(config.width, config.width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(
            batch, length, 3, self.heads, self.head_width
        ).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.projection(attended.transpose(1, 2).reshape(batch, length, width))


class DecoderBlock(nn.Module):
    def __init__(self, config: GenesisConfig) -> None:
        super().__init__()
        width = config.width
        hidden = width * config.ff_multiplier
        self.attention_norm = nn.LayerNorm(width)
        self.attention = CausalAttention(config)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class GenesisNetwork(nn.Module):
    def __init__(self, config: GenesisConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else load_model_config()
        c = self.config
        self.byte_embedding = nn.Embedding(BYTE_VOCAB_SIZE, c.width)
        self.position_embedding = nn.Embedding(c.context_bytes, c.width)
        self.blocks = nn.ModuleList(DecoderBlock(c) for _ in range(c.layers))
        self.final_norm = nn.LayerNorm(c.width)
        self.output = nn.Linear(c.width, BYTE_VOCAB_SIZE, bias=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """Return [batch, time, 256] next-byte logits, without softmax.

        Supply torch.long IDs in [0, 255] on the model's device. No padding
        mask is provided: zero is a byte, not a padding token.
        """
        if byte_ids.ndim != 2 or byte_ids.dtype != torch.long:
            raise ValueError('Expected a rank-2 torch.long tensor [batch, time]')
        batch, length = byte_ids.shape
        if batch == 0 or not 1 <= length <= self.config.context_bytes:
            raise ValueError(f'Expected a nonempty batch and 1..{self.config.context_bytes} bytes')
        positions = torch.arange(length, device=byte_ids.device)
        x = self.byte_embedding(byte_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.output(self.final_norm(x))
