"""Llama-style language model used for optimizer comparisons."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


class FixedRMSNorm(nn.Module):
    """RMSNorm without a learned gain."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = width
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        x = x.float()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)).to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, config: ModelConfig, device: torch.device | str | None) -> None:
        super().__init__()
        frequency = config.rope_theta ** (
            -2 * torch.arange(config.head_dim // 2, device=device).float() / config.head_dim
        )
        angles = torch.arange(config.max_seq_len, device=device).float()[:, None] * frequency
        self.register_buffer("cos", angles.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", angles.sin()[None, :, None, :], persistent=False)

    def forward(self, length: int) -> tuple[Tensor, Tensor]:
        return self.cos[:, :length], self.sin[:, :length]


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply half-split (not interleaved) RoPE."""

    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), -1).to(x.dtype)


class Attention(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.n_heads, self.head_dim = config.n_heads, config.head_dim
        self.q = nn.Linear(config.dim, config.dim, bias=False, **factory)
        self.k = nn.Linear(config.dim, config.dim, bias=False, **factory)
        self.v = nn.Linear(config.dim, config.dim, bias=False, **factory)
        self.out = nn.Linear(config.dim, config.dim, bias=False, **factory)
        # Optional elementwise (per-head, per-channel) sigmoid output gate
        # computed from the attention input (Qiu et al., 2025, "Gated Attention").
        self.gate = (
            nn.Linear(config.dim, config.dim, bias=False, **factory)
            if config.attn_gate
            else None
        )
        self.qk_norm = config.qk_norm
        self.q_norm = FixedRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = FixedRMSNorm(config.head_dim, config.rms_norm_eps)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch, length, width = x.shape
        shape = (batch, length, self.n_heads, self.head_dim)
        q, k = self.q(x).view(shape), self.k(x).view(shape)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q = apply_rotary(q, cos, sin).transpose(1, 2)
        k = apply_rotary(k, cos, sin).transpose(1, 2)
        v = self.v(x).view(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, length, width)
        if self.gate is not None:
            y = y * torch.sigmoid(self.gate(x))
        return self.out(y)


class Block(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.attn_norm = FixedRMSNorm(config.dim, config.rms_norm_eps)
        self.attn = Attention(config, device, dtype)
        self.mlp_norm = FixedRMSNorm(config.dim, config.rms_norm_eps)
        self.gate = nn.Linear(config.dim, config.mlp_dim, bias=False, **factory)
        self.up = nn.Linear(config.dim, config.mlp_dim, bias=False, **factory)
        self.down = nn.Linear(config.mlp_dim, config.dim, bias=False, **factory)
        self.mlp_activation = config.mlp_activation

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        y = self.mlp_norm(x)
        if self.mlp_activation == "sigmoid":
            # GLU: a sigmoid gate in place of SwiGLU's SiLU.
            return x + self.down(torch.sigmoid(self.gate(y)) * self.up(y))
        return x + self.down(F.silu(self.gate(y)) * self.up(y))


class TransformerLM(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        *,
        device: torch.device | str | None = None,
        param_dtype: torch.dtype | None = torch.float32,
        compute_dtype: torch.dtype | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.compute_dtype = compute_dtype
        self.gradient_checkpointing = gradient_checkpointing
        factory = {"device": device, "dtype": param_dtype}
        self.embed = nn.Embedding(config.vocab_size, config.dim, **factory)
        self.rope = RotaryEmbedding(config, device)
        self.blocks = nn.ModuleList(
            Block(config, device, param_dtype) for _ in range(config.n_layers)
        )
        self.out_norm = FixedRMSNorm(config.dim, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False, **factory)
        # A sigmoid head adds a per-vocabulary bias to the logits; its own
        # AdamW group trains it.
        self.lm_head_bias = (
            nn.Parameter(torch.empty(config.vocab_size, **factory))
            if config.sigmoid_head
            else None
        )
        if config.tie_embeddings:
            # One matrix is both the input embedding and the LM head; the
            # LM-head optimizer owns it.
            self.lm_head.weight = self.embed.weight
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_std)
        if self.lm_head_bias is not None:
            # A constant fill draws no random numbers, so every weight matches
            # the model without a sigmoid head.
            with torch.no_grad():
                self.lm_head_bias.fill_(self.config.sigmoid_head_bias_value)

    def forward_features(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] > self.config.max_seq_len:
            raise ValueError(f"expected [batch, length <= {self.config.max_seq_len}] tokens")
        x = self.embed(tokens)
        if self.compute_dtype is not None:
            x = x.to(self.compute_dtype)
        cos, sin = self.rope(tokens.shape[1])
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)
        return x

    def forward(
        self, tokens: Tensor, *, return_hidden: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        hidden = self.out_norm(self.forward_features(tokens))
        logits = self.lm_head(hidden)
        if self.lm_head_bias is not None:
            # Add the bias in FP32: a BF16 copy of a bias near -log(vocab_size)
            # would round away its small updates.
            logits = logits.float() + self.lm_head_bias.float()
        return (logits, hidden) if return_hidden else logits

    def hidden_parameters(self) -> Iterator[nn.Parameter]:
        """Matrices owned by Muon in a Muon-backbone recipe."""

        yield from self.blocks.parameters()

    def qk_pairs(self) -> Iterator[tuple[nn.Parameter, nn.Parameter]]:
        """Per-layer (query, key) weights, in ``nn.Linear`` (out, in) layout."""

        for block in self.blocks:
            yield block.attn.q.weight, block.attn.k.weight

    def gate_layers(self, kind: str) -> tuple[nn.Linear, ...]:
        """Per-layer gate projections of one kind.

        ``attention`` is every ``Attention.gate`` (requires ``attn_gate``);
        ``mlp`` is every ``Block.gate``, the MLP gate projection (dim to
        mlp_dim), which is a sigmoid gate with ``mlp_activation="sigmoid"``.
        """

        if kind == "attention":
            if not self.config.attn_gate:
                raise ValueError("attention gate matrices require ModelConfig.attn_gate")
            return tuple(block.attn.gate for block in self.blocks)  # type: ignore[misc]
        if kind == "mlp":
            return tuple(block.gate for block in self.blocks)
        raise ValueError(f"gate kind must be 'attention' or 'mlp', got {kind!r}")

    def gate_matrices(self, kind: str) -> tuple[nn.Parameter, ...]:
        """Per-layer gate weights of one kind, in ``nn.Linear`` (out, in) layout."""

        return tuple(layer.weight for layer in self.gate_layers(kind))

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
