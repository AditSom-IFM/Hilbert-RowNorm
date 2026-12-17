"""Model presets for the optimizer comparison experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass

VOCAB_SIZE = 50_257
CONTEXT_LENGTH = 2_048

MODEL_WIDTHS = {
    "190m": 512,
    "380m": 768,
    "640m": 1_024,
}

MLP_ACTIVATIONS = ("silu", "sigmoid")
SIGMOID_HEAD_BIAS_INITS = ("calibrated", "zero")


@dataclass(frozen=True)
class ModelConfig:
    dim: int
    n_layers: int = 32
    head_dim: int = 64
    mlp_expansion: int = 4
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = CONTEXT_LENGTH
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6
    initializer_std: float = 0.02
    qk_norm: bool = True
    tie_embeddings: bool = False
    attn_gate: bool = False
    mlp_activation: str = "silu"
    sigmoid_head: bool = False
    sigmoid_head_bias_init: str = "calibrated"

    def __post_init__(self) -> None:
        sizes = (
            self.dim,
            self.n_layers,
            self.head_dim,
            self.mlp_expansion,
            self.vocab_size,
            self.max_seq_len,
        )
        if any(not isinstance(value, int) or value <= 0 for value in sizes):
            raise ValueError("model sizes must be positive integers")
        if self.dim % self.head_dim:
            raise ValueError("dim must be divisible by head_dim")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        if not math.isfinite(self.initializer_std) or self.initializer_std <= 0:
            raise ValueError("initializer_std must be finite and positive")
        if not isinstance(self.qk_norm, bool):
            raise TypeError("qk_norm must be a bool")
        if not isinstance(self.tie_embeddings, bool):
            raise TypeError("tie_embeddings must be a bool")
        if not isinstance(self.attn_gate, bool):
            raise TypeError("attn_gate must be a bool")
        if self.mlp_activation not in MLP_ACTIVATIONS:
            raise ValueError(
                f"mlp_activation must be one of {MLP_ACTIVATIONS}, got {self.mlp_activation!r}"
            )
        if not isinstance(self.sigmoid_head, bool):
            raise TypeError("sigmoid_head must be a bool")
        if self.sigmoid_head_bias_init not in SIGMOID_HEAD_BIAS_INITS:
            raise ValueError(
                f"sigmoid_head_bias_init must be one of {SIGMOID_HEAD_BIAS_INITS}, "
                f"got {self.sigmoid_head_bias_init!r}"
            )
        if self.sigmoid_head and self.vocab_size < 2:
            raise ValueError("a sigmoid LM head needs at least two vocabulary entries")

    @property
    def n_heads(self) -> int:
        return self.dim // self.head_dim

    @property
    def mlp_dim(self) -> int:
        return self.mlp_expansion * self.dim

    @property
    def parameter_count(self) -> int:
        block = (4 + int(self.attn_gate) + 3 * self.mlp_expansion) * self.dim**2
        embeddings = 1 if self.tie_embeddings else 2
        head_bias = self.vocab_size if self.sigmoid_head else 0
        return self.n_layers * block + embeddings * self.vocab_size * self.dim + head_bias

    @property
    def sigmoid_head_bias_value(self) -> float:
        """Initial value of every sigmoid-head bias entry.

        ``calibrated`` makes each ``sigmoid(bias) = 1 / vocab_size``, so the
        total sigmoid mass over the vocabulary is one while the head weights
        are near zero.
        """

        if self.sigmoid_head_bias_init == "zero":
            return 0.0
        return -math.log(self.vocab_size - 1)


def model_preset(name: str) -> ModelConfig:
    key = name.lower().replace(".", "p").replace("-", "").replace("_", "")
    try:
        return ModelConfig(dim=MODEL_WIDTHS[key])
    except KeyError as error:
        raise ValueError(f"unknown model preset {name!r}: choose {tuple(MODEL_WIDTHS)}") from error
