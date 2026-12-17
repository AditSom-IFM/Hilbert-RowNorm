"""Validated update and token counts for one training run."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

from .config import ModelConfig


@dataclass(frozen=True)
class RunPlan:
    """Immutable counts derived from the model, launch size, and token budget."""

    accumulation_steps: int
    tokens_per_step: int
    target_tokens: int
    schedule_steps: int
    run_steps: int
    warmup_steps: int

    @property
    def scheduled_tokens(self) -> int:
        return self.schedule_steps * self.tokens_per_step


def _check_override(
    args: argparse.Namespace,
    name: str,
    flag: str,
    *,
    positive: bool = False,
    below_one: bool = False,
) -> None:
    """Range-check an optional sweep value before any run resource is created."""

    value = getattr(args, name, None)
    if value is None:
        return
    for item in value if isinstance(value, (list, tuple)) else (value,):
        if below_one and not (math.isfinite(item) and 0 <= item < 1):
            raise ValueError(f"{flag} must be in [0, 1)")
        if not math.isfinite(item) or item < 0 or (positive and item == 0):
            qualifier = "positive" if positive else "non-negative"
            raise ValueError(f"{flag} must be finite and {qualifier}")


def validate_arguments(args: argparse.Namespace, world_size: int) -> None:
    """Validate run arguments whose meaning does not depend on the model preset."""

    if args.global_batch < 1:
        raise ValueError("global_batch must be positive")
    if args.micro_batch < 1 or args.global_batch % (world_size * args.micro_batch):
        raise ValueError("world_size * micro_batch must divide global_batch")
    train_tokens = getattr(args, "train_tokens", None)
    if (args.tokens_per_parameter is None) == (train_tokens is None):
        raise ValueError("set exactly one of tokens_per_parameter and train_tokens")
    if train_tokens is None and args.tokens_per_parameter < 1:
        raise ValueError("tokens_per_parameter must be positive")
    if train_tokens is not None and train_tokens < 1:
        raise ValueError("train_tokens must be positive")
    if not 0 <= args.warmup_fraction < 1:
        raise ValueError("warmup_fraction must be in [0, 1)")
    if not 0 <= args.min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if not math.isfinite(args.max_gradient_norm) or args.max_gradient_norm <= 0:
        raise ValueError("max_gradient_norm must be finite and positive")
    if args.eval_tokens < 1:
        raise ValueError("eval_tokens must be positive")
    save_every = getattr(args, "save_every", 0)
    if save_every < 0:
        raise ValueError("save_every must be non-negative")
    if getattr(args, "keep_checkpoints", 2) < 1:
        raise ValueError("keep_checkpoints must be positive")
    if getattr(args, "resume", False) and save_every < 1:
        raise ValueError("--resume requires --save-every > 0 so the run writes checkpoints")
    diameter_every_log = getattr(args, "exact_head_diameter_every_log", False)
    diameter_block_rows = getattr(args, "exact_head_diameter_block_rows", 4_096)
    hilbert_probe_tokens = getattr(args, "hilbert_step_probe_tokens", 0)
    if diameter_block_rows < 1:
        raise ValueError("exact_head_diameter_block_rows must be positive")
    if diameter_every_log and getattr(args, "log_every", 0) < 1:
        raise ValueError("exact_head_diameter_every_log requires --log-every > 0")
    if hilbert_probe_tokens < 0:
        raise ValueError("hilbert_step_probe_tokens must be non-negative")
    _check_override(args, "lm_head_lr", "--lm-head-lr", positive=True)
    _check_override(args, "lm_head_betas", "--lm-head-betas", below_one=True)
    _check_override(args, "lm_head_beta", "--lm-head-beta", below_one=True)
    _check_override(args, "lm_head_weight_decay", "--lm-head-weight-decay")
    _check_override(args, "cm_mp", "--cm-mp", positive=True)
    _check_override(args, "qk_lr", "--qk-lr", positive=True)
    _check_override(args, "qk_momentum", "--qk-momentum", below_one=True)
    _check_override(args, "qk_weight_decay", "--qk-weight-decay")
    qk_options = ("qk_lr", "qk_momentum", "qk_weight_decay")
    if any(getattr(args, name, None) is not None for name in qk_options) and (
        getattr(args, "optimizer", None) != "muon"
    ):
        raise ValueError("--qk-* options require --optimizer muon")
    head = getattr(args, "lm_head_optimizer", None)
    if getattr(args, "lm_head_betas", None) is not None and head != "adamw":
        raise ValueError("--lm-head-betas applies only to the AdamW LM head")
    if getattr(args, "lm_head_beta", None) is not None and head != "rownorm":
        raise ValueError("--lm-head-beta applies only to the RowNorm LM head")
    compositional = getattr(args, "attention_qk_optimizer", "muon") == "compositional"
    cm_options = ("cm_mp", "cm_whitening")
    if not compositional and any(getattr(args, name, None) is not None for name in cm_options):
        raise ValueError("--cm-* options require --attention-qk-optimizer compositional")
    if compositional:
        if getattr(args, "optimizer", None) != "muon":
            raise ValueError("--attention-qk-optimizer compositional requires --optimizer muon")
        # QK-norm makes scores invariant to the per-head query/key weight scale
        # that Compositional Muon's partner whitening uses to size the step.
        if not getattr(args, "no_qk_norm", False):
            raise ValueError("--attention-qk-optimizer compositional requires --no-qk-norm")
    _validate_head_and_gate_options(args)


def _validate_head_and_gate_options(args: argparse.Namespace) -> None:
    """Check the opt-in sigmoid-head, RowNorm-centering, and gate-optimizer flags."""

    sigmoid_head = getattr(args, "sigmoid_head", False)
    _check_override(args, "head_bias_lr", "--head-bias-lr", positive=True)
    if getattr(args, "head_bias_lr", None) is not None and not sigmoid_head:
        raise ValueError("--head-bias-lr requires --sigmoid-head")
    if getattr(args, "sigmoid_head_bias_init", "calibrated") != "calibrated" and not sigmoid_head:
        raise ValueError("--sigmoid-head-bias-init requires --sigmoid-head")
    if getattr(args, "lm_head_rownorm_centering", "none") != "none" and (
        getattr(args, "lm_head_optimizer", None) != "rownorm"
    ):
        raise ValueError("--lm-head-rownorm-centering requires --lm-head-optimizer rownorm")
    _check_override(args, "gate_lr", "--gate-lr", positive=True)
    _check_override(args, "gate_weight_decay", "--gate-weight-decay")
    _check_override(args, "gate_momentum", "--gate-momentum", below_one=True)
    gate_matrices = getattr(args, "gate_matrices", None)
    gate_options = ("gate_optimizer", "gate_lr", "gate_weight_decay", "gate_momentum")
    if gate_matrices is None:
        if any(getattr(args, name, None) is not None for name in gate_options):
            raise ValueError("--gate-* options require --gate-matrices")
        return
    if getattr(args, "optimizer", None) != "muon":
        raise ValueError("--gate-matrices requires --optimizer muon")
    if gate_matrices == "attention" and not getattr(args, "attn_gate", False):
        raise ValueError("--gate-matrices attention requires --attn-gate")
    if getattr(args, "gate_lr", None) is None:
        raise ValueError("--gate-matrices requires --gate-lr")
    if getattr(args, "gate_momentum", None) is not None and (
        getattr(args, "gate_optimizer", None) == "adamw"
    ):
        raise ValueError("--gate-momentum applies only to --gate-optimizer rownorm")


def build_run_plan(
    args: argparse.Namespace,
    config: ModelConfig,
    world_size: int,
) -> RunPlan:
    """Derive optimizer-update counts after arguments and model selection are valid."""

    accumulation_steps = args.global_batch // (world_size * args.micro_batch)
    tokens_per_step = args.global_batch * config.max_seq_len
    train_tokens = getattr(args, "train_tokens", None)
    target_tokens = (
        train_tokens
        if train_tokens is not None
        else config.parameter_count * args.tokens_per_parameter
    )
    schedule_steps = target_tokens // tokens_per_step
    if schedule_steps < 1:
        raise ValueError("the token budget must contain at least one optimizer update")
    run_steps = (
        schedule_steps if args.max_steps is None else min(schedule_steps, args.max_steps)
    )
    if run_steps < 1:
        raise ValueError("max_steps must be positive")
    warmup_steps = int(schedule_steps * args.warmup_fraction)
    return RunPlan(
        accumulation_steps=accumulation_steps,
        tokens_per_step=tokens_per_step,
        target_tokens=target_tokens,
        schedule_steps=schedule_steps,
        run_steps=run_steps,
        warmup_steps=warmup_steps,
    )


def evaluation_batches(requested_tokens: int, tokens_per_batch: int) -> tuple[int, int]:
    """Floor positive token requests to full batches, with a one-batch minimum."""

    if requested_tokens < 1:
        raise ValueError("requested evaluation tokens must be positive")
    if tokens_per_batch < 1:
        raise ValueError("evaluation tokens per batch must be positive")
    batches = max(1, requested_tokens // tokens_per_batch)
    return batches, batches * tokens_per_batch
